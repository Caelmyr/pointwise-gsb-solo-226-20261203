"""Normal Hydraulic Log operation, photo reading, exchange, and same-card receipt."""
import argparse
from hashlib import sha256
import json
from urllib.request import Request, urlopen


parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:20629/")
parser.add_argument("--json", action="store_true")
args = parser.parse_args()
url = args.url.rstrip("/") + "/"


def native(path, values=None, method=None):
    body = json.dumps(values).encode() if values is not None else None
    request = Request(url + path, body, {"Content-Type": "application/json"}, method=method)
    with urlopen(request, timeout=25) as response:
        content = response.read()
        return json.loads(content) if response.headers.get_content_type() == "application/json" else content


assert native("health")["status"] == "ready"
study = native("api/workspaces/demo", method="POST")
workspace = f"api/workspaces/{study['id']}"
captures = native(workspace)["captures"]
assert len(captures) == 13
original = f"api/captures/{captures[0]['id']}/original"
assert sha256(native(original)).hexdigest() == captures[0]["measurement"]["original_sha256"]
checks = []


def measure(operation, indexes, **parameters):
    entry = native(workspace + "/measure", {"operation": operation, "captures": [captures[i]["id"] for i in indexes],
                                         "params": parameters, "save": True})
    checks.append([operation, entry["report"]["statistics"]])
    return entry


assert measure("tank-datum", [0])["report"]["ruler_evidence"]["same_scale"]
assert measure("capture-stamps", [1])["report"]["marks"]["stage"]["value"] == 1
assert measure("window-ledger", [1])["report"]["statistics"]["open"] == 4
assert measure("waterline", [1])["report"]["statistics"]["total_observed_ml"] == 81
assert measure("headroom", [1])["report"]["statistics"]["proven_dry_roofs"] == 3
assert measure("opening-map", [1])["report"]["mechanical_water_groups"] == [["A", "B", "C"]]
assert measure("tracer", [12])["report"]["statistics"]["green_sites"] == 2
assert measure("tracer-history", [10, 11, 12])["report"]["statistics"]["samples"] == 12
assert measure("fill-progress", [0, 2, 1])["report"]["statistics"]["complete_steps"] == 3
crop = measure("native-crop", [1], line=[[172, 181], [208, 194]])
assert native(f"api/results/{crop['id']}/native-crop.png")[:8] == b"\x89PNG\r\n\x1a\n"
card = measure("fill-card", [0, 1, 2], steps=[{"stage": 0, "instruction": "Record the empty vessel."}])
assert card["report"]["card"]["steps"][2]["total_ml"] == 168
csv = native(f"api/results/{card['id']}/operating-card.csv")
assert b"Record the empty vessel." in csv
assert b"Original SHA-256" in csv
states = []
for expected, photos in (("matches", [3, 4, 5]), ("different", [6, 7, 8]), ("pending", [3, 4, 9])):
    comparison = measure("fill-return", photos, card_id=card["id"])
    assert comparison["report"]["return_state"] == expected, comparison["report"]["conflicts"]
    assert native(f"api/results/{comparison['id']}/reproduce", {})["match"]
    states.append({"id": comparison["id"], "state": expected})
assert native(f"api/results/{card['id']}")["report"]["card_proof"] == card["report"]["card_proof"]
archive = native(workspace + "/exchange", {"results": [card["id"], states[0]["id"]]})
assert archive[:4] == b"PK\x03\x04"
assert native(workspace + "/field-sheet.pdf", {"results": [card["id"]]})[:4] == b"%PDF"
evidence = {"workspace": study["id"], "card": card["id"], "receipts": states,
            "checks": checks, "csv_sha256": sha256(csv).hexdigest(), "native_png_sha256": sha256(native(original)).hexdigest()}
print(json.dumps(evidence, ensure_ascii=False, indent=2) if args.json else "Hydraulic Log smoke passed.")
