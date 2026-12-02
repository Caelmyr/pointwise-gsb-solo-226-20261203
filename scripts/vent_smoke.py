"""HTTP smoke for the repeatable V226 shared-yoke vent handover workflow.

Mirrors scripts/smoke.py: launches nothing, just drives a running Hydraulic Log
(see README) through the new ``vent-handover`` / ``vent-return`` operations and
checks the agreed readings and decisions from the synthetic V226 batch.
"""
import argparse
import json
from urllib.request import Request, urlopen


parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:20629/")
parser.add_argument("--json", action="store_true")
args = parser.parse_args()
url = args.url.rstrip("/") + "/"


def native(path, values=None, method=None):
    body = json.dumps(values).encode() if values is not None else None
    request = Request(url + path, body, {"Content-Type": "application/json"},
                     method=method or ("POST" if values is not None else "GET"))
    with urlopen(request, timeout=60) as response:
        content = response.read()
        return json.loads(content) if response.headers.get_content_type() == "application/json" else content


assert native("health")["status"] == "ready"
study = native("api/workspaces/demo-vent", {})
workspace = f"api/workspaces/{study['id']}"
captures = native(workspace)["captures"]
seeded = [c for c in captures if c["measurement"]["name"].startswith("V226-")
          and "-upload-" not in c["measurement"]["name"]]
assert len(seeded) == 12, f"expected 12 seeded V226 captures, got {len(seeded)}"


def group(prefix):
    return [c["id"] for c in captures if c["measurement"]["name"].startswith(prefix)]


original = group("V226-原单")
wet = group("V226-返件一湿B")
masked = group("V226-返件二遮罩C")
assert len(original) == len(wet) == len(masked) == 4

card = native(workspace + "/measure",
              {"operation": "vent-handover", "captures": original, "params": {}, "save": True})
report = card["report"]
assert report["decision"]["usable"], report["decision"]
stats = report["statistics"]
assert stats["B_certifiable_seconds"] == 14.0 and stats["C_certifiable_seconds"] == 14.0, stats
assert stats["dual_each_at_least_13"] is True
assert stats["B_continuous_full_16"] is False
assert stats["chosen_adoption"] == "dual-chamber-ge-13"
gap = report["adoption"]["sacrificed_use"]["missing_intervals"]
assert [(g["interval"][0], g["interval"][1]) for g in gap] == [(7.0, 9.0)]
csv_bytes = native(f"api/results/{card['id']}/vent-sheet.csv")
assert csv_bytes[:3] == b"\xef\xbb\xbf" and "共用轭".encode("utf-8") in csv_bytes
assert native(f"api/results/{card['id']}/reproduce", {})["match"]

checks = []
for label, photos, expected_state, chamber in (
        ("wet-B", wet, "different", "B"),
        ("mask-C", masked, "pending", "C")):
    receipt = native(workspace + "/measure",
                     {"operation": "vent-return", "captures": photos,
                      "params": {"card_id": card["id"]}, "save": True})
    r = receipt["report"]
    assert r["return_state"] == expected_state, (label, r["return_state"], r["conflicts"], r["missing"])
    first = r["first_issue"]
    assert first and first["chamber"] == chamber and first["t_s"] == 7.0, first
    assert native(f"api/results/{receipt['id']}/reproduce", {})["match"]
    checks.append({"set": label, "state": r["return_state"], "first_issue": first})

evidence = {"workspace": study["id"], "card": card["id"], "card_proof": report["card_proof"],
            "card_stats": stats, "sacrificed_gap": gap, "receipts": checks,
            "vent_sheet_csv_sha256": __import__("hashlib").sha256(csv_bytes).hexdigest()}
print(json.dumps(evidence, ensure_ascii=False, indent=2) if args.json else
      "V226 vent handover smoke passed (card 14/14 dual adopted; wet-B discrepancy and mask-C pending reported).")
