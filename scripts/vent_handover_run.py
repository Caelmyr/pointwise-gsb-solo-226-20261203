#!/usr/bin/env python3
"""V226 shared-yoke exhaust handover — repeatable build, verify and sheet export.

Runs the normal-program synthetic fixture through the same readers and timeline
engine the web workbench uses, asserts the agreed V226 numbers, materialises
every original PNG and independent mask under ``vent_material/``, and writes the
teaching operation sheet (Markdown + CSV) and JSON evidence under
``deliverables/``.

``--http`` additionally drives a running Hydraulic Log server (default
http://127.0.0.1:20629) through the saved card / return API, including an
ordinary multipart upload of the clean field-return set.

The script only imports the project package from the repository root; run it
with the environment's normal Python (the harness already provides the
dependencies through PYTHONPATH).
"""

import argparse
import json
import sys
import urllib.request
import uuid
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydraulicog import vent_handover as vh  # noqa: E402
from hydraulicog.store import json_text  # noqa: E402

DELIVER = ROOT / "deliverables"
MATERIAL = ROOT / "vent_material"

GROUP_LABELS = {
    "original": "原单（同趟四触发原照）",
    "return-clean": "返件甲 · 全干独立照",
    "return-wet": "返件一 · 第一持轭段末 B 条湿",
    "return-mask": "返件二 · 同一条原遮罩盖住 C 条",
}


def materialize():
    groups = {key: vh.vent_group_frames(key) for key in GROUP_LABELS}
    manifest = {"schema": "hydraulicog-v226-material-v1",
                "source": vh.VENT_SOURCE,
                "calibration": {
                    "yoke_row": vh.YOKE_ROW, "yoke_origin_x": vh.YOKE_ORIGIN_X,
                    "yoke_px_per_mm": vh.YOKE_PX_PER_MM, "yoke_color": vh.YOKE_COLOR,
                    "strip_sites": vh.STRIP_SITES, "strip_dry": vh.STRIP_DRY,
                    "strip_wet": vh.STRIP_WET, "channel_tolerance": vh.STRIP_CHANNEL_TOL,
                    "moments_s": list(vh.MOMENTS_S),
                    "levels_mm": vh.CANONICAL_LEVELS,
                    "original_yoke_x": list(vh.ORIGINAL_YOKE),
                },
                "captures": []}
    for group, frames in groups.items():
        photo_dir = MATERIAL / group / "photos"
        mask_dir = MATERIAL / group / "masks"
        photo_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        written_masks = set()
        for frame in frames:
            meta = frame.metadata
            (photo_dir / meta.original_name).write_bytes(frame.original)
            if frame.support_original is not None and meta.support_name not in written_masks:
                (mask_dir / meta.support_name).write_bytes(frame.support_original)
                written_masks.add(meta.support_name)
            manifest["captures"].append({
                "group": group, "name": meta.name, "captured_at": meta.captured_at,
                "photo_file": f"vent_material/{group}/photos/{meta.original_name}",
                "mask_file": (f"vent_material/{group}/masks/{meta.support_name}"
                              if meta.support_sha256 else None),
                "original_sha256": meta.original_sha256,
                "support_sha256": meta.support_sha256,
                "width": frame.shape[1], "height": frame.shape[0],
            })
    (MATERIAL / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return groups, manifest


def check(condition, message):
    if not condition:
        raise AssertionError("FAIL: " + message)
    print("  ok -", message)


def verify_direct(groups):
    print("[1] Build the original vent handover card from native pixel reads")
    card_report, _arrays = vh.build_card(groups["original"], {})
    check(card_report["decision"]["usable"], "original card is signed/usable: "
          + card_report["decision"]["reason"][:120])
    card = card_report["vent_card"]
    steps = card["steps"]
    check([r["t_s"] for r in steps] == [0.0, 7.0, 9.0, 16.0], "trigger times 0/7/9/16 from photo timestamps")
    check([r["levels_mm"]["B"] for r in steps] == [50, 50, 32, 32], "B levels read 50/50/32/32")
    check([r["levels_mm"]["C"] for r in steps] == [32, 32, 50, 50], "C levels read 32/32/50/50")
    check(all(r["levels_mm"]["A"] == 46 for r in steps), "A stays 46 mm")
    check([r["yoke"]["x_mm"] for r in steps] == [12.0, 12.0, 0.0, 0.0], "yoke engraving reads 12/12/0/0 mm")
    check([r["yoke"]["tip_board_x"] for r in steps] == [355.0, 355.0, 307.0, 307.0],
          "purple tip columns 355/355/307/307 (307 + 4x)")
    check(all(r["workpiece"] == 226 for r in steps), "engraved workpiece code reads 226")
    check({r["shift"] for r in steps} == {1} and [r["step"] for r in steps] == [0, 1, 2, 3],
          "original shift code 1 and step codes 0..3")
    check(all(r["opening_states"]["B-vent"] == "vent_open"
              and r["opening_states"]["C-vent"] == "vent_open" for r in steps),
          "both vent handles read open on every original")
    check(all(r["strips"][ch]["observed"] == "dry" for r in steps for ch in ("B", "C")),
          "all original B/C strips read dry green-yellow")
    stats = card_report["statistics"]
    check(stats["B_certifiable_seconds"] == 14.0 and stats["C_certifiable_seconds"] == 14.0,
          "each circuit certifiable 14.0 s ([0,7] + [9,16])")
    check(stats["dual_each_at_least_13"] is True, "dual demo target >=13 s met on the shared timeline")
    check(stats["B_continuous_full_16"] is False, "B is not continuous across the 16 s trip")
    check(stats["joint_achievable"] is False, "the two requested uses cannot share one arrangement")
    adoption = card["adoption"]
    check(adoption["chosen_use"] == "dual-chamber-ge-13", "adopted use is the dual >=13 s demo")
    gaps = adoption["sacrificed_use"]["missing_intervals"]
    check([(g["interval"][0], g["interval"][1]) for g in gaps] == [(7.0, 9.0)]
          and gaps[0]["seconds"] == 2.0, "B-16 sacrifice gap is exactly [7,9] = 2 s change")
    # The joint scan must reproduce the hand-designed optimum and the fixed trade-off.
    alts = {a["arrangement"]: a for a in adoption["alternative_arrangements"]}
    fixed12 = next(a for a in adoption["alternative_arrangements"] if a["arrangement"] == "fixed-yoke x=12 mm (no change)")
    check(fixed12["B_hydraulic_s"] == 16.0 and abs(fixed12["C_hydraulic_s"] - 70 / 9) < 0.001,
          "fixed x=12 counterfactual gives B 16 s but C 70/9 ~= 7.778 s")

    print("[2] Receive the three independent return sets")
    receipts = {}
    expectations = {
        "return-clean": ("matches", None),
        "return-wet": ("different", ("B", 7.0, "wet")),
        "return-mask": ("pending", ("C", 7.0, "missing")),
    }
    for key, (state, expect) in expectations.items():
        rep, _ = vh.receive_return(groups[key], {"card_proof": card_report["card_proof"]}, card)
        receipts[key] = rep
        check(rep["return_state"] == state, f"{key} receipt state {state} (got {rep['return_state']})")
        fi = rep["first_issue"]
        if expect is None:
            check(fi is None and rep["adoption_recheck"]["re_certified"] is True,
                  "clean return re-certifies the dual use 14/14")
        else:
            chamber, t_s, kind = expect
            check(fi is not None and fi["t_s"] == t_s and fi["chamber"] == chamber
                  and fi["severity"] == ("discrepancy" if kind == "wet" else "pending"),
                  f"{key} first issue is {chamber} strip at t={t_s:g}s ({kind}): {fi['message'][:80] if fi else None}")
    wet = receipts["return-wet"]
    check(wet["statistics"]["B_certifiable_seconds"] == 7.0
          and wet["statistics"]["C_certifiable_seconds"] == 14.0,
          "wet-B return withholds B first segment: B certifiable 7 s, C 14 s")
    mask = receipts["return-mask"]
    check(mask["statistics"]["C_certifiable_seconds"] == 0.0
          and mask["statistics"]["B_certifiable_seconds"] == 14.0,
          "shared-mask return leaves C segments pending: C certifiable 0 s, B 14 s")
    return card_report, receipts


def write_artifacts(card_report, receipts):
    DELIVER.mkdir(parents=True, exist_ok=True)
    (DELIVER / "V226-card-report.json").write_text(
        json.dumps(card_report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    receipt_files = {"return-clean": "V226-receipt-clean.json",
                     "return-wet": "V226-receipt-wet-B.json",
                     "return-mask": "V226-receipt-mask-C.json"}
    for key, rep in receipts.items():
        (DELIVER / receipt_files[key]).write_text(
            json.dumps(rep, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    csv_bytes = vh.vent_sheet_csv(card_report)
    (DELIVER / "V226-vent-handover-sheet.csv").write_bytes(csv_bytes)
    md = vh.vent_operation_markdown(
        card_report, {GROUP_LABELS[k]: receipts[k] for k in
                      ("return-clean", "return-wet", "return-mask") if k in receipts})
    (DELIVER / "V226-排气交接操作单.md").write_text(md, encoding="utf-8")
    summary = {
        "source": vh.VENT_SOURCE,
        "chosen_use": card_report["statistics"]["chosen_adoption"],
        "B_certifiable_seconds": card_report["statistics"]["B_certifiable_seconds"],
        "C_certifiable_seconds": card_report["statistics"]["C_certifiable_seconds"],
        "dual_target_seconds": vh.DUAL_TARGET_S,
        "B_continuous_full_16": card_report["statistics"]["B_continuous_full_16"],
        "sacrificed_gap": card_report["adoption"]["sacrificed_use"]["missing_intervals"],
        "receipts": {k: {"state": r["return_state"],
                         "first_issue": r["first_issue"],
                         "B_certifiable_s": r["statistics"]["B_certifiable_seconds"],
                         "C_certifiable_s": r["statistics"]["C_certifiable_seconds"]}
                     for k, r in receipts.items()},
        "card_proof": card_report["card_proof"],
    }
    (DELIVER / "V226-handover-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[3] Artifacts written to", DELIVER)
    for path in sorted(DELIVER.iterdir()):
        print("   ", path.name, path.stat().st_size, "bytes")


def http_json(url, body=None, method=None, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method=method or ("POST" if body is not None else "GET"))
    with urllib.request.urlopen(req, timeout=120) as response:
        content = response.read()
        if raw:
            return content
        return json.loads(content)


def http_multipart(url, fields, files):
    boundary = "hydraulicog-v226-" + uuid.uuid4().hex
    chunks = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    for name, (filename, data, mime) in files.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {mime}\r\n\r\n".encode() + data + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.loads(response.read())


def run_http(base):
    print("[HTTP] exercise live API at", base)
    base = base.rstrip("/") + "/"
    ws = http_json(base + "api/workspaces/demo-vent", {})
    wid = ws["id"]
    caps = http_json(base + f"api/workspaces/{wid}")["captures"]
    by_prefix = {}
    for cap in caps:
        for prefix, key in (("V226-原单", "orig"), ("V226-返件一湿B", "wet"),
                            ("V226-返件二遮罩C", "mask")):
            if cap["measurement"]["name"].startswith(prefix):
                by_prefix.setdefault(key, []).append(cap["id"])
    card = http_json(base + f"api/workspaces/{wid}/measure",
                    {"operation": "vent-handover", "captures": by_prefix["orig"],
                     "params": {}, "save": True})
    assert card["report"]["decision"]["usable"], card["report"]["decision"]
    cid = card["id"]
    (DELIVER / "V226-http-card-report.json").write_text(
        json.dumps(card["report"], ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    for key, group in (("wet", "wet"), ("mask", "mask")):
        rep = http_json(base + f"api/workspaces/{wid}/measure",
                        {"operation": "vent-return", "captures": by_prefix[group],
                         "params": {"card_id": cid}, "save": True})
        repro = http_json(base + f"api/results/{rep['id']}/reproduce", {})
        assert repro["match"], f"{key} reproduce failed: {repro}"
        (DELIVER / f"V226-http-return-{key}.json").write_text(
            json.dumps(rep["report"], ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        print(f"  HTTP {key}: {rep['report']['return_state']} + reproduce match")
    card_repro = http_json(base + f"api/results/{cid}/reproduce", {})
    assert card_repro["match"], card_repro
    csv_bytes = http_json(base + f"api/results/{cid}/vent-sheet.csv", raw=True)
    (DELIVER / "V226-vent-handover-sheet-http.csv").write_bytes(csv_bytes)
    assert csv_bytes[:3] == b"\xef\xbb\xbf"
    print("  HTTP card reproduce + vent CSV ok")

    # Upload the clean field-return PNG/mask set through the ordinary capture API
    # and receive it against the saved card (proves upload -> save -> reopen -> verify).
    clean_dir = MATERIAL / "return-clean"
    photo_files = sorted((clean_dir / "photos").glob("*.png"))
    mask_files = sorted((clean_dir / "masks").glob("*.png"))
    assert len(photo_files) == 4 and len(mask_files) == 4, (photo_files, mask_files)
    clean_caps = []
    for i, moment in enumerate(vh.MOMENTS_S):
        photo = photo_files[i].read_bytes()
        mask_name = mask_files[i].name
        mask = mask_files[i].read_bytes()
        captured = (vh.VENT_DATE + timedelta(hours=5) + timedelta(seconds=moment)).isoformat()
        item = http_multipart(
            base + f"api/workspaces/{wid}/captures",
            {"name": f"V226-返件三甲干条-upload-{i+1:02d}-t{moment:g}s",
             "captured_at": captured, "orientation": "upright", "light_mode": "transmitted",
             "specimen_kind": "return", "specimen_part": "returned", "mm_per_pixel": "0.5",
             "instrument": "V226 field camera"},
            {"photo": (photo_files[i].name, photo, "image/png"),
             "support": (mask_name, mask, "image/png")})
        clean_caps.append(item["id"])
    rep = http_json(base + f"api/workspaces/{wid}/measure",
                    {"operation": "vent-return", "captures": clean_caps,
                     "params": {"card_id": cid}, "save": True})
    state = rep["report"]["return_state"]
    print("  HTTP uploaded clean return:", state, rep["report"]["adoption_recheck"]["re_certified"])
    assert state == "matches", rep["report"]["conflicts"]
    print("[HTTP] all live API checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true", help="also drive a live server")
    parser.add_argument("--url", default="http://127.0.0.1:20629", help="workbench base URL")
    args = parser.parse_args()
    groups, _manifest = materialize()
    card_report, receipts = verify_direct(groups)
    write_artifacts(card_report, receipts)
    if args.http:
        run_http(args.url)
    print("\nV226 vent handover run complete.")


if __name__ == "__main__":
    main()
