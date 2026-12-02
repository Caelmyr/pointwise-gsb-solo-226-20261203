"""Reopen a kept operating card and evaluate independent checkpoint photographs."""

import csv
from io import StringIO
import re



from .fill_card import finish, has_missing_stamp, mark_errors, samples
from .values import InputError, rounded


DIGEST=re.compile(r"[0-9a-f]{64}\Z")


def get_card(store,workspace,options):
    result_id=options.pop("card_id",None)
    card_proof=options.get("card_proof")
    if result_id:
        chosen=store.find_result(result_id)
    else:
        if not isinstance(card_proof,str) or not DIGEST.fullmatch(card_proof):
            raise InputError("Choose an observed operating card from this tank study.")
        chosen=next((store.find_result(item["id"]) for item in store.list_results(workspace)
                     if item["operation"]=="fill-card" and item["report"].get("card_proof")==card_proof),None)
    if not chosen or chosen.workspace_id!=workspace or chosen.operation!="fill-card" or not chosen.report.get("card"):
        raise InputError("Use a complete saved fill card from this same tank study.")
    store.verify_result_sources(chosen)
    options["card_proof"]=chosen.report["card_proof"]
    data=chosen.report["card"]
    layout=data["geometry"]
    options.update({"floor_y":layout["floor_y"],"cells":layout["cells"],"ports":[
        {**row,"x":row["board_xy"][0],"y":row["board_xy"][1]} for row in layout["ports"]],
        "datum_span_mm":data["ref_span_mm"]})
    return data


def checkpoint_delta(expected, actual, tolerance):
    wanted=expected["levels_mm"]
    known=actual["levels_mm"]
    misses=[]
    different=[]
    evidence=[]
    for cell,height in wanted.items():
        seen=known.get(cell)
        delta=seen-height if seen is not None else None
        acceptable=abs(delta)<=tolerance if delta is not None else None
        if acceptable is None:
            misses.append(cell+" waterline")
        if acceptable is False:
            different.append(cell+" waterline")
        evidence.append({"chamber":cell,"recorded_mm":height,"return_mm":seen,
                         "difference_mm":rounded(delta),"same":acceptable})
    for port,state in expected["opening_states"].items():
        seen=actual["opening_states"].get(port)
        if seen in ("missing","unknown",None):
            misses.append(port+" observation")
        elif seen!=state:
            different.append(port+" indicator")
    return {"stage":expected["stage"],"expected_total_ml":expected["total_ml"],"returned_total_ml":actual["total_ml"],
            "original_sha256":actual["capture_sha256"],"measurements":evidence,"missing":misses,
            "inconsistent":different,"expected_windows":expected["opening_states"],"observed_windows":actual["opening_states"]}


def repeat(frames,options,card):
    layout,reads=samples(frames,options)
    faults=mark_errors(reads)
    trial_originals={row["capture_sha256"] for row in card["steps"]}
    asked={row["stage"]:row for row in card["steps"]}
    incoming={row.stage:row for row in reads if row.stage is not None}
    verified=[]
    conflicts=list(faults)
    missing=[]
    if has_missing_stamp(reads):
        missing.append("Each photograph needs its engraved tank, run and step marks.")
    for read in reads:
        if read.digest in trial_originals:
            conflicts.append("A selected photo is part of the original trial.")
        if read.tank is not None and read.tank!=card["tank"]:
            conflicts.append(f"Stage {read.stage} was captured on a different engraved tank.")
        if read.run is not None and read.run==card["trial_run"]:
            conflicts.append(f"Stage {read.stage} retains the original trial-run stamp.")
        if read.stage is not None and read.stage not in asked:
            conflicts.append(f"Stage {read.stage} is outside the original card.")
    for step,expected in asked.items():
        found=incoming.get(step)
        if found is None:
            missing.append(f"Independent photograph for step {step}")
            continue
        row=checkpoint_delta(expected,found.brief(),card["level_tolerance_mm"])
        missing.extend(f"Step {step}: {item}" for item in row["missing"])
        conflicts.extend(f"Step {step}: {item}" for item in row["inconsistent"])
        verified.append(row)
    state="different" if conflicts else "pending" if missing else "matches"
    result={"title":"Receive an independent fill return","return_state":state,
            "card_title":card["title"],"card_proof":options["card_proof"],"checkpoints":verified,
            "conflicts":conflicts,"missing":missing,
            "statistics":{"state":state,"expected_steps":len(asked),"photographed_steps":len(incoming),
                          "missing_observations":len(missing),"differences":len(conflicts)},
            "decision":{"usable":state=="matches","reason":{
                "different":"The independent checkpoint evidence differs from the saved card.",
                "pending":"Take independent observations of the unsupported steps or readings.",
                "matches":"The independent photographs match the waterlines and physical window indicators of the retained card.",
            }[state]}}
    return finish(frames,layout,reads,result)


def card_csv(report):
    card=report.get("card")
    if not card:
        raise InputError("Save a complete observed card before exporting the operation sheet.")
    stream=StringIO(newline="")
    writer=csv.writer(stream)
    writer.writerow(["Synthetic low-pressure teaching fixture","Tank",card["tank"],"Trial",card["trial_run"]])
    writer.writerow(["Retained card proof",report["card_proof"]])
    chambers=[row["id"] for row in card["geometry"]["cells"]]
    ports=[row["id"] for row in card["geometry"]["ports"]]
    writer.writerow(["Step","Operator action","Measured total ml",*chambers,*ports,"Original SHA-256"])
    for step in card["steps"]:
        action=step["action"]
        if action.startswith(("=","+","-","@")):
            action="'"+action
        writer.writerow([step["stage"],action,step["total_ml"],
                         *[step["levels_mm"][key] for key in chambers],
                         *[step["opening_states"][key] for key in ports],step["capture_sha256"]])
    return stream.getvalue().encode("utf-8")
