"""Compile photographed fill checkpoints into a reproducible small teaching operation card."""

from collections import Counter, deque
from dataclasses import dataclass

from .bench_geometry import Layout, Plate, native_layers, options_for
from .observations import mark_layer, ordinary_snapshot
from .store import hash_data, json_text
from .values import InputError, integer, mapping, rounded, sequence, text_value, value_range


MAX_STAGES=9


@dataclass(frozen=True)
class Sample:
    plate: Plate
    source: dict

    @property
    def tank(self):
        return self.source["marks"]["tank"]["value"]

    @property
    def run(self):
        return self.source["marks"]["run"]["value"]

    @property
    def stage(self):
        return self.source["marks"]["stage"]["value"]

    @property
    def digest(self):
        return self.plate.source.metadata.original_sha256

    def is_complete(self):
        return self.source["total_observed_ml"] is not None and all(
            port["state"].endswith("_open") or port["state"]=="closed"
            for port in self.source["openings"]
        )

    def brief(self):
        return {"stage":self.stage,"tank":self.tank,"run":self.run,"capture_sha256":self.digest,
                "total_ml":self.source["total_observed_ml"],
                "levels_mm":{read["id"]:read["level_mm"] for read in self.source["levels"]},
                "opening_states":{port["id"]:port["state"] for port in self.source["openings"]},
                "supported":self.is_complete()}


def samples(frames, options):
    layout=Layout.read(options)
    reads=[]
    for index,frame in enumerate(frames):
        capture=options_for(options,index)
        plate=Plate.read(frame,capture)
        reads.append(Sample(plate,ordinary_snapshot(plate,layout,capture)))
    return layout,reads


def finish(frames,layout,readings,result):
    ref=readings[0].plate
    region=ref.selection(mark_layer(layout))
    report={"layout":layout.report(),"calibration":ref.report(),
            "native_snapshot_evidence":[read.source for read in readings]}
    return report | result,native_layers(frames[0],region)


def mark_errors(reads, permitted_run=None):
    faults=[]
    if len({item.digest for item in reads})!=len(reads):
        faults.append("A photograph was reused for multiple stages.")
    if len({item.tank for item in reads if item.tank is not None})>1:
        faults.append("The original tank marks refer to different fixtures.")
    if len({item.run for item in reads if item.run is not None})>1:
        faults.append("The steps refer to different physically marked runs.")
    if permitted_run is not None and any(item.run!=permitted_run for item in reads):
        faults.append("The original stamp does not match the selected run.")
    stages=Counter(item.stage for item in reads if item.stage is not None)
    if any(count>1 for count in stages.values()):
        faults.append("More than one capture claims a step mark.")
    return faults


def has_missing_stamp(reads):
    return any(item.stage is None or item.tank is None or item.run is None for item in reads)


def static_components(cells, edges):
    available=set(cells)
    neighbours={name:set() for name in cells}
    for a,b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    components=[]
    while available:
        origin=min(available)
        group=[]
        seen={origin}
        queue=deque((origin,))
        while queue:
            node=queue.popleft()
            group.append(node)
            next_nodes=neighbours[node]-seen
            queue.extend(sorted(next_nodes))
            seen|=next_nodes
        available-=seen
        components.append(sorted(group))
    return components


def opening_map(frame,options):
    layout,reads=samples((frame,),options)
    read=reads[0]
    paths=[(row["left"],row["right"]) for row in read.source["openings"]
           if row["state"]=="water_open"]
    components=static_components([cell.id for cell in layout.cells],paths)
    vents=[row["id"] for row in read.source["openings"] if row["state"]=="vent_open"]
    return finish((frame,),layout,reads,{"title":"Photographed opening map","snapshot":read.brief(),
                   "mechanical_water_groups":components,"open_vent_handles":vents,
                   "statistics":{"connected_water_groups":len(components),"visible_vent_handles_open":len(vents)},
                   "meaning":"The mechanical indicators establish indicated openings for this image only."})


def numbered_actions(options, shown):
    given=sequence(options.get("steps",[]),"Operator actions",0,MAX_STAGES)
    phrases={}
    for item in given:
        row=mapping(item,"Action line")
        number=integer(row.get("stage"),"Engraved step number",0,31)
        if number in phrases or number not in shown:
            raise InputError("Each action must refer to one different engraved stage in these originals.")
        phrases[number]=text_value(row.get("instruction"),"Action",164)
    return phrases


def checkpoints(frames,options):
    layout,reads=samples(frames,options)
    faults=mark_errors(reads)
    if has_missing_stamp(reads):
        faults.append("One or more photographs lack the engraved tank, run or step mark.")
    rows=[item.brief() for item in sorted(reads,key=lambda item:(item.stage is None,item.stage or 0))]
    shown={row["stage"] for row in rows if row["stage"] is not None}
    actions=numbered_actions(options,shown)
    last_volume=None
    for row in rows:
        volume=row["total_ml"]
        row["action"]=actions.get(row["stage"],"Record the supported level and each window shown on the card.")
        row["change_ml"]=rounded(volume-last_volume) if volume is not None and last_volume is not None else None
        last_volume=volume
    return layout,reads,rows,faults


def timeline(frames,options):
    layout,reads,rows,faults=checkpoints(frames,options)
    return finish(frames,layout,reads,{"title":"Photographed filling progress",
                   "timeline":rows,"conflicts":faults,"statistics":{"photographed_steps":len(rows),
                   "complete_steps":sum(row["supported"] for row in rows)},
                   "decision":{"usable":not faults,"reason":"; ".join(faults) if faults else
                               "Ordered these original photos by their physical step marks."}})


def card(frames,options):
    layout,reads,rows,faults=checkpoints(frames,options)
    tolerance=value_range(options.get("level_tolerance_mm",1),"Allowed repeat level difference in mm",.25,6)
    title=text_value(options.get("card_title","Clear tank teaching fill"),"Card title",76)
    stages=[row["stage"] for row in rows]
    incomplete=not all(row["supported"] for row in rows)
    contiguous=isinstance(stages[0],int) and stages==list(range(stages[0],stages[0]+len(stages)))
    data={"title":title,"tank":rows[0]["tank"],"trial_run":rows[0]["run"],"steps":rows,
          "geometry":layout.report(),"ref_span_mm":rounded(reads[0].plate.mm*540),
          "level_tolerance_mm":tolerance}
    issues=faults+[reason for condition,reason in (
        (incomplete,"One or more photographed checkpoints lack supported levels or window states."),
        (not contiguous,"Photograph each consecutive step in this operating card."),
    ) if condition]
    approved=not issues
    return finish(frames,layout,reads,{"title":"Build an observed fill card",
                   "timeline":rows,"conflicts":issues,"card":data if approved else None,
                   "card_proof":hash_data(json_text(data).encode()) if approved else None,
                   "statistics":{"steps":len(rows),"ready":approved},
                   "decision":{"usable":approved,"reason":"; ".join(issues) if issues else
                         "The photographed checkpoints are complete. Save this observed operating card for an independent return."}})


def tracer_history(frames,options):
    from .observations import tracer_tool
    layout,reads=samples(frames,options)
    faults=mark_errors(reads)
    if has_missing_stamp(reads):
        faults.append("One or more photographs lack the engraved tank, run or step mark.")
    pairs=sorted(enumerate(reads),key=lambda item:(item[1].stage is None,item[1].stage or 0))
    rows=[]
    for index,read in pairs:
        result,_=tracer_tool(frames[index],options_for(options,index))
        for observation in result["tracer"]:
            rows.append({"stage":read.stage,"original_sha256":read.digest}|observation)
    return finish(frames,layout,reads,{"title":"Compare isolated dye exposure times",
                    "tracer_series":rows,"conflicts":faults,
                    "statistics":{"samples":len(rows),"supported":sum(row["observed"]!="missing" for row in rows)},
                    "decision":{"usable":not faults,"reason":"; ".join(faults) if faults else
                         "Native colour observations are ordered by their photographed step marks."}})
