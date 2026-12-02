"""Read calibrated water, dry headroom, and explicit opening evidence in actual pixels."""

from dataclasses import dataclass

import numpy as np

from .bench_geometry import (
    BLOCK_COLOUR, CLOSED_PORT, DATUM, DRY, RULER_COLOR, RULER_SPAN, STAMP_ROWS, TRACE_GREEN,
    TRACE_RED, VENT_PORT, WATER, WATER_PORT, WITNESS_DARK, WITNESS_LIGHT,
    Layout, Plate, matched, native_layers,
)
from .values import InputError, integer, point, rounded, sequence, value_range


CLEARANCE = 5
PATCH_RADIUS = 3


def patch(plate, xy, radius=PATCH_RADIUS):
    x,y=xy
    offsets=np.arange(-radius,radius+1)
    xx,yy=np.meshgrid(x+offsets,y+offsets)
    pixels,keep,native=plate.sample(np.stack((xx,yy),axis=-1))
    observed=pixels[keep]
    return observed,native[keep],len(observed)/keep.size


def colour_read(plate, xy, choices, tolerance=34, minimum=.68):
    pixels,native,ratio=patch(plate,xy)
    value={"board_xy":list(xy),"measured_fraction":rounded(ratio,4),
           "native_xy":list(map(int,plate.native(xy).round())),
           "supported_samples":len(native)}
    if ratio<minimum:
        return value | {"observed":"missing","rgb":None}
    rgb=np.median(pixels,axis=0)
    matches=[name for name,color in choices.items()
             if float(np.mean(matched(pixels,color,tolerance)))>=minimum]
    return value | {"observed":matches[0] if len(matches)==1 else "unknown",
                    "rgb":[round(float(channel),1) for channel in rgb]}


def bit_points(row):
    x,y,count=STAMP_ROWS[row]
    return [(x+12*offset,y) for offset in range(count)]


def stamp(plate):
    result={}
    for row in STAMP_ROWS:
        bits=[colour_read(plate,xy,{"one":WITNESS_DARK,"zero":WITNESS_LIGHT},tolerance=27)
              for xy in bit_points(row)]
        value=None
        if all(bit["observed"] in ("zero","one") for bit in bits):
            value=sum((bit["observed"]=="one") << idx for idx,bit in enumerate(bits))
        result[row]={"value":value,"bits":bits}
    return result


def ruler(plate, options):
    x0,y0,x1,y1=RULER_SPAN
    actual=value_range(options.get("ruler_mark_mm",65),"Photographed ruler interval",4,350)
    tolerance=value_range(options.get("ruler_tolerance_mm",1),"Ruler agreement in mm",0.05,15)
    ends=[colour_read(plate,xy,{"tick":RULER_COLOR}) for xy in [(x0,y0),(x1,y1)]]
    length=float(np.hypot(x1-x0,y1-y0)*plate.mm)
    visible=all(item["observed"]=="tick" for item in ends)
    return {"ends":ends,"expected_mm":actual,"calibrated_interval_mm":rounded(length),
            "same_scale":abs(length-actual)<=tolerance if visible else None}


def water_rows(plate, cell, station, cutoff, wanted):
    ys=np.arange(cell.ceiling+CLEARANCE, cell.baseline-CLEARANCE+1)
    xx,yy=np.meshgrid(np.arange(station-3,station+4),ys)
    rgb,keep,native=plate.sample(np.stack((xx,yy),axis=-1))
    definitely_wet=keep & matched(rgb,WATER,cutoff)
    definitely_dry=keep & matched(rgb,DRY,cutoff)
    samples=keep.sum(axis=1)
    wet=(definitely_wet.sum(axis=1)>=wanted)&(samples>=wanted)
    dry=(definitely_dry.sum(axis=1)>=wanted)&(samples>=wanted)
    labels=np.where(wet & ~dry,"wet",np.where(dry & ~wet,"dry","unknown"))
    return ys, labels, native[:,3], samples


@dataclass(frozen=True)
class LocalLevel:
    row: int | None
    state: str
    board_x: int
    support: float
    native_xy: tuple | None
    dry_high: int | None
    wet_low: int | None

    def report(self,plate,cell):
        height=(cell.baseline-self.row)*plate.mm if self.row is not None else None
        return {"board_x":self.board_x,"boundary_board_y":self.row,"state":self.state,
                "level_mm":rounded(height),"native_xy":list(self.native_xy) if self.native_xy else None,
                "known_fraction":rounded(self.support,4),"last_dry_row":self.dry_high,
                "first_wet_row":self.wet_low}


def local_level(plate, cell, station, options):
    cutoff=value_range(options.get("colour_distance",42),"Tank colour distance",13,57)
    wanted=integer(options.get("minimum_row_pixels",5),"Measured pixels per strip row",4,7)
    ys,labels,coordinates,_=water_rows(plate,cell,station,cutoff,wanted)
    support=float(np.mean(labels!="unknown"))
    d=np.flatnonzero(labels=="dry")
    w=np.flatnonzero(labels=="wet")
    last_dry,first_wet=(int(ys[d[-1]]) if len(d) else None,int(ys[w[0]]) if len(w) else None)
    coords=None
    row=None
    if len(d)==len(ys):
        state,row="dry",cell.baseline
    elif len(w)==len(ys):
        state="beyond-upper-window"
    elif len(w)>1 and len(d)>1:
        if d[-1]>=w[0]:
            state="mixed"
        elif w[0]-d[-1]>2:
            state="boundary-missing"
        else:
            state,row="line",first_wet
            coords=tuple(map(int,coordinates[w[0]]))
    else:
        state="unmeasured"
    return LocalLevel(row,state,station,support,coords,last_dry,first_wet)


def cell_waterline(plate, cell, options):
    stations=[local_level(plate,cell,x,options) for x in cell.stations]
    lines=[t.row for t in stations if t.state=="line"]
    clip_tolerance=value_range(options.get("station_tolerance_mm",1.5),
                               "Horizontal waterline agreement",.25,6)
    qualified=[t for t in stations if t.row is not None]
    level=None
    if sum(item.state=="dry" for item in stations)>=2 and not any(item.wet_low is not None for item in stations):
        state,level="dry",0.
    elif len(lines)>=2 and (max(lines)-min(lines))*plate.mm<=clip_tolerance:
        state,level="observed",(cell.baseline-float(np.median(lines)))*plate.mm
    elif len(lines)>=2 or len(qualified)==len(stations) or any(t.state=="mixed" for t in stations):
        state="inconsistent"
    else:
        state="missing"
    return {"id":cell.id,"state":state,"level_mm":rounded(level),
            "volume_ml":rounded(level*cell.area/1000 if level is not None else None),
            "three_station_read":[item.report(plate,cell) for item in stations],
            "top_mm":rounded((cell.baseline-cell.ceiling)*plate.mm)}


def window(plate, port):
    palette={"water_open":WATER_PORT,"vent_open":VENT_PORT,"closed":CLOSED_PORT}
    read=colour_read(plate,port.xy,palette)
    expected=port.kind+"_open"
    state=read["observed"]
    if state.endswith("_open") and state!=expected:
        state="wrong-kind"
    return port.report() | read | {"state":state}


def ordinary_snapshot(plate,layout,opts):
    heights=[cell_waterline(plate,cell,opts) for cell in layout.cells]
    ports=[window(plate,port) for port in layout.ports]
    marks=stamp(plate)
    return {"levels":heights,"openings":ports,"marks":marks,
            "total_observed_ml":rounded(sum(level["volume_ml"] for level in heights))
                                if all(level["volume_ml"] is not None for level in heights) else None}


def mark_layer(layout):
    return [*DATUM,*[xy for row in STAMP_ROWS for xy in bit_points(row)],
            *[port.xy for port in layout.ports],
            *[(x,y) for cell in layout.cells for x in cell.stations
                for y in range(cell.ceiling+CLEARANCE,cell.baseline-CLEARANCE+1,4)]]


def report(frame,opts,title,work):
    plate=Plate.read(frame,opts)
    layout=Layout.read(opts)
    result,position=work(plate,layout)
    region=plate.selection(position)
    return {"title":title,"calibration":plate.report(),"layout":layout.report()} | result,native_layers(frame,region)


def layout_tool(frame,opts):
    def tool(plate,layout):
        scale=ruler(plate,opts)
        out={"statistics":{"chambers":len(layout.cells),"openings":len(layout.ports),
                           "independent_ruler_present":scale["same_scale"] is not None},
             "ruler_evidence":scale,"marks":stamp(plate)}
        return out,[*DATUM,*[port.xy for port in layout.ports],
                    *(item["board_xy"] for item in scale["ends"])]
    return report(frame,opts,"Calibrate transparent vessel",tool)


def opening_tool(frame,opts):
    def tool(plate,layout):
        values=[window(plate,port) for port in layout.ports]
        return {"openings":values,"statistics":{"open":sum(row["state"].endswith("_open") for row in values),
                "closed":sum(row["state"]=="closed" for row in values),
                "undetermined":sum(row["state"] in ("unknown","missing","wrong-kind") for row in values)}},[port.xy for port in layout.ports]
    return report(frame,opts,"Partition and vent window ledger",tool)


def levels_tool(frame,opts):
    def tool(plate,layout):
        data=ordinary_snapshot(plate,layout,opts)
        return {"levels":data["levels"],"marks":data["marks"],
                "statistics":{"total_observed_ml":data["total_observed_ml"],
                "readable_chambers":sum(row["level_mm"] is not None for row in data["levels"])}},mark_layer(layout)
    return report(frame,opts,"Waterline and observed volume",tool)


def headroom_tool(frame,opts):
    def tool(plate,layout):
        rows=[]
        for cell in layout.cells:
            height=cell_waterline(plate,cell,opts)
            sample=(cell.stations[0],cell.ceiling+12)
            roof=colour_read(plate,sample,{"dry":DRY,"wet":WATER})
            room=height["top_mm"]-height["level_mm"] if height["level_mm"] is not None and roof["observed"]=="dry" else None
            rows.append({"id":cell.id,"dry_roof_sample":roof,"height":height,
                         "geometric_dry_headroom_mm":rounded(room),"dry_space_ml":rounded(room*cell.area/1000 if room is not None else None)})
        return {"headroom":rows,"statistics":{"proven_dry_roofs":sum(row["geometric_dry_headroom_mm"] is not None for row in rows)},
                "meaning":"A supported dry roof describes visible headroom and does not identify whether it is vented."},mark_layer(layout)
    return report(frame,opts,"Visible dry headroom",tool)


def physical_stamp_tool(frame,opts):
    return report(frame,opts,"Photographed tank and step stamp",lambda plate,_:(
        {"marks":stamp(plate),"statistics":{"engraved_fields":len(STAMP_ROWS)}},
        [xy for row in STAMP_ROWS for xy in bit_points(row)],
    ))


def tracer_tool(frame,opts):
    focus=sequence(opts.get("tracer_points",[(230,222),(250,222),(382,230),(403,230)]),"Tracer sites",1,30)
    samples=[point(item,"Tracer board position") for item in focus]
    def tool(plate,layout):
        palette={"red":TRACE_RED,"green":TRACE_GREEN,"dry":DRY,"water":WATER,"outside":BLOCK_COLOUR}
        rows=[colour_read(plate,xy,palette) for xy in samples]
        return {"tracer":rows,"marks":stamp(plate),"statistics":{"supported":sum(row["observed"]!="missing" for row in rows),
                 "red_sites":sum(row["observed"]=="red" for row in rows),
                 "green_sites":sum(row["observed"]=="green" for row in rows)}},samples
    return report(frame,opts,"Native isolated dye witness",tool)


def native_crop(frame,options):
    points=sequence(options.get("line",options.get("markers",[])),"Opposite crop corners",2,2)
    first,second=(point(item,"Native crop corner") for item in points)
    left,right=sorted(round(x) for x in (first[0],second[0]))
    top,bottom=sorted(round(y) for y in (first[1],second[1]))
    from .bench_geometry import Box
    bounds=Box.read([left,top,right,bottom],frame.shape)
    region=np.zeros(frame.shape,dtype=bool)
    bounds.view(region)[:]=True
    size=(right-left+1)*(bottom-top+1)
    count=int((region & frame.valid).sum())
    return {"title":"Exact source-pixel crop","guidance":{"crop_bounds":[left,top,right,bottom]},
            "statistics":{"native_pixels":size,"support_pixels":count,"missing":size-count}},native_layers(frame,region)
