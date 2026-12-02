"""Explicitly synthetic low-head water-chart photos and nonmodal support masks."""

from dataclasses import dataclass
from datetime import datetime,timedelta,timezone
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from .bench_geometry import (
    BASELINE, BLOCK_COLOUR, CELL_DEFAULTS, CLOSED_PORT, DATUM, DATUM_COLORS, DRY, PORT_DEFAULTS,
    RULER_COLOR, RULER_SPAN, TRACE_GREEN, TRACE_RED, VENT_PORT, WATER, WATER_PORT, WITNESS_DARK,
    WITNESS_LIGHT,
)
from .frame import from_upload
from .observations import bit_points


TRAINING_SOURCE="hydraulicog-teaching-case-37-v1"
TRAINING_LABEL="HT-37 · Synthetic water and air teaching tank"
WIDTH,HEIGHT=640,391
BORDER=(30,48,59)
LABEL=(225,231,216)
DATE=datetime(2026,12,2,8,0,tzinfo=timezone.utc)


@dataclass(frozen=True)
class Take:
    name: str
    run: int
    stage: int
    levels: tuple
    open_ports: tuple
    phase: str="stage"
    hidden: str | None=None
    dyes: tuple=()
    tank: int=37


OPEN_LOW=("AB-inlet","BC-inlet","B-vent","C-vent")
OPEN_END=("AB-inlet","BC-inlet","C-vent")
LEVELS=((0,0,0),(31,25,25),(62,53,53))
TAKES=(
    Take("01 · Layout · empty reference",1,0,LEVELS[0],OPEN_LOW,"layout"),
    Take("02 · Trial · first fill",1,1,LEVELS[1],OPEN_LOW),
    Take("03 · Trial · terminal fill",1,2,LEVELS[2],OPEN_END),
    Take("04 · Return A · empty",2,0,LEVELS[0],OPEN_LOW,"return"),
    Take("05 · Return A · first fill",2,1,LEVELS[1],OPEN_LOW,"return"),
    Take("06 · Return A · terminal fill",2,2,LEVELS[2],OPEN_END,"return"),
    Take("07 · Return B · empty",3,0,LEVELS[0],OPEN_LOW,"return"),
    Take("08 · Return B · first fill",3,1,LEVELS[1],OPEN_LOW,"return"),
    Take("09 · Return B · changed cavity fill",3,2,(62,48,58),OPEN_END,"return"),
    Take("10 · Return C · guarded vent",2,2,LEVELS[2],OPEN_END,"return","C-vent"),
    Take("11 · Dye · isolation",4,0,(60,60,60),(),"tracer",dyes=((230,222,"red"),(403,230,"green"))),
    Take("12 · Dye · intermediate",4,1,(60,60,60),(),"tracer",dyes=((230,222,"red"),(403,230,"green"),(250,222,"red"))),
    Take("13 · Dye · review",4,2,(60,60,60),(),"tracer",dyes=((230,222,"red"),(403,230,"green"),(250,222,"red"),(382,230,"green"))),
)


def encode(painter,xys,n):
    for index,(x,y) in enumerate(xys):
        value=WITNESS_DARK if n & (1<<index) else WITNESS_LIGHT
        painter.rectangle((x-5,y-4,x+5,y+4),fill=value)


def label(painter,position,words,size):
    painter.text(position,words,fill=LABEL,font=ImageFont.load_default(size=size))


def board(take):
    image=Image.new("RGB",(WIDTH,HEIGHT),(20,34,42))
    support=Image.new("L",(WIDTH,HEIGHT),255)
    draw=ImageDraw.Draw(image)
    mask=ImageDraw.Draw(support)
    draw.rounded_rectangle((29,29,609,372),radius=13,fill=(43,65,73),outline=(131,155,157),width=2)
    for (x,y),colour in zip(DATUM,DATUM_COLORS,strict=True):
        draw.rectangle((x-7,y-7,x+7,y+7),fill=colour)
    for key,val in (("tank",take.tank),("run",take.run),("stage",take.stage)):
        encode(draw,bit_points(key),val)
    label(draw,(111,55),"TANK",10)
    label(draw,(265,55),"RUN",10)
    label(draw,(422,55),"STEP",10)
    label(draw,(89,35),"HYDRAULIC LOG · SIMULATED BENCH",13)
    label(draw,(93,342),"SIMULATED LOW-HEAD TEACHING EXPOSURE",12)
    label(draw,(93,357),take.name.removeprefix(take.name[:5]),11)
    return image,support,draw,mask


def vessel(draw,take):
    draw.rounded_rectangle((91,98,541,323),radius=9,fill=BLOCK_COLOUR,outline=BORDER,width=5)
    draw.line((94,318,539,318),fill=(143,161,169),width=2)
    for definition,height in zip(CELL_DEFAULTS,take.levels,strict=True):
        left,right,top=definition["left"],definition["right"],definition["ceiling"]
        draw.rectangle((left,top,right,BASELINE),fill=DRY,outline=(151,176,174),width=2)
        if height:
            boundary=round(BASELINE-height/.5)
            draw.rectangle((left+2,boundary,right-2,BASELINE-2),fill=WATER)
            draw.line((left+4,boundary,right-4,boundary),fill=(39,147,204),width=1)
        x=(left+right)//2
        label(draw,(x-4,324),definition["id"],10)
    x0,y0,_,y1=RULER_SPAN
    draw.line((x0,y0,x0,y1),fill=RULER_COLOR,width=2)
    for y in range(y0,y1+1,13):
        draw.line((x0,y,x0+8,y),fill=RULER_COLOR,width=2)
    for y in (y0,y1):
        draw.rectangle((x0-4,y-4,x0+4,y+4),fill=RULER_COLOR)
    label(draw,(550,219),"65 mm",10)


def paint_ports(draw, mask, take, definitions=PORT_DEFAULTS):
    for definition in definitions:
        x,y=definition["x"],definition["y"]
        is_open=definition["id"] in take.open_ports
        open_color=VENT_PORT if definition["kind"]=="vent" else WATER_PORT
        color=open_color if is_open else CLOSED_PORT
        draw.ellipse((x-10,y-10,x+10,y+10),fill=BORDER)
        draw.rectangle((x-6,y-5,x+6,y+5),fill=color)
        if take.hidden==definition["id"]:
            draw.rectangle((x-11,y-10,x+11,y+10),fill=(120,112,144))
            mask.rectangle((x-11,y-10,x+11,y+10),fill=0)


def paint_dyes(draw,take):
    for x,y,name in take.dyes:
        color=TRACE_RED if name=="red" else TRACE_GREEN
        draw.ellipse((x-6,y-6,x+6,y+6),fill=color)


def independently_render(image,support,sequence):
    dx=(sequence%5)-2
    dy=(sequence*2%5)-2
    transform=(1,0,-dx,0,1,-dy)
    exposure=image.transform(image.size,Image.Transform.AFFINE,transform,resample=Image.Resampling.BILINEAR,fillcolor=(18,31,40))
    mask=support.transform(support.size,Image.Transform.AFFINE,transform,resample=Image.Resampling.NEAREST,fillcolor=0)
    noise=np.random.default_rng(sequence+163).integers(-2,3,(HEIGHT,WIDTH,1),dtype=np.int16)
    return Image.fromarray(np.uint8(np.clip(np.asarray(exposure,dtype=np.int16)+noise,0,255))),mask


def png(image):
    data=BytesIO()
    image.save(data,"PNG",compress_level=4)
    return data.getvalue()


def picture(take,sequence):
    image,support,draw,mask=board(take)
    vessel(draw,take)
    paint_ports(draw,mask,take)
    paint_dyes(draw,take)
    return independently_render(image,support,sequence)


def survey_frames():
    frames=[]
    for index,take in enumerate(TAKES):
        photo,mask=picture(take,index)
        fields={"name":take.name,"captured_at":(DATE+timedelta(minutes=7*index)).isoformat(),
                "orientation":"upright","light_mode":"transmitted","specimen_kind":take.phase,
                "specimen_part":"returned" if take.phase=="return" else "dry" if not sum(take.levels) else "filling",
                "instrument":"Simulated flat tank camera","mm_per_pixel":.5,
                "notes":"Procedurally rendered low-head water teaching fixture. No physical measurement."}
        frames.append(from_upload(png(photo),fields,png(mask),source_name=f"synthetic-tank-{index+1}.png",
                                 support_name=f"synthetic-support-{index+1}.png",synthetic=True))
    return frames
