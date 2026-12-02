"""Coordinate registration and native pixel evidence for a clear teaching tank."""

from dataclasses import dataclass


import numpy as np

from .values import InputError, integer, mapping, point, sequence, text_value, value_range


DATUM = ((50., 53.), (590., 53.), (50., 356.))
DATUM_COLORS = ((179, 74, 204), (72, 221, 95), (236, 96, 111))
BOARD_WIDTH_MM = 270.
BASELINE = 315.
CELL_DEFAULTS = (
    {"id": "A", "left": 110, "right": 226, "ceiling": 110, "width_mm": 50, "depth_mm": 20},
    {"id": "B", "left": 262, "right": 378, "ceiling": 110, "width_mm": 50, "depth_mm": 20},
    {"id": "C", "left": 414, "right": 530, "ceiling": 110, "width_mm": 50, "depth_mm": 20},
)
PORT_DEFAULTS = (
    {"id": "AB-inlet", "left": "A", "right": "B", "kind": "water", "x": 244, "y": 288},
    {"id": "BC-inlet", "left": "B", "right": "C", "kind": "water", "x": 396, "y": 288},
    {"id": "B-vent", "left": "B", "right": "air", "kind": "vent", "x": 319, "y": 122},
    {"id": "C-vent", "left": "C", "right": "air", "kind": "vent", "x": 470, "y": 122},
)
RULER_SPAN = (548, 162, 548, 292)
RULER_COLOR = (246, 155, 61)
WATER = (44, 157, 207)
DRY = (203, 232, 229)
WATER_PORT = (69, 146, 220)
VENT_PORT = (231, 169, 77)
CLOSED_PORT = (132, 138, 145)
BLOCK_COLOUR = (91, 99, 114)
TRACE_RED = (221, 100, 108)
TRACE_GREEN = (103, 181, 101)
WITNESS_DARK = (22, 44, 51)
WITNESS_LIGHT = (217, 231, 221)
STAMP_ROWS = {"tank": (113, 75, 7), "run": (267, 75, 6), "stage": (423, 75, 5)}


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def read(cls, value, shape):
        fields = sequence(value, "Crop boundaries", 4, 4)
        left, right = [integer(fields[idx], "Bound x", 0, shape[1]-1) for idx in (0,2)]
        top, bottom = [integer(fields[idx], "Bound y", 0, shape[0]-1) for idx in (1,3)]
        if left > right or top > bottom:
            raise InputError("The crop boundaries are in reverse order.")
        return cls(left, top, right, bottom)

    def view(self, values):
        return values[self.top:self.bottom+1,self.left:self.right+1]


@dataclass(frozen=True)
class Cell:
    id: str
    left: int
    right: int
    ceiling: int
    baseline: int
    width_mm: float
    depth_mm: float

    @classmethod
    def read(cls, value, baseline):
        fields = mapping(value, "Water chamber")
        identifier = token(fields.get("id"), "Chamber ID")
        left = integer(fields.get("left"), "Chamber left", 72, 565)
        right = integer(fields.get("right"), "Chamber right", left+12, 575)
        roof = integer(fields.get("ceiling"), "Chamber roof", 97, baseline-10)
        return cls(identifier, left, right, roof, baseline,
                   value_range(fields.get("width_mm"), "Inside width in mm", 1, 300),
                   value_range(fields.get("depth_mm"), "Inside depth in mm", 1, 100))

    @property
    def stations(self):
        return tuple(round(self.left + offset *(self.right-self.left)) for offset in (.2,.5,.8))

    @property
    def area(self):
        return self.width_mm*self.depth_mm

    def report(self):
        return {"id":self.id,"left":self.left,"right":self.right,"ceiling":self.ceiling,
                "baseline":self.baseline,"width_mm":self.width_mm,"depth_mm":self.depth_mm,
                "area_mm2":self.area,"stations":list(self.stations)}


@dataclass(frozen=True)
class Port:
    id: str
    left: str
    right: str
    kind: str
    xy: tuple

    @classmethod
    def read(cls, value, cell_ids):
        fields = mapping(value, "Physical opening")
        identifier = token(fields.get("id"), "Opening ID")
        pair = tuple(token(fields.get(key), "Opening end") for key in ("left","right"))
        kind = fields.get("kind")
        if pair[0] == pair[1] or pair[0] not in cell_ids or pair[1] not in (*cell_ids, "air"):
            raise InputError("Every opening joins two distinct registered ends.")
        if kind not in ("water","vent") or (kind == "water" and pair[1] == "air"):
            raise InputError("Use a water opening between chambers or an air vent to an air space.")
        xy = (integer(fields.get("x"), "Opening x", 75, 575),
              integer(fields.get("y"), "Opening y", 95, 330))
        return cls(identifier, *pair, kind, xy)

    def report(self):
        return {"id":self.id,"left":self.left,"right":self.right,"kind":self.kind,"board_xy":list(self.xy)}


def token(value, label):
    name = text_value(value, label, 36)
    if not name.isascii() or any(not (char.isalnum() or char in "_-") for char in name):
        raise InputError(f"{label} needs plain letters, digits, underscores or hyphens.")
    return name


def unique(items, label):
    if len({row.id for row in items}) != len(items):
        raise InputError(f"Every {label} needs a different identifier.")
    return tuple(items)


@dataclass(frozen=True)
class Layout:
    cells: tuple
    ports: tuple
    baseline: int

    @classmethod
    def read(cls, options):
        baseline = integer(options.get("floor_y", BASELINE), "Water basin floor", 140, 332)
        cells = unique([Cell.read(row,baseline) for row in
                        sequence(options.get("cells",CELL_DEFAULTS),"Water chambers",2,6)],"chamber")
        ordered = sorted(cells,key=lambda row:row.left)
        if any(a.right >= b.left for a,b in zip(ordered,ordered[1:])):
            raise InputError("Chamber interiors need separate horizontal inspection regions.")
        ports = unique([Port.read(row,[c.id for c in cells]) for row in
                        sequence(options.get("ports",PORT_DEFAULTS),"Physical openings",1,18)],"opening")
        return cls(cells,ports,baseline)

    def report(self):
        return {"floor_y":self.baseline,"cells":[item.report() for item in self.cells],
                "ports":[item.report() for item in self.ports]}


def matched(pixels, color, tolerance):
    return np.sum((np.asarray(pixels,dtype=np.float64)-np.asarray(color))**2,axis=-1)**.5 <= tolerance


def observed_centre(frame, expected, target, radius):
    x,y=map(round,expected)
    lowx,highx=max(x-radius,0),min(x+radius+1,frame.shape[1])
    lowy,highy=max(y-radius,0),min(y+radius+1,frame.shape[0])
    if highx<=lowx or highy<=lowy:
        return None
    available=frame.valid[lowy:highy,lowx:highx]
    pixels=frame.rgb[lowy:highy,lowx:highx]
    iy,ix=np.nonzero(available & matched(pixels,target,31))
    if len(ix)<12:
        return None
    return float(np.median(ix)+lowx),float(np.median(iy)+lowy)


@dataclass
class Plate:
    source: object
    affine: np.ndarray
    raw_targets: tuple
    mm: float

    @classmethod
    def read(cls, frame, params):
        guessed=tuple(point(item,"Native fiducial") for item in
                      sequence(params.get("fiducials",DATUM),"Three native fiducials",3,3))
        radius=integer(params.get("fiducial_radius",12),"Fiducial search radius",3,35)
        seen=tuple(observed_centre(frame,origin,color,radius)
                   for origin,color in zip(guessed,DATUM_COLORS,strict=True))
        if None in seen:
            raise InputError("Three painted fiducials must have original support. Check capture registration.")
        known=np.column_stack((np.asarray(DATUM),np.ones(3)))
        affine=np.linalg.solve(known,np.asarray(seen))
        scales=np.linalg.svd(affine[:2],compute_uv=False)
        if scales[-1]<.28 or scales[0]>2.4 or scales[0]/scales[-1]>2.1 or np.linalg.det(affine[:2])<=0:
            raise InputError("The fiducials are crossed or outside the supported flat bench view.")
        span=value_range(params.get("datum_span_mm",BOARD_WIDTH_MM),"Reference span in millimetres",30,750)
        return cls(frame,affine,seen,span/(DATUM[1][0]-DATUM[0][0]))

    def native(self, coords):
        values=np.asarray(coords,dtype=float)
        return values @ self.affine[:2]+self.affine[2]

    def sample(self, coords):
        xy=np.floor(self.native(coords)+.5).astype(int)
        x,y=xy[...,0],xy[...,1]
        height,width=self.source.shape
        in_frame=(x>=0)&(x<width)&(y>=0)&(y<height)
        clipped_x,clipped_y=np.clip(x,0,width-1),np.clip(y,0,height-1)
        return self.source.rgb[clipped_y,clipped_x],in_frame & self.source.valid[clipped_y,clipped_x],xy

    def selection(self, coords, radius=2):
        selected=np.zeros(self.source.shape,dtype=bool)
        for x,y in self.native(np.asarray(coords).reshape(-1,2)).round().astype(int):
            if 0<=x<self.source.shape[1] and 0<=y<self.source.shape[0]:
                selected[max(y-radius,0):y+radius+1,max(x-radius,0):x+radius+1]=True
        return selected

    def report(self):
        return {"native_fiducials":[list(pair) for pair in self.raw_targets],
                "bench_mm_per_unit":self.mm,"grid":list(self.source.shape),
                "source_sha256":self.source.metadata.original_sha256,
                "support_sha256":self.source.metadata.support_sha256}


def native_layers(frame, regions, uncertain=None):
    from .colour import rgb_luma
    output={"main":np.where(frame.valid,rgb_luma(frame.rgb),np.nan),
            "support":frame.valid,"selection":regions & frame.valid}
    if uncertain is not None:
        output["uncertain"]=uncertain
    return output


def options_for(options,index):
    presets=options.get("captures_by_order",[])
    if not presets:
        return options
    given=sequence(presets,"Per-capture alignment",1,16)
    if index>=len(given):
        return options
    return options | mapping(given[index],"Local capture alignment")
