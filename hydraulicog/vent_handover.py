"""Shared-yoke exhaust handover for the V226 transparent teaching tank.

One trip is photographed at four trigger moments (teaching canonical 0, 7, 9,
16 s).  B and C share one engraved yoke x in 0..12 mm with

    B throat = 39 + x mm,      C throat = 51 - x mm.

A circuit can only be guaranteed to vent on one real shared timeline when its
read water level is strictly below the actual throat and the yoke is not in
its single two-second change.  Water is linearly interpolated between the
observed trigger moments.  Dry/wet colour-change strips gate each stable
holding segment: a wet segment-end strip withholds the whole segment from the
continuously-dry sign-off; missing or ambiguous reads leave the segment
pending.

The module also synthesises the normal-program colour PNG fixture (original
order plus independent field returns, including the wet-B and shared-mask
cases) so the whole workflow is repeatable on the original page.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import csv
from io import StringIO

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from .bench_geometry import (
    BASELINE, BLOCK_COLOUR, CELL_DEFAULTS, CLOSED_PORT, DATUM, DATUM_COLORS,
    DRY, Layout, Plate, RULER_COLOR, RULER_SPAN, VENT_PORT, WATER, WATER_PORT,
    WITNESS_DARK, WITNESS_LIGHT, native_layers,
)
from .demo import BORDER, png
from .frame import from_upload
from .observations import colour_read, ordinary_snapshot
from .store import hash_data, json_text
from .values import InputError, instant, integer, rounded, sequence, text_value, value_range


VENT_SOURCE = "hydraulicog-vent-handover-226-v1"
VENT_LABEL = "V226 · Shared-yoke exhaust handover (synthetic transparent tank)"
VENT_LOCATION = "Synthetic V226 batch: original four-trigger trip, wet-B return and shared-mask return"

WIDTH, HEIGHT = 640, 391
VENT_DATE = datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc)

# Exact calibration convention given for this batch (original board pixels).
YOKE_ROW = 337
YOKE_ORIGIN_X = 307          # purple tip column at x = 0 mm
YOKE_PX_PER_MM = 4.0        # four original cells per millimetre
YOKE_MAX_MM = 12.0
YOKE_COLOR = (211, 72, 159)  # near the painted purple tip
YOKE_BAND_HALF = 6

STRIP_SITES = {"B": (259, 338), "C": (449, 338)}
STRIP_DRY = (190, 205, 105)  # green-yellow
STRIP_WET = (196, 58, 94)    # magenta
STRIP_CHANNEL_TOL = 10       # each channel may differ by 10

CHANGE_SECONDS = 2.0
DUAL_TARGET_S = 13.0
FULL_RUN_S = 16.0

# Teaching canonical four moments and levels (A is context, constant 46).
MOMENTS_S = (0, 7, 9, 16)
CANONICAL_LEVELS = {
    "A": (46, 46, 46, 46),
    "B": (50, 50, 32, 32),
    "C": (32, 32, 50, 50),
}
ORIGINAL_YOKE = (12.0, 12.0, 0.0, 0.0)

OPEN_ALL = ("AB-inlet", "BC-inlet", "B-vent", "C-vent")

# Extended engraved codes for the vent batch: workpiece is 8 bits (226),
# shift 6 bits, step 4 bits, all read LSB-first like the ordinary stamps.
VENT_STAMP_ROWS = {"workpiece": (113, 75, 8), "shift": (267, 75, 6), "step": (423, 75, 4)}


# ---------------------------------------------------------------------------
# Fixture synthesis
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VentSpec:
    group: str
    index: int
    t_s: float
    name: str
    base: datetime
    shift: int
    step: int
    levels: tuple          # A, B, C millimetres
    yoke_x: float
    strips: tuple          # (("B", "dry"|"wet"), ("C", ...))
    kind: str = "stage"    # capture metadata specimen_kind
    part: str = "filling"  # specimen_part
    open_ports: tuple = OPEN_ALL
    hidden: str | None = None
    mask_holes: tuple = ()  # (left, top, right, bottom) support rectangles
    shift_xy: tuple = (0, 0)
    seed: int = 0
    share_mask: bool = False


def vent_bit_points(row):
    x, y, count = VENT_STAMP_ROWS[row]
    return [(x + 12 * offset, y) for offset in range(count)]


def _encode_bits(draw, row, value):
    for index, (x, y) in enumerate(vent_bit_points(row)):
        colour = WITNESS_DARK if value & (1 << index) else WITNESS_LIGHT
        draw.rectangle((x - 5, y - 4, x + 5, y + 4), fill=colour)


def _label(draw, position, words, size=10, colour=(225, 231, 216)):
    draw.text(position, words, fill=colour, font=ImageFont.load_default(size=size))


def _vent_board(spec):
    image = Image.new("RGB", (WIDTH, HEIGHT), (20, 34, 42))
    support = Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    mask = ImageDraw.Draw(support)
    draw.rounded_rectangle((29, 29, 609, 372), radius=13, fill=(43, 65, 73),
                           outline=(131, 155, 157), width=2)
    for (x, y), colour in zip(DATUM, DATUM_COLORS, strict=True):
        draw.rectangle((x - 7, y - 7, x + 7, y + 7), fill=colour)
    _encode_bits(draw, "workpiece", 226)
    _encode_bits(draw, "shift", spec.shift)
    _encode_bits(draw, "step", spec.step)
    _label(draw, (100, 55), "WORKPIECE", 10)
    _label(draw, (265, 55), "SHIFT", 10)
    _label(draw, (422, 55), "STEP", 10)
    _label(draw, (89, 35), "HYDRAULIC LOG · V226 SHARED-YOKE VENT BENCH", 13)
    return image, support, draw, mask


def _paint_vessel(draw, spec):
    # Same registered vessel and mm convention as the ordinary teaching tank.
    draw.rounded_rectangle((91, 98, 541, 323), radius=9, fill=BLOCK_COLOUR,
                           outline=BORDER, width=5)
    draw.line((94, 318, 539, 318), fill=(143, 161, 169), width=2)
    for definition, height in zip(CELL_DEFAULTS, spec.levels, strict=True):
        left, right, top = definition["left"], definition["right"], definition["ceiling"]
        draw.rectangle((left, top, right, BASELINE), fill=DRY, outline=(151, 176, 174), width=2)
        if height:
            boundary = round(BASELINE - height / 0.5)
            draw.rectangle((left + 2, boundary, right - 2, BASELINE - 2), fill=WATER)
            draw.line((left + 4, boundary, right - 4, boundary), fill=(39, 147, 204), width=1)
        x = (left + right) // 2
        _label(draw, (x - 4, 324), definition["id"], 10)
    x0, y0, _, y1 = RULER_SPAN
    draw.line((x0, y0, x0, y1), fill=RULER_COLOR, width=2)
    for y in range(y0, y1 + 1, 13):
        draw.line((x0, y, x0 + 8, y), fill=RULER_COLOR, width=2)
    for y in (y0, y1):
        draw.rectangle((x0 - 4, y - 4, x0 + 4, y + 4), fill=RULER_COLOR)
    _label(draw, (550, 219), "65 mm", 10)


def _paint_ports(draw, mask, spec):
    # Reuse the ordinary mechanical window painting so the same ledger reads.
    class _Take:
        open_ports = spec.open_ports
        hidden = spec.hidden

    from .bench_geometry import PORT_DEFAULTS
    for definition in PORT_DEFAULTS:
        x, y = definition["x"], definition["y"]
        is_open = definition["id"] in spec.open_ports
        open_color = VENT_PORT if definition["kind"] == "vent" else WATER_PORT
        colour = open_color if is_open else CLOSED_PORT
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=BORDER)
        draw.rectangle((x - 6, y - 5, x + 6, y + 5), fill=colour)
        if spec.hidden == definition["id"]:
            draw.rectangle((x - 11, y - 10, x + 11, y + 10), fill=(120, 112, 144))
            mask.rectangle((x - 11, y - 10, x + 11, y + 10), fill=0)
    for hole in spec.mask_holes:
        mask.rectangle(tuple(hole), fill=0)


def _paint_yoke(draw, spec):
    tip_x = round(YOKE_ORIGIN_X + YOKE_PX_PER_MM * spec.yoke_x)
    # Engraved horizontal scale at original row 337, 4 cells per millimetre.
    draw.line((YOKE_ORIGIN_X, YOKE_ROW,
               YOKE_ORIGIN_X + int(YOKE_PX_PER_MM * YOKE_MAX_MM), YOKE_ROW),
              fill=(168, 190, 196), width=2)
    for mm in range(int(YOKE_MAX_MM) + 1):
        x = YOKE_ORIGIN_X + int(YOKE_PX_PER_MM * mm)
        draw.line((x, YOKE_ROW - 4, x, YOKE_ROW + 4), fill=(190, 205, 210), width=2)
    _label(draw, (283, 330), "YOKE", 9, colour=(190, 205, 210))
    _label(draw, (YOKE_ORIGIN_X - 3, YOKE_ROW + 7), "0", 9, colour=(190, 205, 210))
    _label(draw, (YOKE_ORIGIN_X + int(YOKE_PX_PER_MM * YOKE_MAX_MM) - 6, YOKE_ROW + 7),
           "12", 9, colour=(190, 205, 210))
    # Purple ruler tip: stem plus diamond centred on the reading column/row.
    draw.rectangle((tip_x - 2, YOKE_ROW - 17, tip_x + 2, YOKE_ROW + 1), fill=YOKE_COLOR)
    draw.polygon([(tip_x, YOKE_ROW - 7), (tip_x + 5, YOKE_ROW),
                  (tip_x, YOKE_ROW + 7), (tip_x - 5, YOKE_ROW)], fill=YOKE_COLOR)


def _paint_strips(draw, spec):
    states = dict(spec.strips)
    for chamber, (x, y) in STRIP_SITES.items():
        state = states.get(chamber, "dry")
        colour = STRIP_WET if state == "wet" else STRIP_DRY
        draw.rectangle((x - 10, y - 7, x + 10, y + 7), fill=BORDER)
        draw.rectangle((x - 9, y - 6, x + 9, y + 6), fill=colour)
        _label(draw, (x - 13, y + 9), f"{chamber}-STRIP", 9)


def _render(spec):
    image, support, draw, mask = _vent_board(spec)
    _paint_vessel(draw, spec)
    _paint_ports(draw, mask, spec)
    _paint_yoke(draw, spec)
    _paint_strips(draw, spec)
    dx, dy = spec.shift_xy
    transform = (1, 0, -dx, 0, 1, -dy)
    exposure = image.transform(image.size, Image.Transform.AFFINE, transform,
                               resample=Image.Resampling.BILINEAR, fillcolor=(18, 31, 40))
    transformed_mask = support.transform(support.size, Image.Transform.AFFINE, transform,
                                        resample=Image.Resampling.NEAREST, fillcolor=0)
    rng = np.random.default_rng(spec.seed)
    noise = rng.integers(-2, 3, (HEIGHT, WIDTH, 1), dtype=np.int16)
    photo = Image.fromarray(np.uint8(np.clip(np.asarray(exposure, dtype=np.int16) + noise, 0, 255)))
    return photo, transformed_mask


def _spec(group, index, *, t_s, name, base, shift, step, levels, yoke_x, strips,
          kind="stage", part="filling", seed=1000, shift_xy=None, mask_holes=(),
          share_mask=False):
    if shift_xy is None:
        rng = np.random.default_rng(seed + index * 37)
        shift_xy = (int(rng.integers(-2, 3)), int(rng.integers(-2, 3)))
    return VentSpec(group, index, float(t_s), name, base, shift, step, tuple(levels),
                    float(yoke_x), tuple(strips), kind, part, OPEN_ALL, None,
                    tuple(mask_holes), tuple(shift_xy), seed + index * 101, share_mask)


def original_specs():
    base = VENT_DATE
    names = ("V226-原单-01-t00s-x12-锁轭", "V226-原单-02-t07s-x12-换轭起点",
             "V226-原单-03-t09s-x00-锁回", "V226-原单-04-t16s-x00-末照")
    strips = (("B", "dry"), ("C", "dry"))
    return [_spec("original", i, t_s=m, name=names[i], base=base, shift=1, step=i,
                 levels=tuple(CANONICAL_LEVELS[ch][i] for ch in ("A", "B", "C")),
                 yoke_x=ORIGINAL_YOKE[i], strips=strips, seed=2260,
                 shift_xy=((-1, 1), (2, -1), (-2, -1), (1, 2))[i])
            for i, m in enumerate(MOMENTS_S)]


def wet_return_specs():
    base = VENT_DATE + timedelta(hours=3)
    names = ("V226-返件一湿B-01-t00s", "V226-返件一湿B-02-t07s-B条湿",
             "V226-返件一湿B-03-t09s", "V226-返件一湿B-04-t16s")
    strip_sets = (
        (("B", "dry"), ("C", "dry")),
        (("B", "wet"), ("C", "dry")),   # first holding-segment end: B witness wet
        (("B", "dry"), ("C", "dry")),   # second segment starts with a fresh dry strip
        (("B", "dry"), ("C", "dry")),   # second segment end stays dry
    )
    return [_spec("return-wet", i, t_s=m, name=names[i], base=base, shift=3, step=i,
                 levels=tuple(CANONICAL_LEVELS[ch][i] for ch in ("A", "B", "C")),
                 yoke_x=ORIGINAL_YOKE[i], strips=strip_sets[i], kind="return",
                 part="returned", seed=2263,
                 shift_xy=((1, -2), (-1, 2), (2, 1), (-2, 1))[i])
            for i, m in enumerate(MOMENTS_S)]


def mask_return_specs():
    base = VENT_DATE + timedelta(hours=4)
    names = ("V226-返件二遮罩C-01-t00s", "V226-返件二遮罩C-02-t07s",
             "V226-返件二遮罩C-03-t09s", "V226-返件二遮罩C-04-t16s")
    # One shared original support mask blacks the C strip site in every frame.
    hole = (STRIP_SITES["C"][0] - 2 + 0, STRIP_SITES["C"][1] - 8,
            STRIP_SITES["C"][0] + 11, STRIP_SITES["C"][1] + 8)
    return [_spec("return-mask", i, t_s=m, name=names[i], base=base, shift=4, step=i,
                 levels=tuple(CANONICAL_LEVELS[ch][i] for ch in ("A", "B", "C")),
                 yoke_x=ORIGINAL_YOKE[i], strips=(("B", "dry"), ("C", "dry")),
                 kind="return", part="returned", seed=2264, shift_xy=(1, 0),
                 mask_holes=(hole,), share_mask=True)
            for i, m in enumerate(MOMENTS_S)]


def clean_return_specs():
    base = VENT_DATE + timedelta(hours=5)
    names = ("V226-返件三甲干条-01-t00s", "V226-返件三甲干条-02-t07s",
             "V226-返件三甲干条-03-t09s", "V226-返件三甲干条-04-t16s")
    return [_spec("return-clean", i, t_s=m, name=names[i], base=base, shift=2, step=i,
                 levels=tuple(CANONICAL_LEVELS[ch][i] for ch in ("A", "B", "C")),
                 yoke_x=ORIGINAL_YOKE[i], strips=(("B", "dry"), ("C", "dry")),
                 kind="return", part="returned", seed=2265,
                 shift_xy=((-2, 0), (0, 2), (1, -1), (-1, -2))[i])
            for i, m in enumerate(MOMENTS_S)]


def _frame_for(spec, shared_mask_bytes=None):
    photo, mask = _render(spec)
    photo_bytes = png(photo)
    mask_bytes = shared_mask_bytes or png(mask)
    captured = (spec.base + timedelta(seconds=spec.t_s)).isoformat()
    fields = {
        "name": spec.name, "captured_at": captured,
        "orientation": "upright", "light_mode": "transmitted",
        "specimen_kind": spec.kind, "specimen_part": spec.part,
        "instrument": "V226 simulated shared-yoke teaching camera",
        "mm_per_pixel": 0.5,
        "notes": "Procedurally rendered V226 shared-yoke vent teaching exposure. No physical measurement.",
    }
    safe_group = spec.group.replace("-", "_")
    return from_upload(
        photo_bytes, fields, mask_bytes,
        source_name=f"v226-{safe_group}-{spec.index + 1:02d}.png",
        support_name=f"v226-{safe_group}-mask-{spec.index + 1:02d}.png"
                     if shared_mask_bytes is None else "v226-shared-c-strip-mask.png",
        synthetic=True,
    )


def vent_group_frames(group):
    specs = {
        "original": original_specs,
        "return-wet": wet_return_specs,
        "return-mask": mask_return_specs,
        "return-clean": clean_return_specs,
    }[group]()
    if group == "return-mask":
        # Render the group-fixed mask once and attach the identical original
        # mask bytes to all four field photographs.
        _, shared_mask = _render(specs[0])
        shared_mask_bytes = png(shared_mask)
        return [_frame_for(spec, shared_mask_bytes) for spec in specs]
    return [_frame_for(spec) for spec in specs]


def vent_demo_frames():
    """The seeded V226 batch: original trip + the two supplied return sets."""
    return [*vent_group_frames("original"), *vent_group_frames("return-wet"),
            *vent_group_frames("return-mask")]


# ---------------------------------------------------------------------------
# Native pixel readers
# ---------------------------------------------------------------------------

def read_vent_marks(plate):
    result = {}
    for row in VENT_STAMP_ROWS:
        bits = [colour_read(plate, xy, {"one": WITNESS_DARK, "zero": WITNESS_LIGHT},
                            tolerance=27) for xy in vent_bit_points(row)]
        value = None
        if all(bit["observed"] in ("zero", "one") for bit in bits):
            value = sum((bit["observed"] == "one") << idx for idx, bit in enumerate(bits))
        result[row] = {"value": value, "bits": bits}
    return result


def read_yoke(plate, options=None):
    options = options or {}
    row = integer(options.get("yoke_row", YOKE_ROW), "Yoke scale row", 200, 385)
    origin_x = integer(options.get("yoke_origin_x", YOKE_ORIGIN_X), "Yoke origin column", 200, 500)
    px_per_mm = value_range(options.get("yoke_px_per_mm", YOKE_PX_PER_MM),
                            "Yoke pixels per millimetre", 1, 12)
    max_mm = value_range(options.get("yoke_max_mm", YOKE_MAX_MM), "Yoke travel mm", 0, 60)
    color = tuple(options.get("yoke_color", YOKE_COLOR))
    channel_tol = value_range(options.get("yoke_color_tolerance", 34),
                             "Yoke purple channel tolerance", 4, 80)
    half = integer(options.get("yoke_band_half", YOKE_BAND_HALF), "Yoke band half height", 2, 14)
    x_lo = origin_x - 8
    x_hi = origin_x + int(round(px_per_mm * max_mm)) + 8
    ys = np.arange(row - half, row + half + 1)
    xs = np.arange(x_lo, x_hi + 1)
    xx, yy = np.meshgrid(xs, ys)
    pixels, keep, _native = plate.sample(np.stack((xx, yy), axis=-1))
    flat_rgb = pixels[keep].astype(np.int16)
    flat_bx = xx[keep]
    flat_by = yy[keep]
    if len(flat_rgb) == 0:
        return {"observed": "missing", "x_mm": None, "tip_board_x": None,
                "row": row, "origin_board_x": origin_x, "px_per_mm": px_per_mm,
                "color": list(color), "purple_samples": 0, "supported_fraction": 0.0}
    channel_hit = np.max(np.abs(flat_rgb - np.asarray(color, dtype=np.int16)), axis=1) <= channel_tol
    purple_x = flat_bx[channel_hit]
    supported_fraction = rounded(float(keep.mean()), 4)
    if len(purple_x) < 12:
        return {"observed": "missing", "x_mm": None, "tip_board_x": None,
                "row": row, "origin_board_x": origin_x, "px_per_mm": px_per_mm,
                "color": list(color), "purple_samples": int(len(purple_x)),
                "supported_fraction": supported_fraction,
                "median_rgb": [round(float(c), 1) for c in np.median(flat_rgb, axis=0)]}
    tip_x = float(np.median(purple_x))
    x_mm = (tip_x - origin_x) / px_per_mm
    rgb = np.median(flat_rgb[channel_hit], axis=0)
    observed = "engraved" if -0.6 <= x_mm <= max_mm + 0.6 else "ambiguous"
    return {"observed": observed, "x_mm": rounded(x_mm, 3) if observed == "engraved" else None,
            "x_mm_raw": rounded(x_mm, 3), "tip_board_x": rounded(tip_x, 2),
            "row": row, "origin_board_x": origin_x, "px_per_mm": px_per_mm,
            "color": list(color), "median_rgb": [round(float(c), 1) for c in rgb],
            "purple_samples": int(len(purple_x)), "supported_fraction": supported_fraction}


def read_strip(plate, chamber, options=None):
    options = options or {}
    sites = options.get("strip_sites", STRIP_SITES)
    if isinstance(sites, dict) and chamber in sites:
        xy = tuple(sites[chamber])
    else:
        xy = STRIP_SITES[chamber]
    x, y = (int(round(float(v))) for v in xy)
    tol = value_range(options.get("strip_channel_tolerance", STRIP_CHANNEL_TOL),
                      "Strip channel tolerance", 2, 60)
    radius = integer(options.get("strip_radius", 4), "Strip sample radius", 1, 12)
    offsets = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(x + offsets, y + offsets)
    pixels, keep, native = plate.sample(np.stack((xx, yy), axis=-1))
    value = {"chamber": chamber, "board_xy": [x, y],
             "native_xy": [int(v) for v in plate.native((x, y)).round()],
             "supported_samples": int(keep.sum()), "supported_fraction": rounded(float(keep.mean()), 4)}
    if keep.sum() < max(6, int(keep.size * 0.6)):
        return value | {"observed": "missing", "rgb": None, "dry_fraction": 0.0, "wet_fraction": 0.0}
    flat = pixels[keep].astype(np.int16)
    median = np.median(flat, axis=0)
    fractions = {}
    for name, colour in (("dry", STRIP_DRY), ("wet", STRIP_WET)):
        hit = np.max(np.abs(flat - np.asarray(colour, dtype=np.int16)), axis=1) <= tol
        fractions[name] = float(hit.mean())
    best = max(fractions, key=fractions.get)
    if fractions[best] >= 0.72 and fractions[best] - fractions[("wet" if best == "dry" else "dry")] >= 0.35:
        observed = best
    else:
        observed = "unknown"
    return value | {"observed": observed,
                    "rgb": [round(float(c), 1) for c in median],
                    "dry_rgb": list(STRIP_DRY), "wet_rgb": list(STRIP_WET),
                    "dry_fraction": rounded(fractions["dry"], 3),
                    "wet_fraction": rounded(fractions["wet"], 3),
                    "channel_tolerance": tol}


# ---------------------------------------------------------------------------
# Observation assembly and timeline engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Observation:
    index: int
    frame: object
    plate: Plate
    layout: Layout
    t_s: float
    captured_at: str
    name: str
    digest: str
    marks: dict
    snapshot: dict
    yoke: dict
    strips: dict

    @property
    def step(self):
        return self.marks["step"]["value"]

    @property
    def workpiece(self):
        return self.marks["workpiece"]["value"]

    @property
    def shift(self):
        return self.marks["shift"]["value"]

    def level(self, chamber):
        for row in self.snapshot["levels"]:
            if row["id"] == chamber:
                return row
        return None

    def window_state(self, port_id):
        for row in self.snapshot["openings"]:
            if row["id"] == port_id:
                return row["state"]
        return "missing"


def observe_frames(frames, options):
    layout = Layout.read(options)
    given_times = options.get("times_s")
    times = None
    if given_times is not None:
        times = [float(v) for v in sequence(given_times, "Relative trigger times", len(frames), len(frames))]
    base_instant = None
    observations = []
    for index, frame in enumerate(frames):
        capture = options
        plate = Plate.read(frame, capture)
        snapshot = ordinary_snapshot(plate, layout, capture)
        marks = read_vent_marks(plate)
        yoke = read_yoke(plate, capture)
        strips = {ch: read_strip(plate, ch, capture) for ch in ("B", "C")}
        if times is not None:
            t_s = times[index]
            captured_at = frame.metadata.captured_at
        else:
            stamp = instant(frame.metadata.captured_at)
            if base_instant is None:
                base_instant = stamp
            t_s = (stamp - base_instant).total_seconds()
            captured_at = frame.metadata.captured_at
        observations.append(Observation(
            index, frame, plate, layout, rounded(t_s, 6), captured_at,
            frame.metadata.name, frame.metadata.original_sha256, marks, snapshot, yoke, strips))
    observations.sort(key=lambda o: (o.t_s, o.step if o.step is not None else 999))
    # Re-base relative time on the earliest sorted trigger so a selection
    # whose first item is not the t=0 photo still reports 0 at the start.
    if observations:
        origin = observations[0].t_s
        for obs in observations:
            object.__setattr__(obs, "t_s", rounded(obs.t_s - origin, 6))
    return layout, observations


def merge_intervals(intervals):
    cleaned = sorted((float(a), float(b)) for a, b in intervals if b - a > 1e-9)
    merged = []
    for a, b in cleaned:
        if not merged or a > merged[-1][1] + 1e-9:
            merged.append([a, b])
        elif b > merged[-1][1]:
            merged[-1][1] = b
    return [(round(a, 4), round(b, 4)) for a, b in merged]


def interval_seconds(intervals):
    return round(sum(b - a for a, b in intervals), 3)


def complement(intervals, lo, hi):
    pieces = []
    cursor = lo
    for a, b in merge_intervals(intervals):
        if a > cursor + 1e-9:
            pieces.append((cursor, min(a, hi)))
        cursor = max(cursor, b)
        if cursor >= hi:
            break
    if cursor < hi - 1e-9:
        pieces.append((cursor, hi))
    return merge_intervals(pieces)


def level_function(observations, chamber):
    points = [(o.t_s, o.level(chamber)["level_mm"]) for o in observations
              if o.level(chamber) is not None and o.level(chamber)["level_mm"] is not None]
    points.sort()

    def value(t):
        if not points:
            return None
        if t <= points[0][0]:
            return points[0][1]
        if t >= points[-1][0]:
            return points[-1][1]
        for i in range(len(points) - 1):
            t0, v0 = points[i]
            t1, v1 = points[i + 1]
            if t0 <= t <= t1:
                if abs(t1 - t0) < 1e-12:
                    return v0
                return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
        return points[-1][1]

    return value, points


def strict_below_intervals(level_points, chamber, throat, a, b):
    """Times in [a,b] where the piecewise-linear read level is strictly < throat."""
    points = level_points
    intervals = []
    crossings = []
    for i in range(len(points) - 1):
        t0, v0 = points[i]
        t1, v1 = points[i + 1]
        lo, hi = max(a, t0), min(b, t1)
        if hi <= lo + 1e-12:
            continue
        v_lo = v0 + (v1 - v0) * (lo - t0) / (t1 - t0) if t1 > t0 else v0
        v_hi = v0 + (v1 - v0) * (hi - t0) / (t1 - t0) if t1 > t0 else v1
        if v_lo < throat and v_hi < throat:
            intervals.append((lo, hi))
        elif v_lo < throat <= v_hi:
            cross = t0 + (throat - v0) * (t1 - t0) / (v1 - v0) if v1 != v0 else hi
            if lo < cross - 1e-9:
                intervals.append((lo, min(cross, hi)))
            crossings.append(round(cross, 4))
        elif v_lo >= throat and v_hi < throat:
            cross = t0 + (throat - v0) * (t1 - t0) / (v1 - v0) if v1 != v0 else lo
            if cross < hi - 1e-9:
                intervals.append((max(cross, lo), hi))
            crossings.append(round(cross, 4))
    # Constant endpoint segments before/after the point range are not expected
    # because segment bounds always coincide with observed trigger times.
    return merge_intervals(intervals), sorted(set(crossings))


def infer_schedule(observations, options):
    x_tol = value_range(options.get("yoke_tolerance_mm", 0.75), "Yoke same-lock tolerance mm", 0.05, 5)
    change_seconds = value_range(options.get("change_seconds", CHANGE_SECONDS),
                                 "Yoke change duration seconds", 0.5, 10)
    time_tol = value_range(options.get("change_time_tolerance_s", 0.05),
                           "Change bracket time tolerance seconds", 0.0, 2)
    faults = []
    missing_yoke = [o.name for o in observations if o.yoke.get("observed") != "engraved"
                    or o.yoke.get("x_mm") is None]
    if missing_yoke:
        faults.append("以下原照未能在标定板原行 337 读到紫色轭尺尖实刻，轭位缺证，不能先签："
                      + "；".join(missing_yoke))
        return {"shape": "unread", "segments": [], "change": None, "faults": faults}
    xs = [o.yoke["x_mm"] for o in observations]
    ts = [o.t_s for o in observations]
    transitions = [i for i in range(len(xs) - 1) if abs(xs[i + 1] - xs[i]) > x_tol]
    if len(transitions) > 1:
        faults.append("同一趟原照中出现超过一次轭位变化；本交接只允许开工锁定后至多一次实际换位。")
        return {"shape": "multiple", "segments": [], "change": None, "faults": faults}
    if transitions:
        i = transitions[0]
        gap = round(ts[i + 1] - ts[i], 4)
        if abs(gap - change_seconds) > time_tol:
            faults.append(
                f"轭刻在触发时刻 {ts[i]:g}s 与 {ts[i+1]:g}s 两张原照之间变化（间隔 {gap:g}s），"
                f"但唯一一次换位按规则必须正好 {change_seconds:g}s，且起止就是这两张同次原照的触发时刻。")
            return {"shape": "bad-bracket", "segments": [], "change": None, "faults": faults}
        # All photos before/at the left bracket must show the old lock; all
        # from the right bracket on must show the new lock.
        old_x = xs[i]
        new_x = xs[i + 1]
        if any(abs(x - old_x) > x_tol for x in xs[:i + 1]):
            faults.append("第一稳定持轭段内的原照轭刻不一致，不能视为同一根轭原位保持。")
        if any(abs(x - new_x) > x_tol for x in xs[i + 1:]):
            faults.append("第二稳定持轭段内的原照轭刻不一致，不能视为同一根轭原位保持。")
        change = {"t_start": ts[i], "t_end": ts[i + 1], "seconds": gap,
                  "x_from": old_x, "x_to": new_x,
                  "start_step": observations[i].step, "end_step": observations[i + 1].step,
                  "start_sha256": observations[i].digest, "end_sha256": observations[i + 1].digest,
                  "start_name": observations[i].name, "end_name": observations[i + 1].name}
        segments = [
            {"id": "S1", "t_start": ts[0], "t_end": ts[i], "x_mm": old_x,
             "start_index": 0, "end_index": i,
             "change_side": "before-change"},
            {"id": "S2", "t_start": ts[i + 1], "t_end": ts[-1], "x_mm": new_x,
             "start_index": i + 1, "end_index": len(observations) - 1,
             "change_side": "after-change"},
        ]
        shape = "one-change"
    else:
        x_star = round(float(np.median(xs)), 3)
        if any(abs(x - x_star) > x_tol for x in xs):
            faults.append("固定轭各原照实刻读数超出同锁容差，不能认定整趟同一根轭。")
        segments = [
            {"id": "S1", "t_start": ts[0], "t_end": ts[-1], "x_mm": x_star,
             "start_index": 0, "end_index": len(observations) - 1,
             "change_side": "fixed"},
        ]
        change = None
        shape = "fixed"
    for segment in segments:
        segment["throat_B_mm"] = rounded(39.0 + segment["x_mm"], 3)
        segment["throat_C_mm"] = rounded(51.0 - segment["x_mm"], 3)
    return {"shape": shape, "segments": segments, "change": change, "faults": faults,
            "change_seconds": change_seconds}


def _interval_text(intervals):
    return " ∪ ".join(f"[{a:g},{b:g}]" for a, b in intervals) or "none"


VERDICT_CN = {
    "certified-dry": "干色且把手开·可签",
    "strip-wet-withheld": "试条显湿·整段暂扣",
    "strip-pending": "原读缺失/颜色含混·待补",
    "evidence-pending": "证据不足·待补",
    "handle-not-open": "通风把手未证开·待核",
}
STATE_CN = {"matches": "核对一致", "different": "存在不符", "pending": "待补证据"}


def _rgb_text(rgb):
    if not rgb:
        return "无原读"
    return "(" + ",".join(str(int(round(float(v)))) for v in rgb) + ")"


def _yesno(value):
    return "是" if value else "否"


def analyze_timeline(observations, options):
    schedule = infer_schedule(observations, options)
    level_points = {ch: [(o.t_s, o.level(ch)["level_mm"]) for o in observations
                          if o.level(ch) is not None and o.level(ch)["level_mm"] is not None]
                     for ch in ("A", "B", "C")}
    pending = []
    segment_rows = []
    circuit = {ch: {"computed": [], "certifiable": [], "withheld": [], "pending": []}
               for ch in ("B", "C")}
    if schedule["shape"] in ("one-change", "fixed"):
        for segment in schedule["segments"]:
            end_obs = observations[segment["end_index"]]
            start_obs = observations[segment["start_index"]]
            for chamber in ("B", "C"):
                throat = segment[f"throat_{chamber}_mm"]
                points = level_points[chamber]
                hyd, crossings = strict_below_intervals(points, chamber, throat,
                                                         segment["t_start"], segment["t_end"])
                levels_here = [v for t, v in points
                               if segment["t_start"] - 1e-9 <= t <= segment["t_end"] + 1e-9]
                min_margin = rounded(min((throat - v for v in levels_here), default=None), 3)
                strip = end_obs.strips[chamber]
                strip_state = strip.get("observed")
                handle_state = end_obs.window_state(f"{chamber}-vent")
                handle_ok = handle_state == "vent_open" and start_obs.window_state(f"{chamber}-vent") == "vent_open"
                if strip_state == "dry" and handle_ok:
                    verdict = "certified-dry"
                    cert = hyd
                    reason = f"段末 {chamber} 试条读为干色且两端 {chamber}-vent 把手均指示开，该段可签一直干通。"
                elif strip_state == "wet":
                    verdict = "strip-wet-withheld"
                    cert = []
                    reason = (f"第 {segment['id']} 段末照中 {chamber} 显色条已显湿 "
                              f"RGB {_rgb_text(strip.get('rgb'))}（湿色 {_rgb_text(list(STRIP_WET))} 附近）；"
                              "按规则整段不能签成一直干通，该段可签证时段暂扣。")
                    circuit[chamber]["withheld"].append(
                        {"segment": segment["id"], "intervals": hyd, "seconds": interval_seconds(hyd),
                         "reason": reason, "end_sha256": end_obs.digest})
                elif strip_state in ("missing", "unknown"):
                    verdict = "strip-pending"
                    cert = []
                    state_cn = "原遮罩下无有效原读" if strip_state == "missing" else "颜色含混"
                    reason = (f"第 {segment['id']} 段末照 {chamber} 显色条{state_cn}（观测 {strip_state}，"
                              f"有效样本占比 {strip.get('supported_fraction')}）；该段待补原读或清晰复照后再签。")
                    pending.append({"segment": segment["id"], "chamber": chamber, "t_s": end_obs.t_s,
                                    "step": end_obs.step, "site": STRIP_SITES[chamber],
                                    "reason": reason, "photo": end_obs.name,
                                    "sha256": end_obs.digest})
                    circuit[chamber]["pending"].append(
                        {"segment": segment["id"], "intervals": hyd, "seconds": interval_seconds(hyd),
                         "reason": reason})
                else:
                    verdict = "evidence-pending"
                    cert = []
                    reason = f"第 {segment['id']} 段末 {chamber} 试条状态 {strip_state} 不是可支持的干/湿读数，该段待补。"
                    pending.append({"segment": segment["id"], "chamber": chamber, "t_s": end_obs.t_s,
                                    "step": end_obs.step, "reason": reason, "photo": end_obs.name})
                if not handle_ok and verdict == "certified-dry":
                    verdict = "handle-not-open"
                    cert = []
                    reason = (f"第 {segment['id']} 段边界 {chamber}-vent 机械窗指示为 {handle_state}"
                              f"（段首为 {start_obs.window_state(f'{chamber}-vent')}），闸位未证为开，该段暂不签。")
                    pending.append({"segment": segment["id"], "chamber": chamber, "t_s": end_obs.t_s,
                                    "step": end_obs.step, "reason": reason, "photo": end_obs.name})
                circuit[chamber]["computed"].extend(hyd)
                circuit[chamber]["certifiable"].extend(cert)
                segment_rows.append({
                    "segment": segment["id"], "shape": schedule["shape"],
                    "t_start_s": segment["t_start"], "t_end_s": segment["t_end"],
                    "start_step": start_obs.step, "end_step": end_obs.step,
                    "x_mm": segment["x_mm"], "chamber": chamber,
                    "throat_mm": throat,
                    "level_start_mm": level_function(observations, chamber)[0](segment["t_start"]),
                    "level_end_mm": level_function(observations, chamber)[0](segment["t_end"]),
                    "min_level_minus_throat_margin_mm": min_margin,
                    "crossing_times_s": crossings,
                    "hydraulic_intervals": hyd, "hydraulic_seconds": interval_seconds(hyd),
                    "vent_handle_end_state": handle_state,
                    "strip_board_xy": STRIP_SITES[chamber],
                    "strip_observed": strip_state, "strip_rgb": strip.get("rgb"),
                    "strip_dry_fraction": strip.get("dry_fraction"),
                    "strip_wet_fraction": strip.get("wet_fraction"),
                    "strip_verdict": verdict,
                    "certifiable_intervals": cert, "certifiable_seconds": interval_seconds(cert),
                    "end_photo": end_obs.name, "end_sha256": end_obs.digest,
                    "verdict_reason": reason if verdict != "certified-dry" else "",
                })
    circuits = {}
    for chamber in ("B", "C"):
        computed = merge_intervals(circuit[chamber]["computed"])
        cert = merge_intervals(circuit[chamber]["certifiable"])
        circuits[chamber] = {
            "computed_intervals": computed, "computed_seconds": interval_seconds(computed),
            "certifiable_intervals": cert, "certifiable_seconds": interval_seconds(cert),
            "withheld_segments": circuit[chamber]["withheld"],
            "pending_segments": circuit[chamber]["pending"],
        }
    adoption = evaluate_adoption(observations, schedule, circuits, options)
    return {"schedule": schedule, "segments": segment_rows, "circuits": circuits,
            "pending": pending, "adoption": adoption}


def _fixed_schedule_seconds(points, x):
    """Hydraulic seconds for a hypothetical fixed yoke x over [0,16]."""
    out = {}
    for chamber, throat in (("B", 39.0 + x), ("C", 51.0 - x)):
        intervals, _ = strict_below_intervals(points[chamber], chamber, throat,
                                               MOMENTS_S[0], MOMENTS_S[-1])
        out[chamber] = interval_seconds(intervals)
    return out


def evaluate_adoption(observations, schedule, circuits, options):
    target = value_range(options.get("dual_target_seconds", DUAL_TARGET_S),
                         "Dual chamber target seconds", 1, 30)
    full = value_range(options.get("full_run_seconds", FULL_RUN_S), "Full run seconds", 1, 60)
    points = {ch: [(o.t_s, o.level(ch)["level_mm"]) for o in observations
                   if o.level(ch) is not None and o.level(ch)["level_mm"] is not None]
              for ch in ("B", "C")}
    t0, t1 = observations[0].t_s, observations[-1].t_s
    b_cert = circuits["B"]["certifiable_seconds"]
    c_cert = circuits["C"]["certifiable_seconds"]
    b_comp = circuits["B"]["computed_seconds"]
    c_comp = circuits["C"]["computed_seconds"]
    dual_actual = {"threshold_s": target,
                   "B_certifiable_s": b_cert, "C_certifiable_s": c_cert,
                   "B_computed_s": b_comp, "C_computed_s": c_comp,
                   "feasible": b_cert + 1e-9 >= target and c_cert + 1e-9 >= target,
                   "B_intervals": circuits["B"]["certifiable_intervals"],
                   "C_intervals": circuits["C"]["certifiable_intervals"]}
    b_cover = merge_intervals(circuits["B"]["certifiable_intervals"])
    b_gaps = complement(b_cover, t0, t1)
    b_continuous = {"required_span_s": round(t1 - t0, 3),
                    "B_certifiable_s": b_cert, "B_computed_s": b_comp,
                    "continuous_full_run": not b_gaps,
                    "gap_intervals": b_gaps,
                    "missing_seconds": interval_seconds(b_gaps),
                    "note": "只有当一条可签证区间覆盖整个触发跨度 [t0,t1] 时，B 才算全程连续。"}
    # Counterfactual single real arrangements, computed from the SAME read
    # level trajectories (no separate per-circuit best-case addition).
    alternatives = []
    for x in (0.0, 6.0, 12.0):
        secs = _fixed_schedule_seconds(points, x)
        alternatives.append({"arrangement": f"fixed-yoke x={x:g} mm (no change)",
                             "shape": "fixed", "x_mm": x,
                             "B_hydraulic_s": secs["B"], "C_hydraulic_s": secs["C"],
                             "dual_ge_13": secs["B"] >= target and secs["C"] >= target,
                             "B_full_16": secs["B"] >= full - 1e-9})
    best_fixed = None
    for k in range(0, 241):
        x = round(k * 0.05, 2)
        secs = _fixed_schedule_seconds(points, x)
        score = min(secs["B"], secs["C"])
        if best_fixed is None or score > best_fixed["min_s"]:
            best_fixed = {"x_mm": x, "B_s": secs["B"], "C_s": secs["C"], "min_s": round(score, 3)}
    alternatives.append({"arrangement": f"fixed-yoke best balanced x={best_fixed['x_mm']:g} mm",
                         "shape": "fixed-scan", "x_mm": best_fixed["x_mm"],
                         "B_hydraulic_s": best_fixed["B_s"], "C_hydraulic_s": best_fixed["C_s"],
                         "dual_ge_13": best_fixed["min_s"] >= target,
                         "B_full_16": best_fixed["B_s"] >= full - 1e-9})
    # One-change arrangement anchored at the observed bracket [7,9]; scan the
    # two lock positions jointly (the shared timeline rule).
    if len(observations) >= 4 and schedule["change"] is None:
        bracket = (MOMENTS_S[1], MOMENTS_S[2])
    elif schedule["change"]:
        bracket = (schedule["change"]["t_start"], schedule["change"]["t_end"])
    else:
        bracket = None
    best_change = None
    if bracket:
        cs, ce = bracket
        seg1 = (t0, cs)
        seg2 = (ce, t1)
        for ka in range(0, 49):
            xa = round(ka * 0.25, 2)
            for kb in range(0, 49):
                xb = round(kb * 0.25, 2)
                b1, _ = strict_below_intervals(points["B"], "B", 39 + xa, *seg1)
                c1, _ = strict_below_intervals(points["C"], "C", 51 - xa, *seg1)
                b2, _ = strict_below_intervals(points["B"], "B", 39 + xb, *seg2)
                c2, _ = strict_below_intervals(points["C"], "C", 51 - xb, *seg2)
                b_tot = interval_seconds(merge_intervals(b1 + b2))
                c_tot = interval_seconds(merge_intervals(c1 + c2))
                score = min(b_tot, c_tot)
                if best_change is None or score > best_change["min_s"] + 1e-9:
                    best_change = {"xa_mm": xa, "xb_mm": xb, "B_s": b_tot, "C_s": c_tot,
                                   "min_s": round(score, 3), "bracket_s": [cs, ce]}
        alternatives.append({"arrangement": "one-change at the observed trigger bracket, joint x1/x2 scan",
                             "shape": "one-change-scan",
                             "x1_mm": best_change["xa_mm"], "x2_mm": best_change["xb_mm"],
                             "B_hydraulic_s": best_change["B_s"], "C_hydraulic_s": best_change["C_s"],
                             "dual_ge_13": best_change["min_s"] >= target,
                             "B_full_16": False,
                             "note": "换位的两秒内两路都中断，因此该安排下 B 不可能覆盖完整 16 s。"})
    joint = (dual_actual["feasible"] and b_continuous["continuous_full_run"])
    if dual_actual["feasible"]:
        chosen = "dual-chamber-ge-13"
        chosen_reason = (
            f"同一次实拍安排（原单四个触发时刻 {', '.join(f'{o.t_s:g}' for o in observations)} s、"
            f"同一根轭 {schedule_summary(schedule)}）下，B 可签证 {b_cert:g}s、C 可签证 {c_cert:g}s，"
            f"两路各自累计均≥{target:g}s，满足双腔排气演示；该安排就是已拍到的真实执行，"
            "不把两路各自的最优时段相加。")
        sacrificed = {
            "use": "B-continuous-16",
            "title": "B 路整个 16 秒不停的连续校对",
            "achieved_on_this_arrangement": b_continuous["continuous_full_run"],
            "missing_intervals": [{"circuit": "B", "interval": [a, b],
                                   "seconds": round(b - a, 3), "reason":
                                   "唯一一次换轭从 t=7s 触发开换到 t=9s 锁回 x=0，正好两秒，期间两路都中断"}
                                  for a, b in b_gaps],
            "missing_seconds": b_continuous["missing_seconds"],
            "counterfactual": "若改做 B 全程连续，必须固定轭 x∈(11,12]（如 x=12，B 喉 51mm 压住 B 最高 50mm），"
                              f"那是另一次不换位的真实执行；同安排下 C 喉仅 39mm，C 只能保证约 "
                              f"{_fixed_schedule_seconds(points, 12.0)['C']:g}s（t≈7.78s 越过喉高），"
                              "凑不齐 C≥13s 的双腔承诺。",
        }
    elif b_continuous["continuous_full_run"]:
        chosen = "B-continuous-16"
        chosen_reason = "Only the B continuous 16 s use is certifiable on this arrangement."
        sacrificed = {"use": "dual-chamber-ge-13", "missing_intervals": [], "missing_seconds": None}
    else:
        chosen = None
        chosen_reason = ("Neither requested use is fully certifiable from the current evidence; "
                         "resolve the pending segments or re-run under a promise-fulfilling yoke setting.")
        sacrificed = None
    return {"requested_uses": ["dual-chamber-each-ge-13", "B-continuous-full-16"],
            "dual": dual_actual, "B_continuous": b_continuous,
            "alternative_arrangements": alternatives,
            "jointly_achievable_in_one_arrangement": bool(joint),
            "conflict_explained": (
                "B 全程 16s 连续要求全程不换轭且固定 x>11；此时 C 喉=51-x<40，C 在水位升到喉高后即失效，"
                "最多约 7.9s；而双腔各≥13s 只能靠 [7,9] 两秒换轭把 x 从 12 换到 0，"
                "让 B 在高水位段用高喉、C 在高水位段用高喉。两个用途不可能由同一次真实安排同时交付。"),
            "chosen_use": chosen, "chosen_reason": chosen_reason, "sacrificed_use": sacrificed}


def schedule_summary(schedule):
    if schedule["shape"] == "one-change":
        ch = schedule["change"]
        return (f"第一段 x={schedule['segments'][0]['x_mm']:g}mm 保持到 {ch['t_start']:g}s，"
                f"[{ch['t_start']:g},{ch['t_end']:g}]s 换轭 {ch['x_from']:g}→{ch['x_to']:g}mm（{ch['seconds']:g}s），"
                f"第二段 x={schedule['segments'][1]['x_mm']:g}mm 到 {schedule['segments'][-1]['t_end']:g}s")
    if schedule["shape"] == "fixed":
        return f"固定 x={schedule['segments'][0]['x_mm']:g}mm 全程"
    return "schedule unreadable"


# ---------------------------------------------------------------------------
# Operation handlers
# ---------------------------------------------------------------------------

def _evidence_region(observations, layout):
    coords = [*DATUM, *[xy for row in VENT_STAMP_ROWS for xy in vent_bit_points(row)],
              *[port.xy for port in layout.ports],
              *[(x, y) for cell in layout.cells for x in cell.stations
                for y in range(cell.ceiling + 5, cell.baseline - 5 + 1, 4)],
              *[(x, YOKE_ROW) for x in range(YOKE_ORIGIN_X - 6, YOKE_ORIGIN_X + 12 * int(YOKE_MAX_MM) + 7, 2)],
              *[site for site in STRIP_SITES.values()]]
    return observations[0].plate.selection(coords, radius=2)


def _timeline_rows(observations):
    rows = []
    for o in observations:
        rows.append({
            "step": o.step, "t_s": o.t_s, "captured_at": o.captured_at, "name": o.name,
            "original_sha256": o.digest, "workpiece": o.workpiece, "shift": o.shift,
            "levels_mm": {row["id"]: row["level_mm"] for row in o.snapshot["levels"]},
            "level_states": {row["id"]: row["state"] for row in o.snapshot["levels"]},
            "total_ml": o.snapshot["total_observed_ml"],
            "opening_states": {row["id"]: row["state"] for row in o.snapshot["openings"]},
            "yoke": {k: o.yoke.get(k) for k in ("observed", "x_mm", "x_mm_raw", "tip_board_x",
                                                 "median_rgb", "purple_samples", "supported_fraction")},
            "strips": {ch: {k: o.strips[ch].get(k) for k in
                            ("observed", "rgb", "dry_fraction", "wet_fraction", "supported_fraction")}
                       for ch in ("B", "C")},
        })
    return rows


def _structural_faults(observations, options):
    faults = []
    if len({o.digest for o in observations}) != len(observations):
        faults.append("有原照被重复用于多个触发时刻。")
    workpieces = {o.workpiece for o in observations if o.workpiece is not None}
    if len(workpieces) > 1:
        faults.append("各原照刻读的工件码不一致，不属于同一台示教台。")
    if any(o.workpiece is None for o in observations):
        faults.append("一张或多张原照缺少扩展工件码刻读。")
    times = [o.t_s for o in observations]
    if any(times[i + 1] <= times[i] for i in range(len(times) - 1)):
        faults.append("各触发时刻必须严格递增。")
    for o in observations:
        for chamber in ("B", "C"):
            row = o.level(chamber)
            if row is None or row["level_mm"] is None or row["state"] != "observed":
                faults.append(f"{o.name}：{chamber} 水位缺少受支持的实测边界，必要水位缺证，不先签。")
        for port in o.snapshot["openings"]:
            if port["state"] in ("missing", "unknown", "wrong-kind"):
                faults.append(f"{o.name}：机械窗 {port['id']} 指示读为 {port['state']}，无法确认闸位。")
    return faults


def build_card(frames, options):
    options = dict(options)
    layout, observations = observe_frames(frames, options)
    faults = _structural_faults(observations, options)
    analysis = analyze_timeline(observations, options)
    faults.extend(analysis["schedule"]["faults"])
    rows = _timeline_rows(observations)
    adoption = analysis["adoption"]
    approved = not faults
    card = None
    card_proof = None
    if approved:
        card = {
            "schema": "hydraulicog-vent-handover-card-v1",
            "title": text_value(options.get("card_title", "V226 共用轭双腔排气交接卡"),
                               "Vent card title", 100),
            "source": VENT_SOURCE,
            "workpiece": observations[0].workpiece,
            "shift": observations[0].shift,
            "moments_s": [o.t_s for o in observations],
            "change_seconds": analysis["schedule"].get("change_seconds", CHANGE_SECONDS),
            "geometry": {
                "layout": layout.report(),
                "ref_span_mm": rounded(observations[0].plate.mm * 540, 3),
                "yoke": {"row": YOKE_ROW, "origin_x": YOKE_ORIGIN_X,
                         "px_per_mm": YOKE_PX_PER_MM, "max_mm": YOKE_MAX_MM, "color": list(YOKE_COLOR),
                         "throat_B_formula": "39+x", "throat_C_formula": "51-x"},
                "strip_sites": {ch: list(xy) for ch, xy in STRIP_SITES.items()},
                "strip_palette": {"dry": list(STRIP_DRY), "wet": list(STRIP_WET),
                                  "channel_tolerance": STRIP_CHANNEL_TOL},
            },
            "level_tolerance_mm": value_range(options.get("level_tolerance_mm", 1),
                                               "Allowed level difference mm", 0.25, 6),
            "yoke_tolerance_mm": value_range(options.get("yoke_tolerance_mm", 0.75),
                                             "Yoke tolerance mm", 0.05, 5),
            "steps": rows,
            "schedule": analysis["schedule"],
            "segments": analysis["segments"],
            "circuits": analysis["circuits"],
            "pending": analysis["pending"],
            "adoption": adoption,
        }
        card_proof = hash_data(json_text(card).encode())
    chosen = adoption["chosen_use"] if approved else None
    if approved and chosen == "dual-chamber-ge-13":
        reason = adoption["chosen_reason"]
        usable = True
    elif approved and chosen == "B-continuous-16":
        reason = adoption["chosen_reason"]
        usable = True
    elif faults:
        reason = "; ".join(faults)
        usable = False
    else:
        reason = adoption["chosen_reason"]
        usable = False
    report = {
        "title": "V226 共用轭排气交接卡 · Build a shared-yoke exhaust handover card",
        "card_language": "zh-CN",
        "layout": layout.report(),
        "calibration": observations[0].plate.report(),
        "native_snapshot_evidence": [o.snapshot for o in observations],
        "timeline": rows,
        "yoke_schedule": analysis["schedule"],
        "segments": analysis["segments"],
        "circuit_periods": [{"circuit": ch, **analysis["circuits"][ch]} for ch in ("B", "C")],
        "pending_items": analysis["pending"],
        "adoption": adoption,
        "conflicts": faults,
        "vent_card": card,
        "card_proof": card_proof,
        "statistics": {
            "photographed_triggers": len(observations),
            "yoke_changes": 1 if analysis["schedule"]["shape"] == "one-change" else 0,
            "B_certifiable_seconds": analysis["circuits"]["B"]["certifiable_seconds"],
            "C_certifiable_seconds": analysis["circuits"]["C"]["certifiable_seconds"],
            "B_computed_seconds": analysis["circuits"]["B"]["computed_seconds"],
            "C_computed_seconds": analysis["circuits"]["C"]["computed_seconds"],
            "dual_each_at_least_13": bool(adoption["dual"]["feasible"]),
            "B_continuous_full_16": bool(adoption["B_continuous"]["continuous_full_run"]),
            "joint_achievable": bool(adoption["jointly_achievable_in_one_arrangement"]),
            "chosen_adoption": chosen,
            "pending_segments": len(analysis["pending"]),
            "conflicts": len(faults),
            "card_signed": approved,
        },
        "decision": {"usable": usable, "reason": reason},
    }
    region = _evidence_region(observations, layout)
    arrays = native_layers(frames[0], region)
    return report, arrays


def get_vent_card(store, workspace_id, options):
    result_id = options.pop("card_id", None)
    card_proof = options.get("card_proof")
    if result_id:
        chosen = store.find_result(result_id)
    else:
        if not isinstance(card_proof, str) or len(card_proof) != 64:
            raise InputError("Choose a saved V226 vent handover card from this tank study.")
        chosen = next((store.find_result(item["id"]) for item in store.list_results(workspace_id)
                       if item["operation"] == "vent-handover"
                       and item["report"].get("card_proof") == card_proof), None)
    if not chosen or chosen.workspace_id != workspace_id or chosen.operation != "vent-handover" \
            or not chosen.report.get("vent_card"):
        raise InputError("Use a complete saved vent handover card from this same tank study.")
    store.verify_result_sources(chosen)
    options["card_proof"] = chosen.report["card_proof"]
    data = chosen.report["vent_card"]
    geometry = data["geometry"]
    layout = geometry["layout"]
    options.update({
        "floor_y": layout["floor_y"],
        "cells": layout["cells"],
        "ports": [{**row, "x": row["board_xy"][0], "y": row["board_xy"][1]} for row in layout["ports"]],
        # The card recorded plate.mm*540 as the physical span of the 540-unit
        # fiducial span; restoring it keeps the receipt on the same scale.
        "datum_span_mm": geometry["ref_span_mm"],
        "yoke_row": geometry["yoke"]["row"],
        "yoke_origin_x": geometry["yoke"]["origin_x"],
        "yoke_px_per_mm": geometry["yoke"]["px_per_mm"],
        "yoke_max_mm": geometry["yoke"]["max_mm"],
        "yoke_color": geometry["yoke"]["color"],
        "strip_sites": {ch: tuple(xy) for ch, xy in geometry["strip_sites"].items()},
        "strip_channel_tolerance": geometry["strip_palette"]["channel_tolerance"],
        "level_tolerance_mm": data.get("level_tolerance_mm", 1),
        "yoke_tolerance_mm": data.get("yoke_tolerance_mm", 0.75),
        "change_seconds": data.get("change_seconds", CHANGE_SECONDS),
    })
    return data


# ---------------------------------------------------------------------------
# Independent return receipt
# ---------------------------------------------------------------------------

def _compare_step(card_step, obs, options):
    level_tol = value_range(options.get("level_tolerance_mm", 1), "Allowed level difference mm", .25, 6)
    yoke_tol = value_range(options.get("yoke_tolerance_mm", 0.75), "Yoke tolerance mm", .05, 5)
    time_tol = value_range(options.get("time_tolerance_s", 0.1), "Trigger time tolerance s", 0, 2)
    evidence = []
    missing = []
    inconsistent = []
    for chamber in ("A", "B", "C"):
        wanted = card_step["levels_mm"].get(chamber)
        seen_row = obs.level(chamber)
        seen = seen_row["level_mm"] if seen_row else None
        if seen is None:
            missing.append(f"步骤 {card_step['step']}（t={card_step['t_s']:g}s）{chamber} 水位原读缺失")
            evidence.append({"chamber": chamber, "recorded_mm": wanted, "return_mm": None,
                             "difference_mm": None, "same": None})
            continue
        delta = rounded(seen - wanted, 3) if wanted is not None else None
        same = abs(delta) <= level_tol if delta is not None else False
        evidence.append({"chamber": chamber, "recorded_mm": wanted, "return_mm": seen,
                         "difference_mm": delta, "same": same})
        if not same:
            inconsistent.append(
                f"步骤 {card_step['step']} {chamber} 水位返件 {seen:g}mm 与原卡 {wanted:g}mm 不符")
    for port, wanted_state in card_step["opening_states"].items():
        seen_state = obs.window_state(port)
        if seen_state in ("missing", "unknown", "wrong-kind", None):
            missing.append(f"步骤 {card_step['step']} 机械窗 {port} 指示原读为 {seen_state}")
        elif seen_state != wanted_state:
            inconsistent.append(
                f"步骤 {card_step['step']} 机械窗 {port} 指示返件 {seen_state} 与原卡 {wanted_state} 不符")
    yoke_check = {"card_x_mm": card_step["yoke"].get("x_mm"),
                  "return_x_mm": obs.yoke.get("x_mm"),
                  "card_observed": card_step["yoke"].get("observed"),
                  "return_observed": obs.yoke.get("observed"),
                  "same": None}
    if obs.yoke.get("observed") != "engraved" or obs.yoke.get("x_mm") is None:
        missing.append(f"步骤 {card_step['step']} 轭尺实刻原读缺失")
    elif card_step["yoke"].get("x_mm") is None:
        missing.append(f"步骤 {card_step['step']} 原卡轭刻缺失")
    else:
        delta = rounded(obs.yoke["x_mm"] - card_step["yoke"]["x_mm"], 3)
        yoke_check["difference_mm"] = delta
        yoke_check["same"] = abs(delta) <= yoke_tol
        if not yoke_check["same"]:
            inconsistent.append(
                f"步骤 {card_step['step']} 实轭 x 返件 {obs.yoke['x_mm']:g}mm 与原卡 "
                f"{card_step['yoke']['x_mm']:g}mm 不符")
    if abs(obs.t_s - card_step["t_s"]) > time_tol:
        inconsistent.append(
            f"步骤 {card_step['step']} 触发时刻返件 {obs.t_s:g}s 与原卡 {card_step['t_s']:g}s 不符")
    strip_checks = []
    for chamber in ("B", "C"):
        wanted = card_step["strips"].get(chamber, {}).get("observed")
        seen = obs.strips[chamber].get("observed")
        row = {"chamber": chamber, "card_state": wanted, "return_state": seen,
               "return_rgb": obs.strips[chamber].get("rgb"), "same": None}
        if seen in ("missing", "unknown"):
            state_cn = "原遮罩无有效原读" if seen == "missing" else "颜色含混"
            missing.append(f"步骤 {card_step['step']} {chamber} 显色条{state_cn}（{seen}）")
            row["same"] = None
        elif wanted is not None and seen != wanted:
            wet_cn = "显湿（洋红）" if seen == "wet" else f"读为 {seen}"
            inconsistent.append(
                f"步骤 {card_step['step']} {chamber} 显色条{wet_cn} RGB {_rgb_text(obs.strips[chamber].get('rgb'))}，"
                f"原卡同刻为 {wanted}（干色绿黄）")
            row["same"] = False
        else:
            row["same"] = True
        strip_checks.append(row)
    return {"step": card_step["step"], "t_s": card_step["t_s"],
            "card_name": card_step["name"], "return_name": obs.name,
            "original_sha256": obs.digest, "workpiece": obs.workpiece, "shift": obs.shift,
            "measurements": evidence, "window_checks": [
                {"port": p, "card": card_step["opening_states"].get(p),
                 "return": obs.window_state(p)} for p in card_step["opening_states"]],
            "yoke_check": yoke_check, "strip_checks": strip_checks,
            "missing": missing, "inconsistent": inconsistent}


def receive_return(frames, options, card):
    options = dict(options)
    layout, observations = observe_frames(frames, options)
    card_steps = sorted(card["steps"], key=lambda row: (row["t_s"], row["step"]))
    incoming_by_step = {o.step: o for o in observations if o.step is not None}
    incoming_by_time = {round(o.t_s, 3): o for o in observations}
    conflicts = []
    missing = []
    issue_log = []
    card_digests = {row["original_sha256"] for row in card_steps}
    if len({o.digest for o in observations}) != len(observations):
        conflicts.append("返件选择中有同一张原照被用于多个时刻。")
    for o in observations:
        if o.digest in card_digests:
            conflicts.append(f"{o.name}：所选返件照片属于原单卡片本身，不是独立现场照。")
        if o.workpiece is not None and card.get("workpiece") is not None and o.workpiece != card["workpiece"]:
            conflicts.append(f"{o.name}：工件码 {o.workpiece} 与原卡 {card['workpiece']} 不一致。")
        if o.shift is not None and card.get("shift") is not None and o.shift == card["shift"]:
            conflicts.append(f"{o.name}：返件仍带原单班次码 {o.shift}；交接要求同一原单下的独立现场照。")
        if o.step is not None and o.step not in {row["step"] for row in card_steps}:
            conflicts.append(f"{o.name}：步骤码 {o.step} 不在原卡四个时刻之内。")
    checkpoints = []
    field_issues = []
    for card_step in card_steps:
        obs = incoming_by_step.get(card_step["step"])
        if obs is None:
            obs = incoming_by_time.get(round(card_step["t_s"], 3))
        if obs is None:
            missing.append(f"缺少步骤 {card_step['step']}（t={card_step['t_s']:g}s）的独立返件照片")
            field_issues.append({"t_s": card_step["t_s"], "step": card_step["step"],
                                 "severity": "pending", "site": "photo",
                                 "message": f"缺少步骤 {card_step['step']} 的独立返件照片。"})
            continue
        row = _compare_step(card_step, obs, options)
        checkpoints.append(row)
        for item in row["missing"]:
            missing.append(item)
            # Strip reads are adjudicated per holding segment below, at the
            # segment-end trigger, so they do not headline every photo.
            if "显色条" not in item:
                site = "yoke" if "轭" in item else "window" if "机械窗" in item else "water"
                field_issues.append({"t_s": card_step["t_s"], "step": card_step["step"],
                                     "severity": "pending", "site": site, "message": item})
        for item in row["inconsistent"]:
            conflicts.append(item)
            if "显色条" not in item:
                site = "yoke" if "轭" in item else "window" if "机械窗" in item else "water"
                field_issues.append({"t_s": card_step["t_s"], "step": card_step["step"],
                                     "severity": "discrepancy", "site": site, "message": item})
    # Recompute the return's own shared-timeline certification.
    return_analysis = analyze_timeline(observations, options)
    for item in return_analysis["pending"]:
        if item["reason"] not in missing:
            missing.append(item["reason"])
    # Segment-level verdicts are the handover's per-segment sign-off, anchored
    # at the segment-end photograph trigger (wet = confirmed discrepancy;
    # missing/ambiguous = supplement that segment).
    segment_issues = []
    for seg in return_analysis["segments"]:
        verdict = seg["strip_verdict"]
        if verdict == "certified-dry":
            continue
        severity = "discrepancy" if verdict in ("strip-wet-withheld", "handle-not-open") else "pending"
        segment_issues.append({
            "t_s": seg["t_end_s"], "step": seg.get("end_step"),
            "severity": severity, "site": f"{seg['chamber']}-strip" if "strip" in verdict else "handle",
            "segment": seg["segment"], "chamber": seg["chamber"],
            "message": seg["verdict_reason"] or f"Segment {seg['segment']} {seg['chamber']} verdict {verdict}.",
        })
    issue_log = field_issues + segment_issues
    issue_log.sort(key=lambda e: (e["t_s"], 0 if e["severity"] == "discrepancy" else 1, e["site"]))
    # De-duplicate identical headlines while preserving order.
    deduped = []
    seen = set()
    for entry in issue_log:
        key = (entry["t_s"], entry["severity"], entry["message"])
        if key not in seen:
            seen.add(key)
            deduped.append(entry)
    issue_log = deduped
    first_issue = issue_log[0] if issue_log else None
    # Re-apply the card's adopted use to the periods the return can actually prove.
    chosen = card.get("adoption", {}).get("chosen_use")
    recheck = {"chosen_use": chosen}
    rc = return_analysis["circuits"]
    if chosen == "dual-chamber-ge-13":
        target = card.get("adoption", {}).get("dual", {}).get("threshold_s", DUAL_TARGET_S)
        b_ok = rc["B"]["certifiable_seconds"] + 1e-9 >= target
        c_ok = rc["C"]["certifiable_seconds"] + 1e-9 >= target
        recheck.update({"threshold_s": target,
                        "B_certifiable_s": rc["B"]["certifiable_seconds"],
                        "C_certifiable_s": rc["C"]["certifiable_seconds"],
                        "re_certified": b_ok and c_ok,
                        "reason": ("独立返件在同一时间轴上再次证得 B、C 各≥目标秒数，原承诺用途可再签证。"
                                   if b_ok and c_ok else
                                   f"该返件自身可签证 B {rc['B']['certifiable_seconds']:g}s / "
                                   f"C {rc['C']['certifiable_seconds']:g}s，按其试条与原读证据不能再签证原采用的双腔用途。")})
    elif chosen == "B-continuous-16":
        continuous = not rc["B"]["certifiable_intervals"] or _covers_full(rc["B"]["certifiable_intervals"],
                                                                          card["moments_s"][0], card["moments_s"][-1])
        recheck.update({"B_certifiable_s": rc["B"]["certifiable_seconds"], "re_certified": continuous})
    # A confirmed contradiction is "different"; otherwise any unreadable or
    # ambiguous necessary evidence makes the return "pending" for supplement.
    state = "different" if conflicts else "pending" if missing else "matches"
    reason = {
        "different": "独立现场返件与留存排气卡存在已证实不符；下方 issue_log 按触发时刻给出第一处不符。",
        "pending": "返件缺少受支持的原读或试条颜色含混；请按所标段补原读/清晰复照后再签。",
        "matches": "独立返件重读工件/班次、实水位、机械窗、实际轭刻与换位前后触发时刻，"
                   "并在同一时间轴上重新证得原采用的排气用途。",
    }[state]
    report = {
        "title": "V226 独立返件排气核对 · Receive an independent vent handover return",
        "card_language": "zh-CN",
        "return_state": state,
        "card_title": card.get("title"),
        "card_proof": options.get("card_proof"),
        "return_groups": [o.name for o in observations],
        "checkpoints": checkpoints,
        "issue_log": issue_log,
        "first_issue": first_issue,
        "return_schedule": return_analysis["schedule"],
        "segment_certification": return_analysis["segments"],
        "return_periods": [{"circuit": ch, **rc[ch]} for ch in ("B", "C")],
        "adoption_recheck": recheck,
        "pending_items": return_analysis["pending"],
        "conflicts": sorted(set(conflicts)),
        "missing": sorted(set(missing)),
        "statistics": {"state": state, "expected_triggers": len(card_steps),
                       "photographed_triggers": len(observations),
                       "B_certifiable_seconds": rc["B"]["certifiable_seconds"],
                       "C_certifiable_seconds": rc["C"]["certifiable_seconds"],
                       "issues": len(issue_log), "conflicts": len(set(conflicts)),
                       "missing": len(set(missing))},
        "decision": {"usable": state == "matches", "reason": reason},
    }
    region = _evidence_region(observations, layout)
    arrays = native_layers(frames[0], region)
    return report, arrays


def _covers_full(intervals, lo, hi):
    merged = merge_intervals(intervals)
    return bool(merged) and abs(merged[0][0] - lo) < 1e-6 and abs(merged[-1][1] - hi) < 1e-6 \
        and all(merged[i + 1][0] <= merged[i][1] + 1e-6 for i in range(len(merged) - 1))


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

def _circuit_rows(card):
    circuits = card.get("circuits")
    if isinstance(circuits, dict):
        return [{"circuit": ch, **circuits[ch]} for ch in ("B", "C") if ch in circuits]
    rows = card.get("circuit_periods") or []
    return [row for row in rows if isinstance(row, dict) and row.get("circuit") in ("B", "C")]


def vent_sheet_csv(report):
    card = report.get("vent_card") or report
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["Hydraulic Log · V226 共用轭双腔排气交接操作单（教学用）"])
    writer.writerow(["来源批次", card.get("source", VENT_SOURCE), "工件码", card.get("workpiece"),
                     "原单班次", card.get("shift"), "卡片证明", report.get("card_proof", card.get("card_proof", ""))])
    adoption = card.get("adoption", {})
    writer.writerow(["本次采用用途", adoption.get("chosen_use"), "",
                     "结论", adoption.get("chosen_reason", "")])
    sacrificed = adoption.get("sacrificed_use") or {}
    writer.writerow(["未同时交付用途", sacrificed.get("title", ""),
                     "缺口秒数", sacrificed.get("missing_seconds", "")])
    for gap in sacrificed.get("missing_intervals", []):
        writer.writerow(["缺口时段", gap.get("circuit"), f"{gap['interval'][0]:g}-{gap['interval'][1]:g}s",
                         gap.get("seconds"), gap.get("reason", "")])
    writer.writerow([])
    writer.writerow(["逐照实读（按触发时刻排序）"])
    writer.writerow(["相对时刻s", "步骤码", "照片", "原照SHA256", "A水位mm", "B水位mm", "C水位mm",
                     "AB/BC/B vent/C vent 窗指示", "B/C通风把手", "实轭x mm", "轭尖板列", "轭读状态",
                     "B条RGB/判定", "C条RGB/判定"])
    for row in card.get("steps", []):
        lv = row["levels_mm"]
        ws = row["opening_states"]
        yk = row["yoke"]
        st = row["strips"]
        writer.writerow([row["t_s"], row["step"], row["name"], row["original_sha256"],
                         lv.get("A"), lv.get("B"), lv.get("C"),
                         " / ".join(f"{k}={v}" for k, v in ws.items()),
                         f"B={ws.get('B-vent')} C={ws.get('C-vent')}",
                         yk.get("x_mm"), yk.get("tip_board_x"), yk.get("observed"),
                         f"{_rgb_text(st['B'].get('rgb'))} / {st['B'].get('observed')}",
                         f"{_rgb_text(st['C'].get('rgb'))} / {st['C'].get('observed')}"])
    writer.writerow([])
    writer.writerow(["持轭段 × 每路可签证排气时段"])
    writer.writerow(["段", "起s", "止s", "轭x mm", "腔", "喉高mm", "段内最低裕度mm",
                     "水压穿越时刻s", "计算有效区间", "计算秒", "段末试条", "段判定",
                     "可签证区间", "可签证秒", "段末原照SHA256"])
    for seg in card.get("segments", []):
        writer.writerow([seg["segment"], seg["t_start_s"], seg["t_end_s"], seg["x_mm"], seg["chamber"],
                          seg["throat_mm"], seg["min_level_minus_throat_margin_mm"],
                          ";".join(f"{v:g}" for v in seg["crossing_times_s"]),
                          _interval_text(seg["hydraulic_intervals"]), seg["hydraulic_seconds"],
                          seg["strip_observed"],
                          f"{seg['strip_verdict']}｜{VERDICT_CN.get(seg['strip_verdict'], '')}",
                          _interval_text(seg["certifiable_intervals"]), seg["certifiable_seconds"],
                          seg["end_sha256"]])
    writer.writerow([])
    writer.writerow(["每路汇总（同一时间轴，不得把两路各自最优时间相加）"])
    writer.writerow(["腔", "计算区间", "计算累计s", "可签证区间", "可签证累计s"])
    for row in _circuit_rows(card):
        writer.writerow([row["circuit"], _interval_text(row["computed_intervals"]),
                         row["computed_seconds"], _interval_text(row["certifiable_intervals"]),
                         row["certifiable_seconds"]])
    writer.writerow([])
    writer.writerow(["用途比较（同一次真实安排）"])
    writer.writerow(["候选安排", "B计算s", "C计算s", "双腔各≥13", "B全程16"])
    for alt in adoption.get("alternative_arrangements", []):
        writer.writerow([alt.get("arrangement"), alt.get("B_hydraulic_s"), alt.get("C_hydraulic_s"),
                         "是" if alt.get("dual_ge_13") else "否",
                         "是" if alt.get("B_full_16") else "否"])
    writer.writerow([])
    writer.writerow(["冲突结论", adoption.get("conflict_explained", "")])
    writer.writerow(["教学签收", "操作人：__________", "教具核对：__________", "日期：__________"])
    return stream.getvalue().encode("utf-8-sig")


def vent_operation_markdown(report, receipts=None):
    card = report.get("vent_card") or report
    adoption = card.get("adoption", {})
    lines = []
    lines.append("# V226 共用轭双腔排气交接 · 教具操作单")
    lines.append("")
    lines.append(f"- 来源批次：`{card.get('source', VENT_SOURCE)}`")
    lines.append(f"- 工件码（原照刻读）：**{card.get('workpiece')}**；原单班次：**{card.get('shift')}**")
    lines.append(f"- 相对触发时刻（秒，取自原照触发时间）：{', '.join(f'{t:g}' for t in card.get('moments_s', []))}")
    lines.append(f"- 卡片证明 SHA-256：`{report.get('card_proof', card.get('card_proof',''))}`")
    lines.append("")
    lines.append("## 1. 每张原图的实际读取")
    lines.append("")
    lines.append("| t (s) | 步骤码 | B 水位 mm | C 水位 mm | A mm | B-vent/C-vent 指示 | 实轭 x mm | 轭尖板列 | B 试条 | C 试条 | 原照 |")
    lines.append("|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|")
    window_cn = {"vent_open": "通风把手开", "water_open": "水闸开", "closed": "闭",
                 "missing": "缺读", "unknown": "不明", "wrong-kind": "指示种类错"}
    for row in card.get("steps", []):
        lv, ws, yk, st = row["levels_mm"], row["opening_states"], row["yoke"], row["strips"]
        b_win = window_cn.get(ws.get("B-vent"), ws.get("B-vent"))
        c_win = window_cn.get(ws.get("C-vent"), ws.get("C-vent"))
        tip = yk.get("tip_board_x")
        lines.append(
            f"| {row['t_s']:g} | {row['step']} | {lv.get('B'):g} | {lv.get('C'):g} | {lv.get('A'):g} | "
            f"{b_win} / {c_win} | {yk.get('x_mm'):g} | {tip:g} | "
            f"{st['B'].get('observed')} {_rgb_text(st['B'].get('rgb'))} | "
            f"{st['C'].get('observed')} {_rgb_text(st['C'].get('rgb'))} | "
            f"`{row['original_sha256'][:12]}` |")
    lines.append("")
    lines.append("轭尺标定：标定板原行 y=337；紫色尺尖 (211,72,159) 自板列 x=307 起每 4 原格 1 mm；"
                 "B/C 显色条板坐标 (259,338)/(449,338)，干色 (190,205,105)、湿色 (196,58,94)，通道容差 ±10。")
    lines.append("")
    sched = card.get("schedule", {})
    lines.append("## 2. 同一时间轴上的轭位与中断")
    lines.append("")
    lines.append(f"- 轭日程：{schedule_summary(sched)}。")
    ch = sched.get("change")
    if ch:
        lines.append(f"- 换位起止用同次原照触发时刻：开换 **t={ch['t_start']:g}s**（`{ch['start_name']}`，"
                     f"`{ch['start_sha256'][:12]}`）→ 重新锁住 **t={ch['t_end']:g}s**（`{ch['end_name']}`，"
                     f"`{ch['end_sha256'][:12]}`），正好 {ch['seconds']:g}s；这两秒 B、C 两路都中断。")
    lines.append("- 喉高：B = 39 + x；C = 51 − x。有效排气条件：同一实际时刻同一轭位、当地水位严格低于实喉、且不在换轭两秒内。")
    lines.append("- 工卡保证相邻实拍时刻之间水位直线变化；时段按线性交点解析计算，不用计划刻代替实刻。")
    lines.append("")
    lines.append("## 3. 每路真正能保证、可签证的排气时段")
    lines.append("")
    lines.append("| 腔 | 计算有效区间 | 计算累计 | 试条签证区间 | 可签证累计 |")
    lines.append("|---|---|---:|---|---:|")
    for row in _circuit_rows(card):
        ch_name = row["circuit"]
        lines.append(f"| {ch_name} | {_interval_text(row['computed_intervals'])} | {row['computed_seconds']:g} s | "
                     f"{_interval_text(row['certifiable_intervals'])} | **{row['certifiable_seconds']:g} s** |")
    lines.append("")
    lines.append("分段证据：")
    lines.append("")
    lines.append("| 段 | 时间 s | x | 腔 | 喉 | 水位端点 | 最小裕度 | 计算区间 | 段末试条 | 判定 | 可签证 s |")
    lines.append("|---|---|---:|---|---:|---|---:|---|---|---|---:|")
    for seg in card.get("segments", []):
        lines.append(
            f"| {seg['segment']} | {seg['t_start_s']:g}–{seg['t_end_s']:g} | {seg['x_mm']:g} | {seg['chamber']} | "
            f"{seg['throat_mm']:g} | {seg['level_start_mm']:g}→{seg['level_end_mm']:g} | "
            f"{seg['min_level_minus_throat_margin_mm']:g} | {_interval_text(seg['hydraulic_intervals'])} | "
            f"{seg['strip_observed']} | {VERDICT_CN.get(seg['strip_verdict'], seg['strip_verdict'])} | "
            f"{seg['certifiable_seconds']:g} |")
    lines.append("")
    lines.append("## 4. 两项用途的冲突与本次采用")
    lines.append("")
    d = adoption.get("dual", {})
    b = adoption.get("B_continuous", {})
    lines.append(f"- 双腔各≥13 s：B 可签证 **{d.get('B_certifiable_s'):g} s**、C **{d.get('C_certifiable_s'):g} s** "
                 f"→ {'**满足**' if d.get('feasible') else '不满足'}。")
    sacrificed = adoption.get("sacrificed_use") or {}
    lines.append(f"- B 全程 16 s 连续：本安排连续覆盖 = **{_yesno(b.get('continuous_full_run'))}**；"
                 f"缺口 {_interval_text(b.get('gap_intervals', []))}（共 {b.get('missing_seconds'):g} s）。")
    lines.append(f"- 两用途能否由同一次真实安排同时交付：**{_yesno(adoption.get('jointly_achievable_in_one_arrangement'))}**。")
    lines.append(f"- 冲突机理：{adoption.get('conflict_explained','')}")
    lines.append("")
    chosen_cn = {"dual-chamber-ge-13": "双腔各累计 ≥13 s 排气演示",
                 "B-continuous-16": "B 路整个 16 s 不停连续校对"}.get(adoption.get("chosen_use"), "暂无可用采用用途（先补证/解冲突）")
    lines.append(f"**本次定交：{chosen_cn}（用途代码 `{adoption.get('chosen_use')}`）。** {adoption.get('chosen_reason','')}")
    if sacrificed:
        lines.append("")
        lines.append(f"**另一项未同时交付的用途：{sacrificed.get('title','')}**")
        for gap in sacrificed.get("missing_intervals", []):
            lines.append(f"- {gap['circuit']}：[{gap['interval'][0]:g}, {gap['interval'][1]:g}] s，"
                         f"缺 {gap['seconds']:g} s —— {gap['reason']}")
        if sacrificed.get("counterfactual"):
            lines.append(f"- 反事实的另一次真实执行：{sacrificed['counterfactual']}")
    lines.append("")
    if receipts:
        lines.append("## 5. 现场独立返件核对（同一原单选照）")
        lines.append("")
        for label, rep in receipts.items():
            if rep is None:
                continue
            state = rep.get("return_state")
            lines.append(f"### {label} — 状态：{STATE_CN.get(state, state)}（`{state}`）")
            fi = rep.get("first_issue")
            if fi:
                severity_cn = "不符" if fi.get("severity") == "discrepancy" else "待补"
                lines.append(f"- 第一处{severity_cn}（按触发时刻排序）：t={fi['t_s']:g}s 步骤 {fi['step']}，"
                             f"[{fi.get('site','')}] {fi['message']}")
            rc = {row["circuit"]: row for row in rep.get("return_periods", [])}
            if rc:
                lines.append(f"- 返件自身可签证：B {rc['B']['certifiable_seconds']:g} s "
                             f"{_interval_text(rc['B']['certifiable_intervals'])}；"
                             f"C {rc['C']['certifiable_seconds']:g} s {_interval_text(rc['C']['certifiable_intervals'])}")
            recheck = rep.get("adoption_recheck", {})
            lines.append(f"- 对原承诺用途的再签证：{_yesno(recheck.get('re_certified'))}。{recheck.get('reason','')}")
            if rep.get("conflicts"):
                lines.append("- 不符项：")
                for item in rep["conflicts"][:8]:
                    lines.append(f"  - {item}")
            if rep.get("missing"):
                lines.append("- 待补项：")
                for item in rep["missing"][:8]:
                    lines.append(f"  - {item}")
            lines.append("")
    lines.append("## 6. 证据保全与签收")
    lines.append("")
    lines.append("- 原照、独立遮罩按字节保存于本批次；本单记录每张原照 SHA-256、实际采用轭位、触发时刻、"
                 "每路可签证时段与采用用途。普通水线、总量（本批全程 128 ml：A46+B/C 合计 82）与窗指示一致，"
                 "但不能替代轭位—喉高—试条这一步。")
    lines.append("- 原照必要水位/轭刻缺证或试条颜色含混时，对应段待补，不先签。")
    lines.append("")
    lines.append("操作人：____________  教具核对：____________  日期：____________")
    return "\n".join(lines) + "\n"
