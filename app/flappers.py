"""Flapping creature: a creature that hangs on strings and flaps its wings, from a picture of its parts.

It is the old flying-bird mobile. The body is a flat plate cut to the creature's shape seen from the side; it hangs
upright, like a fin. The two wings are flat plates that lie level, one each side of the body's back, and hook onto it
so they can swing up and down. A string from each wing goes up to a bar, the body hangs from the wings, and a string
with a weight hangs below the body. Pull the weight and the body drops, so the wing tips swing up; let go and they
flap back.

The picture shows the two parts apart on a plain background: the body from the side (no wings), and ONE wing laid
flat with the edge that joins the body straight along its bottom. Your own, or one ChatGPT draws or redraws from any
picture of the creature (`STYLE`). The other wing is its mirror image.

The wings hook on with nothing extra to buy or print: each wing has two T-shaped tabs; each goes through the wide
part of a slot in the body and lifts into the narrow top of it, where the hanging weight keeps it. The same shapes
work laser cut. Where the strings are tied decides how the wings sit, so that is worked out from the weight of the
body and the wings (`rest`), and a row of holes lets you move the strings if yours sits differently.
"""
from __future__ import annotations

import functools
import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, MM, F, Made, extrude, only, union, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Pictures and photos"
STYLE = ("A parts sheet for a cut-out flapping toy, in flat cartoon style. On the LEFT of the picture: the creature's body seen exactly "
         "from the side, facing right, in a flying pose with its legs tucked up, drawn WITHOUT any wings. On the RIGHT of the picture, "
         "well apart from the body and not touching it: ONE of its wings, laid flat and seen from directly above, standing upright in "
         "the picture with the wing tip at the top, and the edge that joins the body as a straight, wide, level edge along the wing's "
         "bottom. Draw the wing big: about as tall as the body is long. Thick dark outline round both parts, only 4 or 5 flat colours, "
         "no shading, no gradients, no text, no labels, no arrows, nothing else in the picture, plain white background, simple chunky "
         "shapes. Wide picture.")
WORK = 1400                 # the picture is worked out at this many dots on its longest side
RIM = 0.8                   # the colours stop this far inside a piece's edge (mm)
NECK, OVER, HEAD = 6.0, 2.5, 2.5    # a wing's T-shaped tab: its neck's width, how far the head sticks out each side, the head's depth
GAP = 1.1                   # the room between a wing and the body, each side, as a share of the thickness: lets the wing swing
ROOM = 2.5                  # extra height in the slots (mm): a tilted tab needs more room up and down than a level one
OVER_SLOTS = 3.5            # how much body is left above the slots (mm)
HOLE_PITCH = 0.014          # how far apart a wing's string holes are, as a share of the wing span
LEAN = 0.3                  # the bar's string holes are this much of the string's length further out than the wings' holes:
                            # more makes the wings steadier but the flap smaller
SITS_AT = 12.0              # the wings are meant to rest with their tips this many degrees up
SHOW_TURN, SHOW_VIEW = -35.0, 0.72   # how the picture shows it: turned this many degrees towards you, seen from this high (0 top, 1 front)
SWINGS = 50.0               # the wings can swing this far up or down before they touch the body
PULLS = {"round": "A round token", "gift": "A gift box with a bow", "sweet": "A wrapped sweet", "star": "A star", "heart": "A heart",
         "name": "A round token with a name on it"}
COLOUR_STYLES = {"raised": "Standing up from the front (like icing)", "flush": "Flush in the faces"}
HINGES = {"clips": "Clips with rings (like the ones in the videos: the wings swing a long way)", "tabs": "Hook-on tabs (no extra pieces)"}
CLIP_LEG, CLIP_W, CLIP_OPEN, CLIP_DOWN = 1.6, 6.0, 3.4, 4.5     # a clip: its legs' thickness, how wide it is along the body, the
                                                                # ring's opening, and how far below the body's back the rings' middles are (mm)
CLIP_RING = (5.5, 2.0)      # a clip's rings: outside radius and how thick the ring is (mm)
CLIP_APART = 13.0           # the two clips are this far either side of the middle of the wings' base (mm)


# ----------------------------------------------------------------------------
# Reading the picture: the outline and flat colours of everything in it, kept as drawn
# ----------------------------------------------------------------------------
@functools.lru_cache(maxsize=6)
def read_picture(path_str, stamp, n_colours):
    """What is drawn in a picture with a plain background: its outline and one flat shape for each colour, with the
    outlines and small details (eyes, a beak) kept as they are drawn. In dots, the picture's middle at 0, 0, y up.
    Returns {"outline", "regions", "palette", "rgb"} (the colours from the one covering most), or raises ValueError
    with a plain sentence."""
    from PIL import Image, ImageFilter, ImageOps
    from scipy import ndimage as ndi
    from skimage import measure
    from . import colors, puzzle
    im = ImageOps.exif_transpose(Image.open(path_str)).convert("RGBA")
    k = WORK / max(im.size)
    im = im.resize((max(8, round(im.width * k)), max(8, round(im.height * k))), Image.LANCZOS)
    rgba = np.asarray(im)
    fg = puzzle._foreground(rgba)
    if fg is None:
        raise ValueError("I couldn't find a plain background in the picture. Use a picture of the parts on a plain white background, "
                         "or have ChatGPT redraw it (tick 'Start from the picture chosen above').")
    ys, xs = np.nonzero(fg)
    y0, y1, x0, x1 = max(0, ys.min() - 8), ys.max() + 9, max(0, xs.min() - 8), xs.max() + 9
    fg = fg[y0:y1, x0:x1]
    rgb = np.asarray(im.convert("RGB").filter(ImageFilter.MedianFilter(3)))[y0:y1, x0:x1]
    labels, _ = colors.reduce(rgb[fg].astype(float), np.ones(int(fg.sum())), n_colours)
    n = int(labels.max()) + 1
    lab = np.full(fg.shape, -1, dtype=np.int64)
    lab[fg] = labels
    # the soft edge between two colours comes out as a thin line of a third: every dot too thin to be an area of its
    # own joins the nearest real area
    real = np.zeros_like(fg)
    for c in range(n):
        real |= ndi.binary_opening(lab == c, structure=puzzle._disk(2))
    sizes = np.bincount(lab[real], minlength=n)
    for c in np.nonzero((sizes > 0) & (sizes < 0.0015 * fg.sum()))[0]:           # and a colour that covers next to nothing
        real &= lab != c
    if not real.any():
        raise ValueError("I couldn't make out the picture's colours. Try a simpler picture with a few flat colours.")
    _, (iy, ix) = ndi.distance_transform_edt(~real, return_indices=True)
    lab = np.where(fg, lab[iy, ix], -1)
    cover = np.bincount(lab[fg], minlength=n)
    order = [int(c) for c in np.argsort(-cover) if cover[c] > 0]
    cy, cx = (fg.shape[0] - 1) / 2, (fg.shape[1] - 1) / 2

    def traced(mask, soft):
        f = ndi.gaussian_filter(np.pad(mask.astype(np.float32), 4), soft)
        polys = [np.column_stack([c[:, 1] - 4 - cx, cy - (c[:, 0] - 4)]) for c in measure.find_contours(f, 0.5) if len(c) >= 6]
        return CS(polys, manifold3d.FillRule.EvenOdd).simplify(0.12) if polys else CS()

    outline = traced(fg, 1.5)
    regions = [traced(lab == c, 0.9) ^ outline for c in order]
    colours = [rgb[lab == c].mean(axis=0) for c in order]
    return {"outline": outline, "regions": regions, "palette": [colors.to_hex(c) for c in colours],
            "rgb": [list(map(float, c)) for c in colours]}


def parts(s, folder, made, colours):
    """The two parts drawn in the picture, in dots: {"body": (outline, colour areas), "wing": (outline, colour areas),
    "palette", "rgb"}, or None (with the reason said) if the picture doesn't show a body and a wing apart."""
    from . import pictures
    path = pictures.picture_file(s, folder, made)
    try:
        a = read_picture(str(path), path.stat().st_mtime, int(colours))
    except ValueError as e:
        made.warnings.append(str(e))
        return None
    blobs = sorted(a["outline"].decompose(), key=lambda p: -p.area())
    blobs = [b for b in blobs if b.area() >= 0.12 * blobs[0].area()]
    if len(blobs) < 2:
        made.warnings.append("This picture shows one thing. A flapping creature needs its two parts drawn apart: the body from the side "
                             "with no wings, and one wing laid flat beside it. Tick 'Start from the picture chosen above' and press "
                             "Draw it, and ChatGPT redraws your creature that way.")
        return None
    in_order = sorted(blobs, key=lambda p: p.bounds()[0] + p.bounds()[2])
    body = in_order[-1] if s["swap"] else in_order[0]
    wing = max((b for b in blobs if b is not body), key=lambda p: p.area())
    return {"body": (body, [r ^ body for r in a["regions"]]), "wing": (wing, [r ^ wing for r in a["regions"]]),
            "palette": list(a["palette"]), "rgb": a["rgb"]}


# ----------------------------------------------------------------------------
# Measuring flat shapes
# ----------------------------------------------------------------------------
def runs(shape, at, across=False, width=0.4):
    """The pieces of a shape along the upright line at x = `at` (or, with `across`, the level line at y = `at`):
    [(start, end)], the longest first."""
    b = shape.bounds()
    if across:
        strip = shape ^ CS.square((b[2] - b[0] + 2, width)).translate((b[0] - 1, at - width / 2))
        got = [(p.bounds()[0], p.bounds()[2]) for p in strip.decompose() if p.area() > 1e-6]
    else:
        strip = shape ^ CS.square((width, b[3] - b[1] + 2)).translate((at - width / 2, b[1] - 1))
        got = [(p.bounds()[1], p.bounds()[3]) for p in strip.decompose() if p.area() > 1e-6]   # (no empty slivers at the very edge)
    return sorted(got, key=lambda r: r[0] - r[1])


def holds(shape, at):
    """Is this spot inside the shape?"""
    return not (CS.circle(0.15, 8).translate(at) ^ shape).is_empty()


def centre_of(shape):
    """A flat shape's middle by weight (its centroid) and its area."""
    area = cx = cy = 0.0
    for ring in shape.to_polygons():
        p = np.asarray(ring, dtype=float)
        q = np.roll(p, -1, axis=0)
        w = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        area += w.sum() / 2
        cx += ((p[:, 0] + q[:, 0]) * w).sum() / 6
        cy += ((p[:, 1] + q[:, 1]) * w).sum() / 6
    return (cx / area, cy / area), abs(area)


# ----------------------------------------------------------------------------
# The wing: its base cut straight, with the tabs that hook it onto the body
# ----------------------------------------------------------------------------
def tab_sizes(thick):
    """The sizes that go with a thickness: {"gap", "neck": its length, "head": its length along the body, "pitch": from
    one slot to the next, "root": how long a wing's base must be, "notch": how deep the notches in it are}."""
    gap = GAP * thick
    head = NECK + 2 * OVER
    pitch = head + 4.0
    return {"gap": gap, "neck": 2 * gap + thick, "head": head, "pitch": pitch, "root": 3 * pitch + head + 6.0,
            "notch": 2 * gap + HEAD + 1.0}


def slot_places(sizes):
    """Where the four slots are along the body, measured from the middle of the wings' base: the left wing's two (the
    outer pair), then the right wing's two (the inner pair). Each wing's pair is centred, so it hangs straight."""
    p = sizes["pitch"]
    return (-1.5 * p, 1.5 * p), (-0.5 * p, 0.5 * p)


def flat_wing(outline, regions, turn):
    """The wing as drawn, turned so its base is at the bottom, its base cut straight, and the middle of the base put at
    0, 0 (the wing going up from there). Returns (outline, colour areas, how long the base is), still in dots."""
    if turn:
        outline, regions = outline.rotate(turn), [r.rotate(turn) for r in regions]
    b = outline.bounds()
    base = b[1] + 0.04 * (b[3] - b[1])
    keep = CS.square((b[2] - b[0] + 4, b[3] - b[1])).translate((b[0] - 2, base))
    wing = max((outline ^ keep).decompose(), key=lambda p: p.area())
    lo, hi = runs(wing, base + 0.5, across=True)[0]
    move = (-(lo + hi) / 2, -base)
    return wing.translate(move), [(r ^ wing).translate(move) for r in regions], hi - lo


def with_tabs(wing, mine, others, thick):
    """A wing (its base along y = 0, going up) with its two T-shaped tabs below the base at `mine`, and notches cut
    in its base at `others`, where the other wing's tabs come through the body and swing. If the drawn base is
    shorter than the tabs need, a plain bar is added along it."""
    z = tab_sizes(thick)
    bar = CS.square((z["root"], z["notch"] + 4.0)).translate((-z["root"] / 2, 0.0)).offset(-1.5, ROUND).offset(1.5, ROUND)
    bar = bar ^ CS.square((z["root"], z["notch"] + 4.0)).translate((-z["root"] / 2, 0.0))
    shape = union(wing, bar)
    for x in others:
        shape = shape - CS.square((z["head"] + 4.0, z["notch"] + 1.0)).translate((x - z["head"] / 2 - 2.0, -1.0))
    for x in mine:
        shape = union(shape, CS.square((NECK, z["neck"] + 0.6)).translate((x - NECK / 2, -z["neck"])),
                      CS.square((z["head"], HEAD)).translate((x - z["head"] / 2, -z["neck"] - HEAD)))
    return max(shape.decompose(), key=lambda p: p.area())


def clip_sizes(thick):
    """The sizes that go with clips, across the body from its middle: {"gap": the clip's inside, "yc": the rings'
    middles, "yroot": a wing's base, "slot0", "slot1": its slot, measured out from the wing's base}."""
    ro, w = CLIP_RING
    ri = ro - w
    gap = thick + 0.25
    yc = gap / 2 + CLIP_LEG + ro - 1.0                       # (the ring runs 1 mm into the clip's leg)
    half = thick / 2 + 0.25
    near, far = math.sqrt(ri * ri - half * half), math.sqrt(ro * ro - half * half)    # where the ring passes through the wing
    yroot = yc + 0.76                                         # the wing's base, inside the ring: a strip 2.2 mm wide, then the slot
    del far                                                   # (the ring reaches furthest out at the wing's middle, so the slot goes past ro)
    return {"gap": gap, "yc": yc, "yroot": yroot, "slot0": yc + near - 0.3 - yroot, "slot1": yc + ro + 0.4 - yroot}


def clip_profile(thick):
    """One clip, as its flat shape across the body (y across, z up, 0 at the body's back): a U that pushes down over
    the body's back with a ring each side; each ring has an opening at its top towards the body, through which the
    strip along a wing's base slides in. It is cut CLIP_W thick, lying on that face, with no supports."""
    c = clip_sizes(thick)
    ro, w = CLIP_RING
    ri = ro - w
    out = c["gap"] / 2 + CLIP_LEG
    deep = CLIP_DOWN + ro - 1.0
    shape = CS.square((2 * out, deep + 1.6)).translate((-out, -deep)) - CS.square((c["gap"], deep + 0.01)).translate((-c["gap"] / 2, -deep - 0.01))
    for side in (1, -1):
        ring = (CS.circle(ro, 64) - CS.circle(ri, 64)).translate((side * c["yc"], -CLIP_DOWN))
        cut = CS.square((CLIP_OPEN, ro + 1.0)).translate((-CLIP_OPEN / 2, 0.0)).rotate(side * 45.0).translate((side * c["yc"], -CLIP_DOWN))
        shape = shape + (ring - cut)
    return shape


def with_slots(wing, xs, thick):
    """A wing (its base along y = 0, going up) with a slot near its base at each x, for a clip's ring; a plain bar is
    added along the base if the drawn base is too short to hold them."""
    c = clip_sizes(thick)
    reach = max(abs(x) for x in xs) + CLIP_W / 2 + 4.0
    deep = c["slot1"] + 3.0
    bar = CS.square((2 * reach, deep)).translate((-reach, 0.0)).offset(-1.5, ROUND).offset(1.5, ROUND)
    bar = bar ^ CS.square((2 * reach, deep)).translate((-reach, 0.0))
    shape = union(wing, bar)
    for x in xs:
        shape = shape - CS.square((CLIP_W + 0.8, c["slot1"] - c["slot0"])).translate((x - CLIP_W / 2 - 0.4, c["slot0"]))
    return max(shape.decompose(), key=lambda q: q.area())


def slot(x, top, thick):
    """A slot in the body for one wing tab: a wide window (the tab's head goes through it) with a narrow pocket on top
    (the tab's neck lifts into it and hangs there). `top` is the pocket's top. Returns (the hole, how tall it is)."""
    z = tab_sizes(thick)
    pocket, window = thick + 0.4, thick + 0.8 + ROOM
    hole = union(CS.square((NECK + 0.8, pocket + 0.1)).translate((x - NECK / 2 - 0.4, top - pocket)),
                 CS.square((z["head"] + 1.0, window)).translate((x - z["head"] / 2 - 0.5, top - pocket - window)))
    return hole, pocket + window


# ----------------------------------------------------------------------------
# How it hangs
# ----------------------------------------------------------------------------
def rest(join, hole, middle, body_w, wing_w, bar, string):
    """How the creature hangs at rest, both sides alike, seen from the front. `join`: how far a wing's hinge is from
    the middle; `hole` and `middle`: a wing's string hole and its middle by weight, measured from its hinge (out, up)
    with the wing level; `body_w`, `wing_w`: the weight of the body and of ONE wing (any unit); `bar`: how far a bar
    hole is from the middle; `string`: the length of string between wing and bar. It settles where its weight is lowest.
    Returns (how many degrees the wing tips are up, how far the hinges hang below the bar), or None if it can't
    settle (the wings would flip right up or hang straight down)."""
    deg = np.arange(-80.0, 80.01, 0.25)
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    hx, hy = hole[0] * c - hole[1] * s, hole[0] * s + hole[1] * c           # the hole, the wing turned
    my = middle[0] * s + middle[1] * c
    dx = join + hx - bar
    ok = np.abs(dx) < string
    drop = np.sqrt(np.where(ok, string ** 2 - dx ** 2, 0.0))               # how far the hole hangs below the bar
    hinge = -drop - hy
    energy = np.where(ok, body_w * hinge + 2 * wing_w * (hinge + my), np.inf)
    i = int(np.argmin(energy))
    if not ok.any() or i < 4 or i > len(deg) - 5:
        return None
    return float(deg[i]), float(-hinge[i])


def string_holes(own, across, out_by, up, body_w, wing_w, middle, line, clear, d, pitch, join=0.0):
    """Where a wing's string holes go: a row going out along the wing, in line with the creature's middle by weight
    (`across`, so it hangs level), `pitch` apart, set so that with the string in the middle one the wings rest with
    their tips a little up. `own`: the wing as drawn (base along y = 0); `out_by`: how far its base is from the hinge;
    `up`: how far above the hinge the string pulls; `clear`: how far out along the wing the holes must start.
    Returns ([(hole centre on the wing, degrees it rests at or None)], which one to start with, how far out the bar's
    holes go)."""
    room = own.offset(-(d / 2 + 1.6), ROUND)
    far = own.bounds()[3]

    def spot(q):                                             # the hole at this distance along the wing, as near the line as it fits
        got = runs(room, q, across=True)
        if not got:
            return None
        x = min((float(np.clip(across, lo, hi)) for lo, hi in got), key=lambda v: abs(v - across))
        return (x, q)

    tries = [(q, spot(q)) for q in np.arange(clear, max(far * 0.85, clear + 0.1), 0.5)]
    tries = [(q, at) for q, at in tries if at is not None]
    if not tries:
        return [], 0, 0.0
    balance = wing_w * middle[0] / (body_w / 2 + wing_w)      # where the body's pull and the wing's weight balance
    bar = join + max(balance, out_by + clear) + LEAN * line
    best = tries[0][0]
    for _ in range(2):                                        # the bar goes by the hole, and the hole by the bar: twice settles it
        sits = [(q, rest(join, (out_by + q, up), middle, body_w, wing_w, bar, line)) for q, _ in tries]
        known = [(abs(got[0] - SITS_AT), q) for q, got in sits if got]
        best = min(known)[1] if known else tries[min(len(tries) - 1, 2)][0]
        bar = join + out_by + best + LEAN * line
    picked = []
    for k in (-2, -1, 0, 1, 2):
        near = min(tries, key=lambda t: abs(t[0] - (best + k * pitch)))
        if abs(near[0] - (best + k * pitch)) < 0.3 and all(abs(near[0] - p[0]) > pitch - 0.3 for p in picked):
            picked.append(near)
    start = min(range(len(picked)), key=lambda i: abs(picked[i][0] - best))
    out = []
    for q, at in picked:
        got = rest(join, (out_by + q, up), middle, body_w, wing_w, bar, line)
        out.append((at, got[0] if got else None))
    return out, start, bar


# ----------------------------------------------------------------------------
# Small parts, and putting it together for the picture
# ----------------------------------------------------------------------------
def bar_shape(reach, hole):
    """The hanging bar: rounded ends, a string hole `reach` mm either side of the middle and one in the middle to hang it by."""
    bar = makers.rounded_rect(2 * reach + 14.0, 12.0, 6.0)
    for x in (-reach, 0.0, reach):
        bar = bar - CS.circle(hole / 2, 32).translate((x, 0.0))
    return bar


def weight_shape(hole, kind="round"):
    """The weight on the pull string, about as heavy as a round token 28 mm across, with its string hole 9.5 mm above
    its middle: a round token, a gift box with a bow, a wrapped sweet, a star or a heart."""
    punch = CS.circle(hole / 2 + 0.3, 24).translate((0.0, 9.5))
    if kind == "gift":
        box = makers.rounded_rect(28.0, 22.0, 2.0).translate((0.0, -3.0))
        loop = lambda side: CS.circle(5.5, 40).scale((1.25, 0.8)).translate((side * 6.0, 11.0))     # noqa: E731
        shape = box + loop(1) + loop(-1) + CS.circle(3.6, 32).translate((0.0, 9.5))
    elif kind == "sweet":
        middle = CS.circle(11.0, 64).scale((1.25, 0.95))
        end = lambda side: makers.poly([(side * 11.0, -3.5), (side * 21.0, -9.0), (side * 21.0, 9.0), (side * 11.0, 3.5)])  # noqa: E731
        shape = (middle + end(1) + end(-1)).rotate(90).translate((0.0, -2.0))
    elif kind == "star":
        pts = []
        for k in range(10):
            r = 17.5 if k % 2 == 0 else 8.0
            a = math.pi / 2 + k * math.pi / 5
            pts.append((r * math.cos(a), r * math.sin(a) - 2.0))
        shape = makers.poly(pts) + CS.circle(4.0, 32).translate((0.0, 9.5))
    elif kind == "heart":
        tip = CS.circle(1.5, 16).translate((0.0, -17.0))
        shape = CS.batch_hull([CS.circle(8.5, 48).translate((-7.0, 3.0)), tip]) + CS.batch_hull([CS.circle(8.5, 48).translate((7.0, 3.0)), tip])
        shape = shape + CS.circle(4.0, 32).translate((0.0, 9.5))
    else:
        shape = CS.circle(14.0, 64)
    return shape - punch


def weight_words(text, font):
    """A name for the round token, to press into its front, as big as fits."""
    from . import text2d
    cs = text2d.text_shape(text, font, 7.0)
    if cs.is_empty():
        return cs
    w, h = makers.size_of(cs)
    k = min(1.0, 21.0 / max(w, 1e-6), 9.0 / max(h, 1e-6))
    return text2d.text_shape(text, font, 7.0 * k).translate((0.0, -2.5))


def hook_shape(thick):
    """An S hook to hang it from a branch or a ceiling hook: two open rings, one each way."""
    w = max(3.0, thick + 0.6)
    ring = lambda r: CS.circle(r + w / 2, 64) - CS.circle(r - w / 2, 64)          # noqa: E731
    top = ring(9.0) - makers.poly([(0.0, 0.0), (14.0, -6.0), (14.0, 4.0)])          # open to the right, for the branch
    low = (ring(6.5) - makers.poly([(0.0, 0.0), (-11.0, 5.0), (-11.0, -3.5)])).translate((0.0, -15.5))     # open to the left, for the bar
    return top + low


def colour_patches(shape, regions, base, within=None):
    """The picture's colours on one piece: [(which colour, its flat shape)], none overlapping, none where the base
    colour (the piece itself) shows, all a little inside the piece's edge (and inside `within`, if given)."""
    from . import puzzle
    inside = shape.offset(-RIM, ROUND)
    if within is not None:
        inside = inside ^ within
    out, taken = [], CS()
    for c, region in enumerate(regions):
        if c == base:
            continue
        patch = puzzle._clean((region ^ inside) - taken)
        if not patch.is_empty():
            out.append((c, patch))
            taken = union(taken, patch)
    return out


def drawn_lines(shape, patches, within=None):
    """The picture's dark lines on one piece (what is left between its colours), for engraving."""
    from . import puzzle
    coloured = union(*[p for _, p in patches])
    if coloured.is_empty():
        return CS()
    inside = shape.offset(-0.3, ROUND)
    if within is not None:
        inside = inside ^ within
    return puzzle._clean(inside - coloured.offset(0.05, ROUND), 0.3, 0.5)


def stood(solid, thick):
    """A plate made lying flat (its picture side up), stood upright along the creature's middle, its picture side to the front."""
    return solid.rotate((90.0, 0.0, 0.0)).translate((0.0, thick / 2, 0.0))


def swung(solid, side, hinge_z, degrees, hinge_y=0.0):
    """A wing in its place, swung about the hinge line (along the body, at height `hinge_z`, `hinge_y` out from the
    middle) so its tip is `degrees` up. `side`: 1 for the creature's left wing (it goes out behind the body as you look
    at its picture side), -1 for its right."""
    hy = side * hinge_y
    return solid.translate((0.0, -hy, -hinge_z)).rotate((side * degrees, 0.0, 0.0)).translate((0.0, hy, hinge_z))


def put_together(pieces, thick, at, out_by, hinge_top, lift, drop=0.0, slide=0.0, hinge_y=0.0, clips=()):
    """The body and the wings in their places: the body upright, each wing hooked on and swung `lift` degrees tip up
    (and let down `drop` mm in its slots, and slid `slide` mm in towards the body: the slots leave it that freedom). `pieces`: {"body", "left wing", "right wing"}, each a list of
    (filament, solid lying flat as it is made, name). Returns [(filament, solid, name)]."""
    hinge_z = hinge_top - thick / 2
    out = [(slot_, stood(sol, thick), name) for slot_, sol, name in pieces["body"]]
    for name, side in (("left wing", 1), ("right wing", -1)):
        for slot_, sol, part in pieces[name]:
            placed = sol.translate((at, side * (out_by - slide), hinge_top - thick - drop))
            out.append((slot_, swung(placed, side, hinge_z - drop, lift, hinge_y), part))
    for slot_, x, seat in clips:                               # each clip on the body's back, across it
        solid = extrude(clip_profile(thick), CLIP_W)
        where = np.array([[0.0, 0.0, 1.0, x - CLIP_W / 2], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, seat]])
        out.append((slot_, solid.transform(where), "clip"))
    return out


def string_between(p, q):
    blob = M.cube((0.9, 0.9, 0.9), True)
    return M.batch_hull([blob.translate(tuple(p)), blob.translate(tuple(q))])


def spread(sizes, gap, most):
    """Lay rectangles (width, height) out in rows no wider than `most`: where each one's bottom left corner goes."""
    out, x, y, row = [], 0.0, 0.0, 0.0
    for w, h in sizes:
        if x > 0 and x + w > most:
            x, y, row = 0.0, y - row - gap, 0.0
        out.append((x, y - h))
        x, row = x + w + gap, max(row, h)
    return out


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def flapping_creature(s, output, folder=None, bed=None):
    from . import puzzle
    made = Made()
    bed = bed or (256.0, 256.0, 256.0)
    span, string = float(s["span"]), float(s["string"])
    t = float(s["thick"] if output == "3d" else s["material"])
    got = parts(s, folder, made, int(s["colours"]))
    if got is None:
        return made
    palette, rgb = got["palette"], got["rgb"]
    base = int(np.argmin([np.mean(c) for c in rgb]))          # the darkest colour (the outlines) is what each piece is made of
    z = tab_sizes(t)
    clips = output == "3d" and s["hinge"] == "clips"
    cz = clip_sizes(t)
    out_by = cz["yroot"] if clips else t / 2 + 2 * z["gap"]   # how far a wing's base is from the middle (with tabs, the strings pull it out)
    hinge_y = cz["yc"] if clips else 0.0                      # where it swings: on the clips' rings, or at the body
    # --- the wing: as long as the size asked for allows, its base cut straight
    wing_px, wing_cols_px, _ = flat_wing(*got["wing"], {"up": 0, "right": 90, "down": 180, "left": -90}[s["tip"]])
    k = (span / 2 - out_by) / max(wing_px.bounds()[3], 1e-6)
    wing = wing_px.scale((k, k))
    wing_cols = [r.scale((k, k)) for r in wing_cols_px]
    # --- the body: the same scale as the wing (or as asked), its middle by weight at 0, 0
    kb = k * float(s["body_pct"]) / 100.0
    body = got["body"][0].scale((kb, kb))
    (bx, by), _ = centre_of(body)
    body = body.translate((-bx, -by))
    body_cols = [r.scale((kb, kb)).translate((-bx, -by)) for r in got["body"][1]]
    bb = body.bounds()
    # --- where the wings hook on: along the body's back, over its middle unless moved
    at = (bb[2] - bb[0]) * float(s["place"]) / 100.0
    half = (CLIP_APART + CLIP_W / 2 + 3.0) if clips else z["root"] / 2
    tops = [col[0][1] for col in (runs(body, x) for x in np.linspace(at - half, at + half, 13)) if col]      # the body's back there
    if len(tops) < 13:
        made.warnings.append("The wings' base is longer than the body there. Make it bigger, make the body bigger, or move the wings "
                             "along the body.")
        return made
    slots, tall, seat = [], 0.0, None
    if clips:                                                 # two flat seats in the body's back, level, for the clips
        seats = []
        for cx in (-CLIP_APART, CLIP_APART):                  # each seat is the body's back right there, cut level
            x0 = at + cx - CLIP_W / 2 - 0.3
            got = [col[0][1] for col in (runs(body, x) for x in np.linspace(x0, x0 + CLIP_W + 0.6, 7)) if col]
            if len(got) < 7:                                  # (the seat runs off the end of the body)
                made.warnings.append("The wings sit too near the end of the body to hook on there. Move the wings along the body "
                                     "towards its middle, or make the body bigger.")
                return made
            seats.append((x0, min(got), max(got)))
        seat = min(lo for _, lo, _ in seats)
        body = body - union(*[CS.square((CLIP_W + 0.6, hi - seat + 0.5)).translate((x0, seat)) for x0, _, hi in seats])
        hinge_top = seat - CLIP_DOWN + t / 2                  # the wings' middle is level with the rings' middles
        left_at = right_at = (-CLIP_APART, CLIP_APART)
    else:
        hinge_top = min(tops) - OVER_SLOTS                    # the top of the slots' pockets: the wings' top face
        left_at, right_at = slot_places(z)
        for x in left_at + right_at:
            hole, tall = slot(at + x, hinge_top, t)
            slots.append(hole)
    if slots and (union(*slots).offset(2.0, ROUND) - body).area() > 0.5:
        made.warnings.append("The body is too thin where the wings hook on, so the slots come close to its edge. Move the wings along "
                             "the body, or make the body bigger.")
    # --- the two wings: the left one as drawn, the right one its mirror image; their tabs are in different places
    if clips:
        wings = {"left wing": with_slots(wing, left_at, t), "right wing": with_slots(wing, right_at, t)}
        clear = cz["slot1"] + 1.0
    else:
        wings = {"left wing": with_tabs(wing, left_at, right_at, t), "right wing": with_tabs(wing, right_at, left_at, t)}
        clear = z["notch"] + 0.5
    wing_area = wing ^ CS.square((span, span)).translate((-span / 2, clear))       # the colours keep clear of the notches and slots
    (wx, wy), wing_w = centre_of(wings["left wing"])
    # --- how it hangs: the weights (flat areas of the same sheet), the strings, the bar
    body_w = centre_of(body)[1] + (centre_of(weight_shape(string, s["pull_shape"]))[1] if s["weight"] else 0.0)
    level_at = 2 * wing_w * (at + wx) / (body_w + 2 * wing_w)    # the whole creature's middle by weight, along the body
    line = float(np.clip(span * 0.4, 60.0, 150.0))            # the string between a wing and the bar
    pitch = max(HOLE_PITCH * span, string + 1.4)
    rel = out_by - hinge_y                                    # the wing's base, measured from where it swings
    row, start, reach = string_holes(wing_area, level_at - at, rel, t / 2, body_w, wing_w, (rel + wy, 0.0), line,
                                     clear + 3.5, string, pitch, join=hinge_y)
    if not row:
        made.warnings.append("The wings are too small for string holes. Make it bigger.")
        return made
    pull_runs = runs(body, level_at)
    low = min(lo for lo, _ in pull_runs) if pull_runs else bb[1]
    room = body.offset(-(string / 2 + 1.6), ROUND)
    pull_at = next(((level_at, low + up) for up in np.arange(string / 2 + 2.0, string / 2 + 20.0, 0.5) if holds(room, (level_at, low + up))),
                   (level_at, low + string / 2 + 2.0))
    hole_q = row[start][0]
    pose = rest(hinge_y, (rel + hole_q[1], t / 2), (rel + wy, 0.0), body_w, wing_w, reach, line)
    lift, hang = pose if pose else (SITS_AT, line)
    sits_at = lift
    if pose and s["pull"] > 0:                                # the picture can show the weight being pulled, to watch the flap
        pulled = rest(hinge_y, (rel + hole_q[1], t / 2), (rel + wy, 0.0), body_w * (1 + s["pull"] / 100.0), wing_w, reach, line)
        lift, hang = pulled if pulled else (lift, hang)
    # --- the finished flat shapes, their colours, and the small parts
    shapes = {"body": (body - union(*slots) if slots else body) - CS.circle(string / 2, 32).translate(pull_at)}
    for name, shape in wings.items():
        for hole, _ in row:
            shape = shape - CS.circle(string / 2, 32).translate(hole)
        shapes[name] = shape
    if len(shapes["body"].decompose()) != 1:
        made.warnings.append("The slots for the wings cut the body in two there. Move the wings along the body, or make the body bigger.")
    own = {"body": None, "left wing": wing, "right wing": wing}
    cols = {"body": body_cols, "left wing": wing_cols, "right wing": wing_cols}
    patches = {name: colour_patches(shape, cols[name], base, own[name]) for name, shape in shapes.items()}
    flip = lambda cs: cs.mirror((0.0, 1.0))                   # noqa: E731  the right wing is the left one's mirror image
    shapes["right wing"] = flip(shapes["right wing"])
    patches["right wing"] = [(c, flip(p)) for c, p in patches["right wing"]]
    own["right wing"] = flip(wing)
    bar, weight = bar_shape(reach, string), weight_shape(string, s["pull_shape"])
    made.palette = list(palette)
    # --- laid out to be made
    flat = [(n, sh) for n, sh in shapes.items()]
    if s["bar"]:
        flat.append(("hanging bar", bar))
    if s["weight"]:
        flat.append(("weight", weight))
    if s["hook"]:
        flat.append(("hook", hook_shape(t)))
    if clips:
        flat += [("clip 1", clip_profile(t)), ("clip 2", clip_profile(t))]
    engraved = {}
    if s["weight"] and s["pull_shape"] == "name" and s["pull_name"].strip():
        engraved["weight"] = weight_words(s["pull_name"].strip(), s["font"])
    raised = s["colour_style"] == "raised" and output == "3d"
    if output == "3d":
        from . import project
        inlay = float(s["inlay"]) if raised else min(float(s["inlay"]), t / 2 - 0.4)
        items, called, built = [], {}, {}
        for name, shape in flat:
            piece = extrude(shape, CLIP_W if name.startswith("clip") else t)
            if name in engraved and not engraved[name].is_empty():
                piece = piece - extrude(engraved[name], 0.8 + 0.01, t - 0.8)
            mine = patches.get(name, [])
            if mine:
                everything = union(*[p for _, p in mine])
                if not raised:
                    piece = piece - extrude(everything, inlay + 1.0, t - inlay)
                if s["both"]:
                    piece = piece - extrude(everything, inlay + 1.0, -1.0)
                piece = M.compose([p for p in piece.decompose() if p.volume() > 0.01])      # no specks left where colours meet an edge
            coloured, called[name] = [(base + 1, piece)], [name]
            for c, patch in mine:
                coloured.append((c + 1, extrude(patch, inlay, t) if raised else extrude(patch, inlay, t - inlay)))
                called[name].append(f"{name} colour {c + 1}")
                if s["both"]:
                    coloured.append((c + 1, extrude(patch, inlay, 0.0)))
                    called[name].append(f"{name} underside colour {c + 1}")
            items.append({"id": name, "solids": [sol for _, sol in coloured], "qty": 1, "colored": coloured})
            built[name] = [(slot_, sol, n) for (slot_, sol), n in zip(coloured, called[name])]
        plates = project.pack(items, bed)                     # as many plates as it takes; a piece may be turned to fit
        made.plates = [{"id": f"plate{k + 1}", "title": f"Plate {k + 1}",
                        "objects": [{"name": c["name"], "parts": [(slot_, sol, n) for (slot_, sol), n in zip(c["colored"], called[c["name"]])]}
                                    for c in plate["colored"]]} for k, plate in enumerate(plates)]
        made.solids = [part for plate in made.plates for o in plate["objects"] for part in o["parts"]]
        if len(plates) == 1:
            made.plates = None
        else:
            made.notes.append(f"The pieces go on {len(plates)} plates: " + "; ".join(
                f"plate {k + 1}: " + ", ".join(o["name"] for o in plate["objects"]) for k, plate in enumerate(made.plates)) + ".")
        if any(p.get("too_big") for p in plates):
            made.warnings.append("A piece is bigger than your printer's bed. Make it smaller.")
        used = sorted({base} | {c for ps in patches.values() for c, _ in ps})
        made.notes.append(("The picture's colours stand up from the front like icing" + (" and lie flush in the back" if s["both"] else "")
                           if raised else "The picture's colours print flush in the faces" + (", both sides, so it looks right from either side" if s["both"] else ""))
                          + ": " + ", ".join(f"filament {c + 1} {puzzle.colour_name(rgb[c])}" for c in used) + ".")
    else:
        boxes = [sh.bounds() for _, sh in flat]
        spots = spread([(b[2] - b[0], b[3] - b[1]) for b in boxes], 5.0, 380.0)
        lay = {n: (x - b[0], y - b[1]) for (n, _), b, (x, y) in zip(flat, boxes, spots)}
        for name, shape in flat:
            move = lay[name]
            made.cut(shape.translate(move))
            mine = patches.get(name, [])
            lines = drawn_lines(shape, mine, own.get(name))
            if not lines.is_empty() and lines.area() < 0.45 * shape.area():
                made.cut(lines.translate(move), "engrave")    # the drawn outlines
            else:                                             # no dark outlines to engrave: mark where the colours meet
                for _, p in mine:
                    made.cut(p.translate(move), "score")
        b = np.array([cs.bounds() for _, cs in made.laser])
        mid = (-(b[:, 0].min() + b[:, 2].max()) / 2, -(b[:, 1].min() + b[:, 3].max()) / 2)
        made.laser = [(role, cs.translate(mid)) for role, cs in made.laser]
        made.notes.append("The engraved lines are the picture's own outlines, to paint or stain between. Paint both sides of the body: it "
                          "is seen from both.")
    # --- the picture: put together and hanging as it rests, with its strings
    wood = output != "3d"
    main = 1 if wood else base + 1
    hinge_z = hinge_top - t / 2
    shown = []

    def dressed(name):                                        # one piece with its picture on it, lying flat as it is made
        if not wood:
            return built[name]
        return [(main, extrude(shapes[name], t), name),
                (2, extrude(drawn_lines(shapes[name], patches[name], own[name]), 0.15, t), f"{name} engraving")]

    made.flap = {"pieces": {name: dressed(name) for name in ("body", "left wing", "right wing")}, "thick": t, "at": at,
                 "out_by": out_by, "hinge_top": hinge_top, "hinge_y": hinge_y,
                 "clips": [(main, at + cx, seat) for cx in (-CLIP_APART, CLIP_APART)] if clips else []}   # kept so the fit of the wings can be checked
    shown += put_together(lift=lift, **made.flap)
    ang = math.radians(lift)
    bar_z = hinge_z + hang
    hole_x, out, up = at + hole_q[0], rel + hole_q[1], t / 2
    threads = []
    for side in (1, -1):
        on_wing = (hole_x, side * (hinge_y + out * math.cos(ang) - up * math.sin(ang)), hinge_z + out * math.sin(ang) + up * math.cos(ang))
        threads.append(string_between(on_wing, (level_at, side * reach, bar_z)))
    threads.append(string_between((level_at, 0.0, bar_z), (level_at, 0.0, bar_z + span * 0.1)))
    weight_z = pull_at[1] - span * 0.16
    threads.append(string_between((pull_at[0], 0.0, pull_at[1]), (pull_at[0], 0.0, weight_z)))
    shown.append((8, M.batch_boolean(threads, manifold3d.OpType.Add), "strings (yours to add)"))
    if s["bar"]:
        shown.append((main, extrude(bar.rotate(90), max(t, 3.0)).translate((level_at, 0.0, bar_z - max(t, 3.0) / 2)), "hanging bar"))
    if s["weight"]:
        shown.append((main, stood(extrude(weight.translate((pull_at[0], weight_z - 9.5)), t), t), "weight"))
    if s["hook"]:
        shown.append((main, stood(extrude(hook_shape(t).translate((level_at, bar_z + span * 0.1 + 6.0)), t), t), "hook"))
    floor = min(sol.bounding_box()[2] for _, sol, _ in shown)
    made.preview = [(slot_, sol.translate((0.0, 0.0, -floor)).rotate((0.0, 0.0, SHOW_TURN)), n) for slot_, sol, n in shown]
    made.view = SHOW_VIEW
    made.fine = 5
    # --- what to say
    wing_long = wing.bounds()[3]
    made.notes.insert(0, f"It is {span:g} mm from wing tip to wing tip: each wing is {wing_long:.0f} mm long, and the body is "
                      f"{bb[2] - bb[0]:.0f} mm long and {bb[3] - bb[1]:.0f} mm tall. The body hangs upright; the wings lie level each side of it.")
    if clips:
        made.notes.append("To hang the wings on: push a clip down over the body's back at each of the two flat notches (a drop of glue keeps "
                          "it there). Each clip has a ring on each side. Slide the narrow strip along a wing's base through a ring's opening, "
                          "so the ring runs through the wing's slot like a chain link; do both slots on each wing, picture side up. The "
                          "wings swing freely on the rings, a long way up and down.")
    else:
        made.notes.append("To hook the wings on: push a wing's two T-shaped tabs through the wide part of two slots in the body, then lift the "
                          "wing so the tabs sit in the narrow top of the slots. The wing whose tabs are far apart goes behind the body (as you "
                          "look at the creature facing right); the one whose tabs are close together goes in front. Both go picture side up. "
                          "Nothing to glue: the hanging weight keeps them in.")
    n_holes = len(row)
    which = "the only hole" if n_holes == 1 else f"hole {start + 1} of {n_holes}, counting out from the body"
    made.notes.append(f"To hang it: tie a string from each wing ({which}) up to the end hole of the bar on its side, with about {line:.0f} mm "
                      "of string between wing and bar, the same both sides. Hang the bar by its middle hole. Tie a string with the weight "
                      "to the hole under the body. Pull the weight gently and let go, and the wings flap.")
    if pose:
        made.notes.append(f"Worked out from the weight of the pieces, the wings should rest with their tips about {sits_at:.0f} degrees up. If "
                          "yours hang with the tips down, move both strings one hole further out; if the tips point up too steeply, one "
                          "hole nearer the body." + ("" if clips else f" The wings can swing about {SWINGS:.0f} degrees up or down before they touch the body."))
        if s["pull"] > 0:
            made.notes.append(f"The picture shows the weight being pulled, with the wing tips about {lift:.0f} degrees up. Set 'Pull on the "
                              "weight' back to 0 to see it at rest. What you make is the same either way.")
        if sits_at > 35:
            made.warnings.append("The body is heavy for these wings, so their tips will rest well up. Bigger wings, or a smaller body, "
                                 "sit flatter.")
    else:
        made.warnings.append("I couldn't find a place for the strings where the wings rest nearly level: the body is heavy for these wings. "
                             "It will still flap, but try the holes to see which sits best, or use bigger wings.")
    if abs(wings["left wing"].area() - (wing - CS.square((span, 2.0)).translate((-span / 2, -1.0))).area()) > 0.12 * wing.area():
        made.notes.append("The wing's base in the picture is short, so a plain bar was added along it to carry the tabs.")
    if s["hook"]:
        made.notes.append("The S hook hangs it from a tree branch or a ceiling hook: its small end goes through the bar's middle hole.")
    if s["weight"] and s["pull_shape"] != "round":
        made.notes.append(f"The pull weight is {PULLS[s['pull_shape']].lower()}" + (f" with \"{s['pull_name'].strip()}\" pressed into it"
                          if s["pull_shape"] == "name" and s["pull_name"].strip() else "") + "; the strings were placed for its weight.")
    made.notes.append("The picture shows it put together and hanging; the strings are yours to add.")
    return made


TEMPLATES = {
    "flapping_creature": {
        "title": "Flapping creature", "group": GROUP, "outputs": ["3d", "laser"], "build": flapping_creature, "needs_folder": True,
        "picture_style": STYLE,
        "about": "A creature that hangs on strings and flaps its wings when you pull the weight under it. From a picture of its two "
                 "parts: the body from the side, and one wing laid flat. ChatGPT can draw that from any picture of your creature. "
                 "3D printed in the picture's colours, or laser cut. The wings hook on: nothing to buy or glue.",
        "fields": [F("picture", "The parts (body from the side on the left, one wing laid flat on the right)", "picture", "sample:parrot_parts"),
                   MM("span", "Wing tip to wing tip", 360, 120, 500, step=5),
                   F("body_pct", "Body size (% of how big it is drawn beside the wing)", "number", 100, min=40, max=200, step=5),
                   F("place", "Move the wings along the body (% of its length; + towards the head)", "number", 0, min=-40, max=40, step=1),
                   CHOICE("tip", "In the picture, the wing's tip points", "up", {"up": "Up", "right": "To the right", "down": "Down", "left": "To the left"}),
                   CHECK("swap", "In the picture, the wing is on the left and the body on the right", False),
                   F("colours", "Colours", "number", 7, min=2, max=8, step=1),
                   only(MM("thick", "Thickness", 3, 2.4, 5, step=0.2), "3d"),
                   only(CHOICE("hinge", "How the wings hang on", "clips", HINGES), "3d"),
                   only(CHOICE("colour_style", "The colours", "raised", COLOUR_STYLES), "3d"),
                   only(MM("inlay", "How far the colours stand up (or go in)", 0.6, 0.4, 3.0, step=0.1), "3d"),
                   only(CHECK("both", "Colours on both sides", True), "3d"),
                   only(MM("material", "Material thickness", 3, 2.4, 5, step=0.1), "laser"),
                   MM("string", "String holes", 2.2, 1.5, 4, step=0.1),
                   CHECK("bar", "A hanging bar", True), CHECK("hook", "An S hook to hang it from a branch or a ceiling hook", True),
                   CHECK("weight", "A weight for the pull string", True),
                   when(CHOICE("pull_shape", "The pull weight", "gift", PULLS), weight=[True]),
                   when(F("pull_name", "Name on the weight", "text", "NOAH"), pull_shape=["name"]),
                   when(F("font", "Font for the name", "font", "Luckiest Guy"), pull_shape=["name"]),
                   F("pull", "Pull on the weight (only to watch it flap in the picture)", "number", 0, min=0, max=100, step=10)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
