"""Cutters from a line drawing: for cookies, modelling clay and ceramics.

A black line drawing on a light page becomes a cutter and a stamp that drops inside it (the kind that sells best), a
cutter that also presses the drawing's lines in, a cutter, or a stamp, with a handle that screws into the back. Or, with
no drawing, a wavy round with words round its edge and a name in the middle (the personalised Christmas kind). Picking what you are cutting (cookie
dough, modelling clay, pottery clay) sets how tall and how deep everything is. Extras: a mirrored pair (earrings), a
hole for hanging (pendants), pottery clay's shrinkage allowed for, and a check for details too thin to print.

Everything is worked out on this computer from the picture's dots; nothing is sent anywhere.
"""
from __future__ import annotations

import functools
import math

import manifold3d
import numpy as np
from PIL import Image, ImageOps

from . import makers
from .makers import CHECK, CHOICE, CS, MM, SLOT, F, Made, extrude, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Pictures and photos"

# what you are cutting: its usual thickness, how deep the drawing presses in, and how the cutter is built for it (mm)
MATERIALS = {
    "cookies": {"name": "Cookies", "thick": 6.0, "press": 2.5, "room": 2.0, "wall": 0.9, "lip": 4.0, "base": 4.4, "line": 1.2, "open_h": 14.0, "lip_h": 1.6},
    "clay": {"name": "Modelling clay", "thick": 2.0, "press": 0.8, "room": 1.0, "wall": 0.8, "lip": 2.0, "base": 3.4, "line": 0.7, "open_h": 8.0, "lip_h": 1.2},
    "ceramics": {"name": "Ceramics", "thick": 4.0, "press": 1.5, "room": 1.5, "wall": 0.8, "lip": 3.0, "base": 4.0, "line": 0.9, "open_h": 11.0, "lip_h": 1.4},
}
THREADS = [(12.0, 1.75), (8.0, 1.25), (6.0, 1.0)]         # the handle's screw: the biggest that fits the back is used
SET_GAP = 0.5               # a set's stamp is this much smaller all round than its cutter, so it drops inside (mm)
SIZES = [(0.7, "small"), (1.0, "medium"), (1.35, "large")]  # "three sizes": how big each is beside the size asked for
PUSH = 9.0                  # the push-in handle's square peg (mm): held by your printer's push fit, and it can't turn
SHAPES = {"drawing": "My drawing", "round": "A wavy round with words (a name in the middle, words round the edge)",
          "banner": "A ribbon banner with words", "plaque": "A scalloped plaque with words"}
# the gift shapes with words pressed in (the same outlines as the ornaments and the cookie cutter)
WORD_SHAPES = ["heart", "star", "bauble", "scalloped", "tree", "stocking", "mitten", "bell", "house", "gingerbread", "snowman",
               "present", "reindeer", "angel", "santa_hat"]


# ----------------------------------------------------------------------------
# Reading a line drawing
# ----------------------------------------------------------------------------
def _grow(mask, r):
    from scipy import ndimage
    return mask if r <= 0 else ndimage.distance_transform_edt(~mask) <= r


def _shrink(mask, r):
    from scipy import ndimage
    return mask if r <= 0 else ndimage.distance_transform_edt(mask) > r


def _inside(dark):
    """Everything the lines close in: all that can't be reached from the page's edge without crossing a line."""
    from scipy import ndimage
    lab, _ = ndimage.label(~dark)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return ~np.isin(lab, edge[edge > 0])


def _biggest(mask):
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask, 0
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return lab == keep, int((sizes > 12).sum()) - 1


def _trace(mask, mm, cx, cy):
    """A dot picture's edge as a flat shape in mm, the picture's middle (cx, cy) at the origin, y going up."""
    from scipy import ndimage
    from skimage import measure
    if not mask.any():
        return CS()
    # the dots are blurred a little first, so the edge runs smoothly between them instead of in tiny steps
    padded = ndimage.gaussian_filter(np.pad(mask.astype(float), 4), 1.4)
    polys = []
    for c in measure.find_contours(padded, 0.5):
        if len(c) >= 8:
            polys.append(np.column_stack([(c[:, 1] - 4 - cx) * mm, -(c[:, 0] - 4 - cy) * mm]))
    if not polys:
        return CS()
    return CS(polys, manifold3d.FillRule.EvenOdd).simplify(0.015)


def _loose_ends(dark, line_w):
    """Where the drawing's lines end. Each end of a centre line is tested by spreading out from it along the ink for
    three line widths: from a real end the ink carries on in one direction only. From a little side twig (a rough
    edge grows them) it carries on both ways along the main line, and from a dot or a dash it doesn't carry on at all;
    neither of those is a loose end."""
    from scipy import ndimage
    from skimage import morphology
    skeleton = morphology.skeletonize(dark)
    around = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant") - 1
    H, W = dark.shape
    far = int(line_w * 3) + 4
    eight = np.ones((3, 3), dtype=bool)
    ends = []
    for r, c in np.argwhere(skeleton & (around <= 1)):
        r0, r1, c0, c1 = max(0, r - far - 2), min(H, r + far + 3), max(0, c - far - 2), min(W, c + far + 3)
        patch = dark[r0:r1, c0:c1]
        seed = np.zeros_like(patch)
        seed[r - r0, c - c0] = True
        near = ndimage.binary_dilation(seed, structure=eight, iterations=far - 3, mask=patch)
        front = ndimage.binary_dilation(near, structure=eight, iterations=3, mask=patch) & ~near
        if ndimage.label(front, structure=eight)[1] == 1:
            ends.append((int(r), int(c)))
    # a wide line's blunt end gives two or three ends close together: keep one for each
    kept = []
    for e in ends:
        if all(math.hypot(e[0] - k[0], e[1] - k[1]) > line_w * 2 for k in kept):
            kept.append(e)
    return np.array(kept, dtype=int).reshape(-1, 2)


def _join_ends(dark, shape, line_w, gap):
    """Join up small gaps in the outside line. A loose end of a line that reaches the outside (an ear whose line stops
    just short of the head, say) is joined to the nearest other line within `gap` dots. Lines well inside the drawing
    (eyes, a smile) are left alone. Returns the lines with the joins drawn in, and how many joins were made."""
    from PIL import ImageDraw
    from scipy import ndimage
    ends = _loose_ends(dark, line_w)
    if not len(ends):
        return dark, 0
    deep = ndimage.distance_transform_edt(shape)
    H, W = dark.shape
    reach = int(gap + line_w * 2) + 3
    eight = np.ones((3, 3), dtype=bool)
    joins = Image.new("L", (W, H), 0)
    pen = ImageDraw.Draw(joins)
    made = 0
    for r, c in ends:
        if deep[r, c] > line_w * 0.75 + 2:                  # well inside the drawing: not part of the outside line
            continue
        r0, r1, c0, c1 = max(0, r - reach), min(H, r + reach + 1), max(0, c - reach), min(W, c + reach + 1)
        patch = dark[r0:r1, c0:c1]
        seed = np.zeros_like(patch)
        seed[r - r0, c - c0] = True
        own = ndimage.binary_dilation(seed, structure=eight, iterations=int(gap * 1.5 + line_w) + 1, mask=patch)   # this line, back from its end
        others = np.argwhere(patch & ~own)
        if not len(others):
            continue
        far = np.hypot(others[:, 0] - (r - r0), others[:, 1] - (c - c0))
        k = int(np.argmin(far))
        if far[k] > gap + line_w * 0.5:
            continue
        rr, cc = others[k] + (r0, c0)
        pen.line([(int(c), int(r)), (int(cc), int(rr))], fill=255, width=max(2, int(round(line_w))))
        made += 1
    return (dark | (np.asarray(joins) > 0), made) if made else (dark, 0)


def _close_outline(dark, line_w):
    """For an outline that isn't closed: join two loose ends of its lines with a straight line, choosing the pair that
    closes in the most (and then once more, for an outline in two parts). Returns the lines with the joins drawn in and
    what they close in, or (dark, None) if no join closes a proper shape in."""
    from PIL import ImageDraw
    H, W = dark.shape
    best_shape = None
    for _ in range(2):
        ends = _loose_ends(dark, line_w)
        if len(ends) < 2 or len(ends) > 12:
            break
        have = _inside(dark).sum()
        best = None
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                if np.hypot(*(ends[i] - ends[j])) < line_w * 2:
                    continue
                trial = Image.new("L", (W, H), 0)
                ImageDraw.Draw(trial).line([(int(ends[i][1]), int(ends[i][0])), (int(ends[j][1]), int(ends[j][0]))], fill=255, width=max(2, int(round(line_w))))
                lines = dark | (np.asarray(trial) > 0)
                closes = _inside(lines)
                if best is None or closes.sum() > best[0]:
                    best = (closes.sum(), lines, closes)
        if best is None or best[0] < max(have * 1.3, dark.sum() * 1.8):
            break
        dark, best_shape = best[1], best[2]
    return dark, best_shape


def _without_arms(shape, line_w):
    """The shape without stray arms: a line that sticks out of the outline and closes nothing in (it would become a
    thin double wall on the cutter). Corners and everything wider than a line and a half are kept as they are."""
    from scipy import ndimage
    r = line_w * 0.8 + 1
    core = _grow(_shrink(shape, r), r) & shape
    spare = shape & ~core
    lab, n = ndimage.label(spare)
    if not n:
        return shape, 0
    sizes = ndimage.sum(spare, lab, range(1, n + 1))
    arms = np.nonzero(sizes > (line_w * 3) * line_w)[0] + 1      # longer than three line widths
    if not len(arms):
        return shape, 0
    return shape & ~np.isin(lab, arms), int(len(arms))


@functools.lru_cache(maxsize=12)
def _read(path, stamp, size_mm, line_mm, fix_thin):
    from scipy import ndimage
    from skimage import filters, morphology
    out = {"notes": [], "warnings": [], "thin_share": 0.0, "specks": 0, "joined": 0, "closed": True, "filled": False}
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    im = im.convert("L")
    want = int(min(1500, max(500, size_mm / 0.07)))
    k = want / max(im.size)
    im = im.resize((max(8, int(im.width * k)), max(8, int(im.height * k))), Image.LANCZOS)
    g = np.pad(np.asarray(im, dtype=float) / 255.0, 6, constant_values=1.0)
    try:
        dark = g < min(0.75, max(0.25, filters.threshold_otsu(g)))
    except ValueError:
        dark = g < 0.5
    if dark.mean() > 0.5:                                    # light lines on a dark page
        dark = ~dark
        g = 1.0 - g
        dark[:6] = dark[-6:] = False
        dark[:, :6] = dark[:, -6:] = False
    if dark.sum() < 30:
        raise ValueError("I couldn't find a drawing in that picture. A black line drawing on a white page works best.")
    rows, cols = np.nonzero(dark)
    mm = size_mm / max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)        # mm for each dot, near enough for now
    px = lambda v: v / mm                                    # noqa: E731
    # --- the outside edge: what the lines close in
    shape = _inside(dark)
    covered = dark.sum() / max(1, morphology.convex_hull_image(dark).sum())
    thickness = ndimage.distance_transform_edt(dark)
    on_lines = thickness[morphology.skeletonize(dark)]
    line_w = float(np.median(on_lines)) * 2 if len(on_lines) else px(1.0)       # how wide the drawing's lines are, in dots
    if covered <= 0.4:                                       # a line drawing: join up small gaps at the loose ends of lines
        joined, joins = _join_ends(dark, shape, line_w, px(max(2.0, min(6.0, size_mm * 0.07))))
        if joins and _inside(joined).sum() > shape.sum() * 1.005:          # only if the joins really close something in
            dark = joined
            shape = _inside(dark)
            out["notes"].append("Small gaps in the outside line were joined up.")
    if shape.sum() < dark.sum() * 1.5:
        if covered > 0.4:                                    # a filled-in picture or a photo, not a line drawing
            out["filled"] = True
            shape = ndimage.binary_fill_holes(dark)
            out["notes"].append("This looks like a filled-in picture or a photo more than a line drawing, so the cutter follows its "
                                "dark shape. A black line drawing on a white page gives the best result; for a colour picture, "
                                "the Cookie cutter tool follows its outline and colours.")
        else:                                                # the outline isn't closed: join its loose ends with a straight line
            out["closed"] = False
            bridged, closed_in = _close_outline(dark, line_w)
            if closed_in is not None:
                dark, shape = bridged, closed_in
                out["notes"].append("The outside line wasn't closed, so I joined its loose ends with a straight line. "
                                    "Close it up in your drawing if you want a different edge there.")
            else:
                shape = morphology.convex_hull_image(dark)
                out["warnings"].append("The outside line isn't closed, so the cutting edge wraps round the whole drawing instead. "
                                       "Join up the outside line in your drawing for an edge that follows it.")
    shape, loose = _biggest(shape)
    if loose > 0:
        out["notes"].append(f"{loose} loose bit{'s' if loose != 1 else ''} outside the main outline {'were' if loose != 1 else 'was'} left out.")
    shape = ndimage.binary_fill_holes(_grow(_shrink(shape, px(0.25)), px(0.25)) | _shrink(shape, px(0.25)))     # whiskers off
    if not out["filled"]:
        shape, arms = _without_arms(shape, line_w)
        if arms:
            shape, _ = _biggest(shape)
            out["notes"].append(f"{arms} line{'s' if arms != 1 else ''} sticking out of the outline {'were' if arms != 1 else 'was'} left off "
                                "the cutting edge (a line has to close a shape in to be cut round).")
    rows, cols = np.nonzero(shape)
    mm = size_mm / max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)        # now exactly: the edge's longest side
    cx, cy = (cols.min() + cols.max()) / 2, (rows.min() + rows.max()) / 2
    # --- the lines inside: everything dark that isn't the outside line itself
    lines = np.zeros_like(dark)
    if not out["filled"]:
        deep = ndimage.distance_transform_edt(shape)
        light_in = shape & ~dark
        if light_in.any():
            to_light = ndimage.distance_transform_edt(~light_in)
            rim = shape & (deep <= 1.6) & dark
            edge_w = float(np.percentile(to_light[rim], 75)) * 1.15 if rim.any() else px(1.0)
        else:
            edge_w = px(1.0)
        lines = dark & shape & (deep > edge_w + px(0.7))
        lab, n = ndimage.label(lines)
        if n:
            sizes = ndimage.sum(lines, lab, range(1, n + 1))
            small = np.nonzero(sizes < px(0.7) ** 2)[0] + 1
            out["specks"] = int(len(small))
            lines &= ~np.isin(lab, small)
    if lines.any():
        thickness = ndimage.distance_transform_edt(lines)
        skeleton = morphology.skeletonize(lines)
        widths = 2 * thickness[skeleton] * mm
        out["thin_share"] = float((widths < line_mm * 0.85).mean()) if len(widths) else 0.0
        if fix_thin:
            before = ndimage.label(lines)[1]
            blobs = _grow(_shrink(lines, px(line_mm * 1.1)), px(line_mm * 1.1)) & lines        # eyes, noses: kept as they are
            thin = lines & ~_grow(blobs, 1.5)
            redrawn = _grow(morphology.skeletonize(thin), px(line_mm) / 2)
            lines = (redrawn | blobs) & _shrink(shape, edge_w + px(0.5))
            lines = _shrink(_grow(lines, px(0.3)), px(0.3))          # slits narrower than 0.6 mm closed: they wouldn't print
            out["joined"] = max(0, before - ndimage.label(lines)[1])
    out["outline"] = _trace(shape, mm, cx, cy)
    out["lines"] = _trace(lines, mm, cx, cy)
    soft = 0.25
    out["outline"] = out["outline"].offset(-soft, ROUND).offset(2 * soft, ROUND).offset(-soft, ROUND).simplify(0.02)
    if not out["lines"].is_empty():
        out["lines"] = (out["lines"].offset(0.12, ROUND).offset(-0.12, ROUND) ^ out["outline"].offset(-0.6, ROUND)).simplify(0.02)
    return out


def read_drawing(path, size_mm, line_mm, fix_thin=True):
    """A line drawing worked out at `size_mm` (the longest side of its outside edge): the outside edge as one closed
    shape, the lines inside it (redrawn at `line_mm` wide where they were thinner, if fix_thin), and what was noticed."""
    from pathlib import Path
    p = Path(path)
    return _read(str(p), p.stat().st_mtime, round(float(size_mm), 2), round(float(line_mm), 2), bool(fix_thin))


def deepest(cs, pitch=0.4):
    """The spot inside a flat shape that is furthest from its edge, and how far that is."""
    from scipy import ndimage
    b = cs.bounds()
    nx, ny = int((b[2] - b[0]) / pitch) + 5, int((b[3] - b[1]) / pitch) + 5
    xs = b[0] + (np.arange(nx) - 2) * pitch
    ys = b[1] + (np.arange(ny) - 2) * pitch
    inside = makers._raster(cs, xs, ys)
    depth = ndimage.distance_transform_edt(inside) * pitch
    j, i = np.unravel_index(int(np.argmax(depth)), depth.shape)
    return (float(xs[i]), float(ys[j])), float(depth[j, i])


# ----------------------------------------------------------------------------
# The cutter, the stamp and the handle
# ----------------------------------------------------------------------------
def sharp_wall(outline, wall, height, z=0.0):
    """A cutting wall standing on z: straight on the inside (so the piece is exactly the outline), narrowing on the
    outside over its last millimetre or so to a fine edge that cuts cleanly."""
    ring = lambda w: outline.offset(w, ROUND, circular_segments=64) - outline       # noqa: E731
    fine = min(wall, 0.45)
    taper = min(1.2, height * 0.3)
    body = extrude(ring(wall), height - taper, z)
    steps = 4
    for k in range(steps):
        w = wall - (wall - fine) * (k + 1) / steps
        body = body + extrude(ring(w), taper / steps + (0.01 if k < steps - 1 else 0), z + height - taper + taper * k / steps - 0.01)
    return body


def raised(lines, h, z):
    """Lines standing `h` tall from z, their tops rounded off over the last half millimetre so dough and clay let go of
    them cleanly (straight-sided ribs hold on)."""
    c = min(0.5, h * 0.35)
    body = extrude(lines, h - c, z)
    for k, inset in enumerate((0.1, 0.22)):
        top = lines.offset(-inset, ROUND)
        if top.is_empty():
            break
        body = body + extrude(top, c / 2 + 0.01, z + h - c + k * c / 2 - 0.005)
    return body


def words_round(text, font, letter_mm, radius):
    """Words set round a circle, reading left to right over its top, the letters' feet on a circle `radius` mm out."""
    from . import text2d
    k = letter_mm / text2d._cap_height(text2d._open(font))
    glyphs = text2d._shaped(font, text, k)
    if not glyphs:
        return CS(), 0.0
    total = glyphs[-1][1] + glyphs[-1][2]
    pieces = []
    for g, x0, adv, _ in glyphs:
        if g.is_empty():
            continue
        mid = x0 + adv / 2
        ang = (mid - total / 2) / radius                      # how far round from the top (radians, clockwise)
        pieces.append(g.translate((-mid, 0.0)).rotate(-math.degrees(ang)).translate((radius * math.sin(ang), radius * math.cos(ang))))
    if not pieces:
        return CS(), 0.0
    return CS.batch_boolean(pieces, manifold3d.OpType.Add), total / radius


def banner_outline(size):
    """A ribbon banner `size` mm across: a band that arches up a little, with a forked tail tucked behind each end.
    Returns the outline, the band (where the words go) and the folds' lines."""
    W = size
    xb, h, sag = 0.36 * W, 0.3 * W, 0.05 * W
    top = [(x, h / 2 + sag * (1 - (x / xb) ** 2)) for x in np.linspace(-xb, xb, 41)]
    bot = [(x, -h / 2 + sag * (1 - (x / xb) ** 2)) for x in np.linspace(xb, -xb, 41)]
    band = makers.poly(top + bot)
    drop, th, notch = 0.1 * W, 0.78 * h, 0.07 * W
    tails = []
    folds = CS()
    for side in (-1, 1):
        x0, x1 = side * (xb - 0.06 * W), side * W / 2
        yc = -drop
        tail = [(x0, yc - th / 2), (x1, yc - th / 2), (x1 - side * notch, yc), (x1, yc + th / 2), (x0, yc + th / 2)]
        tails.append(makers.poly(tail))
        # the fold: a short line down the tail where it comes out from behind the band
        y_low = -h / 2 + sag * (1 - 1.0)
        folds = folds + CS.square((1.0, max(0.1, y_low - (yc - th / 2)))).translate((side * xb - 0.5, yc - th / 2))
    outline = band + CS.batch_boolean(tails, manifold3d.OpType.Add)
    soft = 0.03 * W                                           # no sharp tips or nooks: dough tears at a point
    outline = outline.offset(soft, ROUND, circular_segments=32).offset(-2 * soft, ROUND, circular_segments=32).offset(soft, ROUND, circular_segments=32)
    return outline, band, folds


def plaque_outline(size):
    """A plaque `size` mm across with a scalloped edge. Returns the outline and the panel inside it."""
    W, H = size, size * 0.64
    a = 0.06 * W
    inner = makers.rounded_rect(W - 2 * a, H - 2 * a, a * 0.6)
    ring = []
    for poly in inner.to_polygons():
        pts = np.array(poly)
        seg = np.roll(pts, -1, axis=0) - pts
        length = np.linalg.norm(seg, axis=1)
        total = length.sum()
        n = max(8, int(total / (1.7 * a)))
        cum = np.concatenate([[0], np.cumsum(length)])
        for t in np.linspace(0, total, n, endpoint=False):
            i = min(int(np.searchsorted(cum, t, side="right") - 1), len(pts) - 1)
            f = (t - cum[i]) / max(length[i], 1e-9)
            x, y = pts[i] + seg[i] * f
            ring.append(CS.circle(a, 32).translate((float(x), float(y))))
    outline = inner + CS.batch_boolean(ring, manifold3d.OpType.Add)
    return outline, inner


def word_design(kind, name, font, size, line):
    """A banner, a plaque or a gift shape `size` mm across with a border line inside its edge and the words as big as
    they go in the middle. Returns the outline, the lines to press in, and anything worth saying."""
    from . import gifts, text2d
    said = []
    if kind == "banner":
        outline, panel, extra = banner_outline(size)
        box = (0.0, 0.03 * size, 0.6 * size, 0.24 * size)
    elif kind == "plaque":
        outline, panel = plaque_outline(size)
        extra = CS()
        box = (0.0, 0.0, 0.72 * size, 0.4 * size)
    else:
        outline, box = gifts.shape_of(kind, size)
        w, h = makers.size_of(outline)
        k = size / max(w, h, 1e-6)                                # (the size asked for is the longest side)
        outline, box = outline.scale((k, k)), tuple(v * k for v in box)
        outline = CS.compose([CS([max(outline.to_polygons(), key=lambda q: abs(CS([q]).area()))])])
        panel, extra = outline, CS()
    inset = max(2.2, 0.05 * size)
    border = panel.offset(-inset, ROUND, circular_segments=64) - panel.offset(-inset - line, ROUND, circular_segments=64)
    lines = border + extra
    name = (name or "").strip()
    if name:
        cs = text2d.text_shape(name, font, 0.25 * size)
        room = panel.offset(-inset - line, ROUND)
        cs = gifts.fit_inside(cs, room, box, 1.2 * line, 0.3 * size)
        lines = lines + cs
        letter = makers.size_of(cs)[1]
        if letter < 5.0:
            said.append(f"The words are only {letter:.1f} mm tall at this size and may not press in clearly: a bigger size or "
                        "fewer words helps.")
    return outline, lines ^ outline.offset(-0.6, ROUND), said


def round_design(words, name, font, size, line):
    """A wavy round `size` mm across: a ring inside it, the words round the top above the ring, and the name across the
    middle. Returns the outline, the lines to press in, and anything worth saying."""
    R = size / 2
    n = max(12, int(round(size / 6.0)))
    a = 0.03 * size                                           # how deep the waves are
    pts = []
    for i in range(n * 16):
        th = 2 * math.pi * i / (n * 16)
        r = R - a * (1 - math.cos(n * th)) / 2
        pts.append((r * math.cos(th), r * math.sin(th)))
    outline = CS([pts])
    inner = R - a
    said = []
    ring_r = 0.72 * inner
    ring_w = max(line, 0.03 * size)
    lines = CS.circle(ring_r + ring_w / 2, 96) - CS.circle(ring_r - ring_w / 2, 96)
    base = ring_r + ring_w / 2 + 0.04 * inner                 # the words' feet
    top_room = 0.93 * inner - base - line                     # up to just inside the edge
    words = (words or "").strip()
    if words:
        letter = min(0.2 * inner, top_room)
        shape, angle = words_round(words, font, letter, base)
        if angle > math.radians(300):                         # too long to go round: smaller letters
            letter *= math.radians(300) / angle
            shape, angle = words_round(words, font, letter, base)
        lines = lines + shape
        if letter < 3.5:
            said.append(f"The words round the edge are only {letter:.1f} mm tall at this size and may not press in clearly: "
                        "a bigger round or fewer words helps.")
    name = (name or "").strip()
    if name:
        from . import text2d
        letter = 0.3 * ring_r
        cs = text2d.text_shape(name, font, letter)
        w, h = makers.size_of(cs)
        most_w, most_h = 1.75 * (ring_r - ring_w), 0.9 * (ring_r - ring_w)
        k = min(1.0, most_w / max(w, 1e-6), most_h / max(h, 1e-6))
        if k < 1.0:
            cs = text2d.text_shape(name, font, letter * k)
        lines = lines + cs
        if letter * k < 4.0:
            said.append(f"The name is only {letter * k:.1f} mm tall at this size: a bigger round or a shorter name presses in better.")
    lines = lines ^ outline.offset(-0.6 - line, ROUND)
    return outline, lines, said


def handle(d, pitch, reach, fit):
    """A knob with a threaded stud `reach` mm long. It prints knob down, stud up, with no supports.
    With d == "push" it has a square peg `pitch` mm across instead, your printer's fit smaller than the socket."""
    from . import workshop
    push = d == "push"
    if push:
        d = pitch * 1.25
    knob_r = max(9.0, d * 1.15)
    stem_r = max(4.0, d * 0.5 + 0.5)
    collar_r = d / 2 + 3.0
    z = 0.0
    parts = [M.cylinder(1.5, knob_r - 1.5, knob_r, 64)]                                    # a soft edge on the bed
    parts.append(M.cylinder(5.0, knob_r, knob_r, 64).translate((0, 0, 1.5)))
    z = 6.5
    parts.append(M.cylinder(knob_r - stem_r, knob_r, stem_r, 64).translate((0, 0, z)))       # in to the stem at 45 degrees
    z += knob_r - stem_r
    stem_h = 9.0
    parts.append(M.cylinder(stem_h, stem_r, stem_r, 64).translate((0, 0, z)))
    z += stem_h
    if collar_r > stem_r:
        parts.append(M.cylinder(collar_r - stem_r, stem_r, collar_r, 64).translate((0, 0, z)))   # out to the collar at 45 degrees
        z += collar_r - stem_r
    parts.append(M.cylinder(1.6, collar_r, collar_r, 64).translate((0, 0, z)))               # the collar that sits on the back
    z += 1.6
    if push:
        side = pitch - 2 * fit
        tip = min(0.5, reach * 0.3)
        stud = M.cube((side, side, reach - tip + 0.01), True).translate((0, 0, z - 0.01 + (reach - tip + 0.01) / 2))
        stud = stud + M.batch_hull([M.cube((side, side, 0.01), True).translate((0, 0, z + reach - tip)),
                                    M.cube((side - 2 * tip, side - 2 * tip, 0.01), True).translate((0, 0, z + reach))])
    else:
        stud = workshop.threaded(d - fit, pitch, reach).translate((0, 0, z - 0.01))
    solid = stud
    for p in parts:
        solid = solid + p
    return solid, knob_r


def hole_spot(outline, hole, wall, margin):
    """Where a hanging hole goes: at the top, in the middle, `margin` mm in from the edge."""
    b = outline.bounds()
    cx = (b[0] + b[2]) / 2
    strip = outline ^ CS.square((hole + 2 * wall, b[3] - b[1] + 2)).translate((cx - hole / 2 - wall, b[1] - 1))
    if strip.is_empty():
        return None
    top = max(p.bounds()[3] for p in strip.decompose())
    r = hole / 2 + wall
    y = top - margin - r
    for _ in range(40):                                       # down a little at a time until the whole hole is inside
        if (CS.circle(r + margin * 0.6, 48).translate((cx, y)) - outline).area() < 0.01:
            return (cx, y)
        y -= 0.4
    return None


def one_cutter(s, m, outline, lines, made, tag=""):
    """One cutter, cutter with the drawing pressed in, or stamp, standing on the bed, as two parts that print as one:
    the back you press on, and everything that stands up from it (the cutting edge and the drawing's lines).
    Returns (back, standing, the back's flat shape, the handle's thread or None)."""
    from . import workshop
    fit = makers_fit()
    T = s["thick"] if s["thick"] > 0 else m["thick"]
    press = min(m["press"] * T / m["thick"], T * 0.6)
    wall = m["wall"]
    kind = s["make"]
    hole_at = hole_spot(outline, s["hole_mm"], wall, 1.6 if s["material"] == "clay" else 2.5) if s["hole"] else None
    if s["hole"] and hole_at is None and not tag:
        made.warnings.append("There's no room near the top for a hanging hole. Make the cutter bigger or the hole smaller.")
    punch = CS()
    if hole_at is not None:
        punch = CS.circle(s["hole_mm"] / 2, 48).translate(hole_at)
        lines = lines - CS.circle(s["hole_mm"] / 2 + wall + 0.6, 48).translate(hole_at)
    if kind == "cutter":                                      # an open cutter: a cutting wall on a lip you press on
        H = max(m["open_h"], T + 6.0)
        lip_h = m["lip_h"]
        lip = outline.offset(wall + m["lip"], ROUND, circular_segments=64) - outline
        if hole_at is not None:                               # the hole's little tube is held by a bar across to the lip
            top = outline.bounds()[3]
            bar = CS.square((2.4, top - hole_at[1] + wall + 1)).translate((hole_at[0] - 1.2, hole_at[1])) ^ outline.offset(wall, ROUND)
            lip = (lip + bar + punch.offset(wall + 0.8, ROUND)) - punch
        standing = sharp_wall(outline, wall, H - lip_h, lip_h - 0.01)
        if hole_at is not None:
            standing = standing + sharp_wall(punch, wall, H - lip_h, lip_h - 0.01)
        return extrude(lip + (outline.offset(wall, ROUND, circular_segments=64) - outline), lip_h), standing, outline.offset(wall + m["lip"], ROUND), None
    base = m["base"]
    if kind == "imprint":                                     # a closed back, the cutting wall, and the drawing's lines standing lower
        shape = outline.offset(wall + m["lip"], ROUND, circular_segments=64)
        H = T + m["room"]
        back = makers.soft_extrude(shape, base, 0.0, 0.6)
        standing = sharp_wall(outline, wall, H, base - 0.01)
        if not lines.is_empty():
            standing = standing + raised(lines, H - T + press, base - 0.01)
        if hole_at is not None:
            standing = standing + sharp_wall(punch, wall, H, base - 0.01)
    else:                                                     # a stamp: just the back and the lines
        shape = outline
        back = extrude(shape, base)
        standing = M()
        if not lines.is_empty():                              # (raised about 1.5-2 mm for cookies, as the stamps people use are)
            standing = raised(lines, max(0.6, 0.75 * press), base - 0.01)
        elif not tag:
            made.warnings.append("A stamp needs lines inside the outline to press in, and this drawing has none.")
        if hole_at is not None:
            standing = standing + extrude(punch, max(0.6, 0.75 * press), base - 0.01)
    thread = None
    if s["handle"] and s.get("handle_kind", "screw") == "push":   # a square socket the handle's peg pushes into
        spot, room = deepest(shape)
        if room >= PUSH * 0.72 + 2.0:
            deep = base - 1.0
            sock = CS.square((PUSH, PUSH), True).translate(spot)
            cut = extrude(sock, deep + 0.01, -0.01) + extrude(sock.offset(0.5, ROUND), 0.5, -0.01)     # an easy start at the mouth
            back = back - cut
            thread = ("push", PUSH, deep - 0.3)
        elif not tag:
            made.notes.append("It's too small for a push-in handle, so none was made.")
    elif s["handle"]:                                         # a threaded hole in the back, where the back is widest
        spot, room = deepest(shape)
        for d, pitch in THREADS:
            if room >= d / 2 + 2.0:
                deep = base - 1.0
                cut = workshop.threaded(d + 2 * fit, pitch, deep + pitch, inside=True).translate((spot[0], spot[1], -pitch))
                cut = cut + M.cylinder(0.6, d / 2 + fit + 0.6, d / 2 + fit, 48).translate((spot[0], spot[1], -0.01))    # an easy start
                back = back - (cut ^ M.cylinder(deep, d, d, 8).translate((spot[0], spot[1], 0)))
                thread = (d, pitch, deep - 0.4)
                break
        else:
            if not tag:
                made.notes.append("It's too small for a screw-in handle, so none was made.")
    return back, standing, shape, thread


def makers_fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


def _design(s, m, folder, made, size):
    """The outline and the lines to press in, at `size` mm on the longest side: read from the drawing, or the wavy round
    with words. Returns the drawing's reading (as read_drawing does), or None if there is nothing to make."""
    if s["shape"] != "drawing":
        if s["shape"] == "round":
            outline, lines, said = round_design(s["words"], s["name"], s["font"], size, m["line"])
        else:
            outline, lines, said = word_design(s["shape"], s["name"], s["font"], size, m["line"])
        return {"outline": outline, "lines": lines, "notes": [], "warnings": said, "thin_share": 0.0, "joined": False, "specks": 0}
    from .pictures import picture_file
    path = picture_file(s, folder, made)
    try:
        d = read_drawing(path, size, m["line"], s["fix_thin"])
    except ValueError as e:
        made.warnings.append(str(e))
        return None
    if d["outline"].is_empty():
        made.warnings.append("I couldn't find an outline in that drawing.")
        return None
    return d


def _set_out(made, items, called, bed):
    """Set the pieces out on the bed: in rows, on as many plates as it takes (a piece may be turned a quarter round)."""
    from . import project
    if not bed:                                               # no printer known: a row, left to right
        x = 0.0
        for it in items:
            b = np.array([sol.bounding_box() for sol in it["solids"]])
            for (slot, sol), n in zip(it["colored"], called[it["id"]]):
                made.add(slot, sol.translate((x - b[:, 0].min(), -(b[:, 1].min() + b[:, 4].max()) / 2, 0)), n)
            x += b[:, 3].max() - b[:, 0].min() + 8.0
        return
    plates = project.pack(items, bed, tidy_turn=False)        # (kept the way they are drawn, so words read across)
    made.plates = [{"id": f"plate{k + 1}", "title": f"Plate {k + 1}",
                    "objects": [{"name": c["name"], "parts": [(slot, sol, n) for (slot, sol), n in zip(c["colored"], called[c["name"]])]}
                                for c in plate["colored"]]} for k, plate in enumerate(plates)]
    made.solids = [part for plate in made.plates for o in plate["objects"] for part in o["parts"]]
    if len(plates) == 1:
        made.plates = None
    else:
        made.notes.append(f"They go on {len(plates)} plates: " + "; ".join(
            f"plate {k + 1}: " + ", ".join(o["name"] for o in plate["objects"]) for k, plate in enumerate(made.plates)) + ".")
    if any(pl.get("too_big") for pl in plates):
        made.warnings.append("A piece is bigger than your printer's bed. Make it smaller.")


def drawn_cutter(s, output, folder=None, bed=None):
    made = Made()
    m = MATERIALS[s["material"]]
    grow = 1.0
    if s["material"] == "ceramics" and s["shrink"] > 0:
        grow = 1.0 / (1.0 - s["shrink"] / 100.0)
    kind = s["make"]
    sizes = SIZES if s["sizes"] else [(1.0, "")]
    # it prints with the cutting side up and is turned over to press, so it's made back to front: the piece then
    # comes out the same way round as the drawing
    flip = lambda cs: cs.mirror((1, 0))                       # noqa: E731
    items, called = [], {}                                    # each piece and its parts, to be set out on the bed
    threads = []
    first = None
    came_out = []
    for scale, label in sizes:
        d = _design(s, m, folder, made, s["size"] * scale * grow)
        if d is None:
            return made
        tag = f" ({label})" if label else ""
        if first is None:
            first = d
            made.notes += d["notes"]
            made.warnings += d["warnings"]
        outline, lines = d["outline"], d["lines"]
        w, h = makers.size_of(outline)
        came_out.append((label, w / grow, h / grow, w, h))
        if kind == "cutter":
            lines = CS()
        pieces = []                                           # (outline, lines, how it is made, its name, what stands up)
        if kind == "set":
            inset = outline.offset(-SET_GAP, ROUND, circular_segments=64)
            pieces.append((outline, CS(), "cutter", "cutter", "cutting edge"))
            pieces.append((inset, lines ^ inset.offset(-0.4, ROUND), "stamp", "stamp", "stamp lines"))
        else:
            name = "cutter" if kind != "stamp" else "stamp"
            stands = "cutting edge and lines" if kind == "imprint" else "cutting edge" if kind == "cutter" else "lines"
            pieces.append((outline, lines, kind, name, stands))
        for mirrored in ([False, True] if s["pair"] else [False]):
            for shape_cs, line_cs, how, name, stands in pieces:
                one = {**s, "make": how, "hole": s["hole"] and kind != "set"}
                cs_o, cs_l = (shape_cs, line_cs) if mirrored else (flip(shape_cs), flip(line_cs))
                quiet = "x" if (mirrored or label not in ("", "medium")) else ""      # (say things once, not for every copy)
                back, standing, shape, thread = one_cutter(one, m, cs_o, cs_l, made, tag=quiet)
                pre = "mirrored " if mirrored else ""
                parts = [(s["slot"], back, f"{pre}{name} back{tag}")]
                if not standing.is_empty():
                    parts.append((s["edge_slot"], standing, f"{pre}{stands}{tag}"))
                items.append({"id": f"{pre}{name}{tag}", "solids": [q[1] for q in parts], "qty": 1, "colored": [(q[0], q[1]) for q in parts]})
                called[f"{pre}{name}{tag}"] = [q[2] for q in parts]
                if thread is not None and thread[:2] not in [t_[:2] for t_ in threads]:
                    threads.append(thread)
    for thread in threads:
        knob, knob_r = handle(thread[0], thread[1], thread[2], makers_fit())
        hid = "handle" if len(threads) == 1 else ("push-in handle" if thread[0] == "push" else f"handle M{thread[0]:g}")
        items.append({"id": hid, "solids": [knob], "qty": 1, "colored": [(s["handle_slot"], knob)]})
        called[hid] = [hid]
    _set_out(made, items, called, bed)
    if len(threads) == 1 and threads[0][0] == "push":
        made.notes.append("The handle's square peg pushes into the back (your printer's push fit, so it holds and can't turn). It "
                          "prints beside the rest, knob down." + (" One handle fits all of them." if (s["pair"] or s["sizes"]) else ""))
    elif len(threads) == 1:
        made.notes.append(f"The handle screws into the back (an M{threads[0][0]:g} thread, loosened by your printer's fit). It prints "
                          "beside the rest, knob down." + (" One handle fits all of them." if (s["pair"] or s["sizes"]) else ""))
    elif threads:
        made.notes.append(f"{len(threads)} handles screw into the backs ("
                          + ", ".join(f"M{t_[0]:g}" for t_ in threads) + " threads, the smaller sizes having smaller ones), loosened by your "
                          "printer's fit. They print beside the rest, knob down.")
    made.view = 0.2                                           # pictured nearly from above, so the drawing can be seen
    # --- what to say
    T = s["thick"] if s["thick"] > 0 else m["thick"]
    what = {"cutter": "The piece", "imprint": "The piece", "stamp": "The stamp", "set": "The piece"}[kind]
    if len(came_out) == 1:
        _, w0, h0, w, h = came_out[0]
        made.notes.insert(0, f"{what} comes out {w0:.0f} x {h0:.0f} mm" + (
            f" after firing: the cutter is {(grow - 1) * 100:.0f}% bigger ({w:.0f} x {h:.0f} mm) to allow for {s['shrink']:g}% shrinkage."
            if grow > 1 else "."))
    else:
        made.notes.insert(0, "Three sizes: " + ", ".join(f"{lab} {w0:.0f} x {h0:.0f} mm" for lab, w0, h0, _, _ in came_out)
                          + (f" after firing (each made {(grow - 1) * 100:.0f}% bigger for {s['shrink']:g}% shrinkage)." if grow > 1 else "."))
    if kind == "set":
        made.notes.append(f"A cutter and a stamp that drops inside it ({SET_GAP:g} mm smaller all round): cut, leave the cutter where it "
                          "is, press the stamp down inside it, then lift the cutter off while the stamp holds the "
                          f"{'dough' if s['material'] == 'cookies' else 'clay'} down.")
    if kind != "cutter" and s["shape"] != "drawing":
        made.notes.append("The words read backwards on the " + ("stamp" if kind in ("set", "stamp") else "cutter")
                          + ", so they come out the right way round on the " + ("cookie." if s["material"] == "cookies" else "clay."))
    if kind == "imprint":
        made.notes.append(f"Made for {m['name'].lower()} rolled out about {T:g} mm thick: press until the back touches, and the "
                          f"drawing goes in about {min(m['press'] * T / m['thick'], T * 0.6):.1f} mm deep.")
    lines = first["lines"]
    if kind != "cutter" and not lines.is_empty():
        if s["shape"] != "drawing":
            pass
        elif first["thin_share"] > 0.02 and s["fix_thin"]:
            made.notes.append(f"Thin details check: about {first['thin_share'] * 100:.0f}% of the lines were thinner than {m['line']:g} mm, "
                              "so they were redrawn that wide to print and press cleanly.")
        elif first["thin_share"] > 0.02:
            made.warnings.append(f"Thin details check: about {first['thin_share'] * 100:.0f}% of the lines are thinner than {m['line']:g} mm "
                                 "and may not print or press cleanly. Tick \"Thicken lines that are too thin\" to fix them.")
        else:
            made.notes.append("Thin details check: every line is wide enough to print.")
        if first["joined"]:
            made.warnings.append("Thin details check: at this size the drawing's lines run into each other. A bigger size, or a "
                                 "simpler drawing, keeps them apart.")
        if first["specks"]:
            made.notes.append(f"{first['specks']} tiny dot{'s' if first['specks'] != 1 else ''} too small to press {'were' if first['specks'] != 1 else 'was'} left out.")
        made.notes.append("The lines' tops are rounded off, so the dough or clay lets go of them cleanly.")
    outline = first["outline"]
    narrow = 4.0 if s["material"] == "cookies" else 2.0     # (tails and necks thinner than this tear or stick, in the videos)
    lost = outline.area() - outline.offset(-narrow / 2, ROUND).offset(narrow / 2, ROUND).area()
    if lost > outline.area() * 0.02:
        made.warnings.append(f"Parts of the shape are narrower than {narrow:g} mm, where {m['name'].lower()} can tear or stick. "
                             "A bigger size or a simpler outline helps.")
    if s["edge_slot"] != s["slot"]:
        made.notes.append("The second colour is only for looks, and it starts at one height: print it all in one colour if you like, "
                          "or swap filament when the back is done.")
    made.notes.append("Print it with the flat back on the bed and the cutting edge up, no supports."
                      + (" For food, use a filament sold as food-safe, wash it by hand in lukewarm water before use, don't soak it, "
                         "and keep it out of the dishwasher and away from heat." if s["material"] == "cookies" else ""))
    return made


# (written out here: the gift shapes can't be read while the app is still loading)
WORD_SHAPE_NAMES = {"heart": "Heart", "star": "Star", "bauble": "Bauble", "scalloped": "Scalloped circle", "tree": "Christmas tree",
                    "stocking": "Stocking", "mitten": "Mitten", "bell": "Bell", "house": "House", "gingerbread": "Gingerbread person",
                    "snowman": "Snowman", "present": "Present", "reindeer": "Reindeer", "angel": "Angel", "santa_hat": "Santa hat"}
SHAPE_CHOICES = {**SHAPES, **{k: f"{WORD_SHAPE_NAMES[k]} with words" for k in WORD_SHAPES}}

TEMPLATES = {
    "drawn_cutter": {
        "title": "Cutter from a drawing", "group": GROUP, "outputs": ["3d"], "build": drawn_cutter, "needs_folder": True,
        "about": "Turn a black line drawing into a cutter for cookies, modelling clay or ceramics, with a stamp that drops inside "
                 "it to press the drawing in. Or a banner, plaque, heart, star or other shape with your words, or a round with a name "
                 "and words round the edge. With a screw-in or push-in handle.",
        "fields": [CHOICE("shape", "Shape", "drawing", SHAPE_CHOICES),
                   when(F("picture", "Drawing (black lines on white)", "picture", "sample:bear"), shape=["drawing"]),
                   when(F("words", "Words round the edge", "text", "WE WISH YOU A MERRY CHRISTMAS"), shape=["round"]),
                   when(F("name", "Name or words in the middle", "text", "THE SMITHS"), shape=["round", "banner", "plaque"] + WORD_SHAPES),
                   when(F("font", "Font", "font", "Luckiest Guy"), shape=["round", "banner", "plaque"] + WORD_SHAPES),
                   CHOICE("material", "What you're cutting", "cookies", {"cookies": "Cookies (dough about 6 mm)", "clay": "Modelling clay (about 2 mm)",
                                                                      "ceramics": "Ceramics (clay about 4 mm)"}),
                   CHOICE("make", "Make", "set", {"set": "A cutter and a stamp that drops inside it", "imprint": "A cutter that presses the drawing in too",
                                                 "cutter": "A cutter (outline only)", "stamp": "A stamp (the drawing only)"}),
                   MM("size", "Size of the piece (longest side)", 70, 15, 200),
                   when(F("shrink", "How much your clay shrinks when fired (%)", "number", 12, min=0, max=25, step=0.5), material=["ceramics"]),
                   MM("thick", "Dough or clay thickness (0 = the usual)", 0, 0, 15, step=0.5),
                   CHECK("sizes", "Three sizes (small, medium and large)", False),
                   CHECK("pair", "A mirrored pair (a left and a right, for earrings)", False),
                   when(CHECK("hole", "A hole for hanging (pendants, earrings, ornaments)", False), make=["imprint", "cutter", "stamp"]),
                   when(MM("hole_mm", "Hanging hole", 2.5, 1.5, 6, step=0.5), hole=[True]),
                   when(CHECK("handle", "A handle for the back (most people just press the flat back)", False), make=["set", "imprint", "stamp"]),
                   when(CHOICE("handle_kind", "The handle", "screw", {"screw": "Screws in (a thread)", "push": "Pushes in (a square peg)"}), handle=[True]),
                   when(CHECK("fix_thin", "Thicken lines that are too thin to print", True), make=["set", "imprint", "stamp"]),
                   SLOT("slot", "Back colour", 2), SLOT("edge_slot", "Cutting edge and lines colour", 1),
                   when(SLOT("handle_slot", "Handle colour", 2), make=["set", "imprint", "stamp"])]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
