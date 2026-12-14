"""Ball lamp: a design or photo that glows through a basketball, a soccer ball or a football, on a base with a light in it.

The ball is one thin hollow shell in white filament. Everything you see when the light is on is made by how thick the
wall is (a lithophane): where the design is light the wall is thin and glows, where it is dark the wall is thick. The
ball's own details are made the same way: seams and laces are thicker, so they show as dark lines; a soccer ball's
five-sided panels are a little thicker, so they show as darker panels; a football's end bands are thinner, so they
show bright. The design covers the whole front of the ball, or wraps all the way round a round ball. Words on the back
(a name and number) glow the same way, and the base can carry words round its side.

A round ball is open underneath and stands on the base. A football lies on the base with an opening underneath; it
prints standing on its end, which needs no supports. The base holds an LED puck light inside it.

Everything is worked out on this computer; the design is never sent anywhere.
"""
from __future__ import annotations

import io
import math

import manifold3d
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from . import makers
from .makers import CHECK, CHOICE, CS, MM, SLOT, F, Made, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Pictures and photos"
BALLS = {"basketball": "Basketball", "soccer": "Soccer ball", "football": "Football (American, oval)", "plain": "Plain ball"}
CUT = 0.72            # a round ball's flat open bottom is this share of the way down from its middle: the side there leans
                      # 46 degrees, which prints without supports
LONG = 1.62           # a football is this many times longer than it is wide
FINE, MID, COARSE = 0.45, 0.8, 1.3      # how far apart the surface's points are (mm): where the design is, where only
                                        # seams are, and where nothing is
SEAM_DARK, GROOVE, PANEL_DARK, BAND_BRIGHT, THINNEST = 1.1, 0.35, 0.45, 0.7, 0.6     # how much thicker or thinner the details are (mm)
SEAM_BRIGHT = 0.5           # a football's seams are this much thinner inside (with the groove outside): thin bright lines
LACES, LACE_SPAN, LACE_UP = 8, 0.42, 2.0                # a football's laces: how many, over what share of its half-length, how proud (mm)


# ----------------------------------------------------------------------------
# The ball's shape and details, all as you see it on its base: x to the right, z up, and the front facing -y
# ----------------------------------------------------------------------------
def reach(kind, a, b, dirs):
    """How far the surface is from the middle along each direction. A round ball has radius b. A football lies along
    x: half-length a, half-width b, pointed at both ends."""
    if kind != "football":
        return np.full(dirs.shape[:-1], float(b))
    along = np.abs(dirs[..., 0])
    across = np.hypot(dirs[..., 1], dirs[..., 2])
    lo, hi = np.zeros(along.shape), np.full(along.shape, float(a))
    for _ in range(40):                                       # halve the gap until the surface is found
        mid = (lo + hi) / 2
        x = np.minimum(mid * along, a * 0.999999)
        outside = mid * across > b * np.cos(math.pi * x / (2 * a)) ** 0.85
        hi = np.where(outside, mid, hi)
        lo = np.where(outside, lo, mid)
    return (lo + hi) / 2


def girth_at(a, b, x):
    """A football's half-width at `x` along its length."""
    return b * np.cos(math.pi * np.minimum(np.abs(x), a * 0.999999) / (2 * a)) ** 0.85


def _soccer_planes():
    """A soccer ball's 32 flat panels as the directions they face and how far out each lies: 12 five-sided ones first."""
    phi = (1 + math.sqrt(5)) / 2
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            pts += [(0, sx, sy * phi), (sx, sy * phi, 0), (sy * phi, 0, sx)]
    five = np.array(pts, dtype=float)
    five /= np.linalg.norm(five[0])
    edge = min(np.linalg.norm(five[0] - p) for p in five[1:])
    six = []
    for i in range(12):
        for j in range(i + 1, 12):
            for k in range(j + 1, 12):
                if max(np.linalg.norm(five[i] - five[j]), np.linalg.norm(five[j] - five[k]), np.linalg.norm(five[i] - five[k])) < edge * 1.01:
                    c = five[i] + five[j] + five[k]
                    six.append(c / np.linalg.norm(c))
    normals = np.vstack([five, np.array(six)])
    out = np.concatenate([np.full(12, 2.327), np.full(20, 2.267)])      # a soccer ball's panels, for edges 1 long
    # turned so a six-sided panel faces the front, with a five-sided one straight above it: the middle of the design
    # then sits on a light panel, with the darker five-sided ones in a ring round it
    front = normals[12]
    above = five[int(np.argmax(five @ front))]
    up = above - front * float(above @ front)
    up /= np.linalg.norm(up)
    right = np.cross(up, front)
    turn = np.stack([right, -front, up], axis=1)              # what x (right), y (back) and z (up) are on the ball's own pattern
    return normals @ turn, out


def details(kind, a, b, points, seam_w, soft=0.0):
    """The ball's own details at points on its surface, each from 0 (none) to 1 (full): seams, a soccer ball's
    five-sided panels, and a football's end bands. Seams are `seam_w` mm wide and fade at their edges; with `soft`,
    they fade over that many mm more (the ridge inside the ball then slopes gently enough to print)."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]

    def line(dist):                                           # 1 along the line, fading to 0 at its edges
        return np.clip((seam_w * 0.625 + soft * 0.5 - np.abs(dist)) / (seam_w * 0.25 + soft), 0, 1)
    seam = np.zeros(x.shape)
    panel = np.zeros(x.shape)
    band = np.zeros(x.shape)
    if kind == "basketball":                                  # down the middle, round the middle, and a curve either side
        side = np.abs(x) - (0.5 + 0.34 * (z / b) ** 2) * b
        seam = np.maximum.reduce([line(x), line(z), line(side)])
    elif kind == "soccer":
        d = points / (np.linalg.norm(points, axis=-1, keepdims=True) + 1e-12)
        normals, out = _soccer_planes()
        score = (d @ normals.T) / out                         # the panel a point is on is the one its ray reaches first
        first = np.argmax(score, axis=-1)
        best = np.take_along_axis(score, first[..., None], axis=-1)[..., 0]
        np.put_along_axis(score, first[..., None], -np.inf, axis=-1)
        second = np.argmax(score, axis=-1)
        gap = best - np.take_along_axis(score, second[..., None], axis=-1)[..., 0]
        between = normals[first] / out[first][..., None] - normals[second] / out[second][..., None]
        dist = b * gap / (np.linalg.norm(between, axis=-1) + 1e-12)        # how far the point is from the panel's edge (mm)
        seam = line(dist)
        panel = (first < 12) * np.clip(dist / (seam_w * 0.6), 0, 1)
    elif kind == "football":                                  # a seam along the top and the bottom, one along the back, a band near each end
        seam = np.maximum(line(y), np.where(y > 0, line(z), 0.0))
        half = max(2.2, a * 0.035)
        band = np.clip((half + 1.2 - np.abs(np.abs(x) - a * 0.6)) / 2.4, 0, 1)         # easing in gently, so the step inside prints
        seam = seam * (1 - band)
    return seam, panel, band


def design_window(kind, a, b):
    """The design's oval on the front: its half-width, its half-height and how far above the ball's middle its middle
    is (mm). It covers nearly all of the front you can see."""
    if kind == "football":
        return 0.55 * a, 0.72 * b, 0.0                        # between the bands near its ends
    return 0.88 * b, 0.78 * b, 0.14 * b


def _grey(src, contrast):
    """A picture (a file, or a picture already open) as grey, its contrast set."""
    im = src if isinstance(src, Image.Image) else ImageOps.exif_transpose(Image.open(src))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return ImageEnhance.Contrast(im.convert("L")).enhance(contrast / 100.0)


def words_picture(text, font, px_mm=6.0):
    """Words as a picture: black letters on white, a little room round them."""
    from . import text2d
    cs = text2d.text_shape(text, font, 20.0)
    if cs.is_empty():
        return None
    b = cs.bounds()
    pad = 0.08 * max(b[2] - b[0], b[3] - b[1])
    xs = np.arange(b[0] - pad, b[2] + pad, 1.0 / px_mm)
    ys = np.arange(b[1] - pad, b[3] + pad, 1.0 / px_mm)
    inside = makers._raster(cs, xs, ys)[::-1]               # (rows go down the page)
    return Image.fromarray(np.where(inside, 0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.8))


def letters_thickness(picture, half_w, half_h, up, thin, wall, back=True):
    """Words on the ball (the back, to start): the letters are thin, so they glow, and the rest stays the plain wall.
    NaN away from the letters."""
    from scipy import ndimage
    grey = np.asarray(picture, dtype=float) / 255.0
    rows, cols = grey.shape
    want = half_w / half_h
    if cols / rows > want:                                   # as big as fits in the oval's box
        hw, hh = half_w, half_w / (cols / rows)
    else:
        hw, hh = half_h * (cols / rows), half_h
    side = 1.0 if back else -1.0

    def thickness(points):
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        u = (-x if back else x) / hw                         # (seen from behind, the ball's right is on your left)
        v = (z - up) / hh
        on = (side * y > 0) & (np.abs(u) < 1.0) & (np.abs(v) < 1.0)
        out = np.full(x.shape, np.nan)
        if not on.any():
            return out
        g = ndimage.map_coordinates(grey, [(1 - v[on]) / 2 * (rows - 1), (u[on] + 1) / 2 * (cols - 1)], order=1, mode="nearest")
        ink = 1.0 - g
        val = np.where(ink > 0.03, wall + (thin - wall) * np.clip(ink * 1.3, 0, 1), np.nan)
        out[on] = val
        return out
    return thickness


def wrap_thickness(src, b, z_lo, z_hi, thin, thick, wall, contrast):
    """A picture wrapped all the way round a round ball, between heights z_lo and z_hi: its middle at the front, its
    left and right edges meeting at the back. Light parts thin, dark parts thick, easing back to the plain wall at the
    top, the bottom and the back seam."""
    from scipy import ndimage
    im = _grey(src, contrast)
    w, h = im.size
    mid_r = b * math.cos(math.asin(min(0.95, max(abs(z_lo), abs(z_hi)) / b)) * 0.5)
    want = 2 * math.pi * max(mid_r, b * 0.8) / (z_hi - z_lo)          # how wide the picture must be for its height
    copies = max(1, int(round(want / (w / h))))               # a picture narrower than that goes round more than once
    if copies > 1:
        row = Image.new("L", (w * copies, h), 255)
        shift = 0 if copies % 2 else w // 2                   # (one copy's middle always at the front)
        for c in range(-1, copies + 1):
            row.paste(im, (c * w + shift, 0))
        im, w = row, w * copies
    if w / h > want:
        nw = int(round(h * want))
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(round(w / want))
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    px = max(256, int(2 * math.pi * b / (FINE * 0.8)))
    im = im.resize((px, max(64, int(px / want))), Image.LANCZOS)
    grey = np.asarray(im, dtype=float) / 255.0
    rows, cols = grey.shape

    def thickness(points):
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        ang = np.arctan2(y, x) + math.pi / 2                 # 0 at the front, growing to the viewer's right
        ang = (ang + math.pi) % (2 * math.pi) - math.pi
        u = ang / math.pi
        v = (z - (z_lo + z_hi) / 2) / ((z_hi - z_lo) / 2)
        on = np.abs(v) < 1.0
        out = np.full(x.shape, np.nan)
        if not on.any():
            return out
        g = ndimage.map_coordinates(grey, [(1 - v[on]) / 2 * (rows - 1), (u[on] + 1) / 2 * (cols - 1)], order=1, mode="nearest")
        tt = thin + (1 - g) * (thick - thin)
        edge = np.minimum((1 - np.abs(v[on])) * (z_hi - z_lo) / 2, (1 - np.abs(u[on])) * math.pi * b)
        ease = np.clip(edge / 3.0, 0, 1)
        ease = ease * ease * (3 - 2 * ease)
        out[on] = wall + (tt - wall) * ease
        return out
    return thickness


def either(*designs):
    """Several designs on one ball: each point takes the first that covers it."""
    designs = [d for d in designs if d is not None]
    if not designs:
        return None
    if len(designs) == 1:
        return designs[0]

    def thickness(points):
        out = designs[0](points)
        for d in designs[1:]:
            out = np.where(np.isnan(out), d(points), out)
        return out
    return thickness


def design_thickness(path, half_w, half_h, up, thin, thick, wall, contrast, whole=False):
    """How thick the wall is at points on the front, following the design: light parts thin (bright when lit), dark
    parts thick. NaN where the design isn't. Towards its edge it eases back to the plain wall. The design fills the
    oval (its edges cropped to fit), or with `whole` it is shown complete, as big as fits inside the oval."""
    from scipy import ndimage
    im = _grey(path, contrast)
    w, h = im.size
    if whole:                                                # the biggest box of the picture's own shape that fits in the oval
        shape = w / h
        box_h = 1.0 / math.hypot(shape / half_w, 1.0 / half_h)
        half_w, half_h = shape * box_h, box_h
    want = half_w / half_h                                   # crop to the shape, from the middle
    if w / h > want:
        nw = int(round(h * want))
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(round(w / want))
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    px = max(64, int(2 * half_w / (FINE * 0.8)))
    im = im.resize((px, max(64, int(px / want))), Image.LANCZOS)
    grey = np.asarray(im, dtype=float) / 255.0
    rows, cols = grey.shape

    def thickness(points):
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        u, v = x / half_w, (z - up) / half_h
        far = np.maximum(np.abs(u), np.abs(v)) if whole else np.hypot(u, v)
        on = (y < 0) & (far < 1.0)
        out = np.full(x.shape, np.nan)
        if not on.any():
            return out
        col = (u[on] + 1) / 2 * (cols - 1)
        row = (1 - v[on]) / 2 * (rows - 1)
        g = ndimage.map_coordinates(grey, [row, col], order=1, mode="nearest")
        t = thin + (1 - g) * (thick - thin)
        ease = np.clip((1 - far[on]) * min(half_w, half_h) / 3.0, 0, 1)        # back to the plain wall over the last 3 mm
        ease = ease * ease * (3 - 2 * ease)
        out[on] = wall + (t - wall) * ease
        return out
    return thickness


def wall_parts(kind, a, b, points, wall, design, marks, seam_w):
    """How the wall is built up at points on the ball's plain surface: how far the outside stands out from it (the
    design's relief, less a shallow groove along each seam) and how far the inside comes in from the plain wall (so
    seams and panels are thicker and a football's bands thinner). Their sum, with `wall`, is the wall's thickness."""
    out_add = np.zeros(points.shape[:-1])
    on_design = np.zeros(points.shape[:-1], dtype=bool)
    if design is not None:
        t = design(points)
        on_design = ~np.isnan(t)
        out_add = np.where(np.isnan(t), 0.0, np.nan_to_num(t, nan=wall) - wall)
    in_add = np.zeros(points.shape[:-1])
    if marks and kind != "plain":
        seam, panel, band = details(kind, a, b, points, seam_w)
        ridge, _, _ = details(kind, a, b, points, seam_w, soft=1.4)
        if kind == "football":                                # (as in the reel: thin bright grooves, and none across the picture)
            seam, ridge = np.where(on_design, 0.0, seam), np.where(on_design, 0.0, ridge)
            out_add = out_add - GROOVE * seam
            in_add = -SEAM_BRIGHT * ridge - BAND_BRIGHT * band
        else:
            out_add = out_add - GROOVE * seam
            in_add = (SEAM_DARK + GROOVE) * ridge + PANEL_DARK * panel - BAND_BRIGHT * band
    in_add = np.maximum(in_add, THINNEST - wall - out_add)    # never thinner than will print
    return out_add, in_add


# ----------------------------------------------------------------------------
# The shell, as it prints
# ----------------------------------------------------------------------------
def _dirs(psi, theta):
    s = np.sin(theta)
    return np.stack([s * np.cos(psi), s * np.sin(psi), np.cos(theta)], axis=-1)


def _spread(parts, around=False):
    """Join runs of evenly spaced positions: parts is [(start, stop, how many steps)], each run starting where the
    last stopped."""
    out = []
    for start, stop, n in parts:
        n = max(1, int(math.ceil(n)))
        out.append(start + (stop - start) * np.arange(n) / n)
    out = np.concatenate(out)
    return out if around else np.append(out, parts[-1][1])


def as_seen(kind, pts):
    """Points as the ball prints, turned to how it sits on its base. A round ball prints as it sits. A football
    prints standing on end and lies down on the base: its length (up, as printed) runs from right to left."""
    if kind != "football":
        return pts
    return np.stack([-pts[..., 2], pts[..., 1], pts[..., 0]], axis=-1)


def tip_cut(a, b):
    """How far below a football's middle (as it prints, standing on end) its bottom tip is cut flat: where it is 14 mm across."""
    return -(2 * a / math.pi) * math.acos(min(1.0, (7.0 / b) ** (1 / 0.85)))


def shell(kind, a, b, wall, design=None, marks=True, seam_w=2.0, all_round=False):
    """The ball as a thin hollow shell, the way it prints: a round ball flat and open underneath; a football standing
    on end with its bottom tip cut flat. Returns (solid, the height of its flat bottom below its middle)."""
    z_cut = tip_cut(a, b) if kind == "football" else -CUT * b

    def plain(d, shrink):
        return reach(kind, a - shrink, b - shrink, as_seen(kind, d))

    def to_cut(psi, shrink):
        """For each column, how far down from the top its surface meets the flat bottom."""
        lo, hi = np.full(psi.shape, math.pi / 2), np.full(psi.shape, math.pi)
        for _ in range(40):
            mid = (lo + hi) / 2
            d = _dirs(psi, mid)
            below = plain(d, shrink) * d[..., 2] < z_cut
            hi = np.where(below, mid, hi)
            lo = np.where(below, lo, mid)
        return (lo + hi) / 2
    # columns round the ball: close together across the front (-90 degrees), where the design is; further apart behind
    girth = 2 * math.pi * b
    front = -math.pi / 2
    back_gap = MID if (marks and kind != "plain") else COARSE
    if design is not None and all_round:
        psi = _spread([(0.0, 2 * math.pi, girth / FINE)], around=True)
    elif design is not None:
        half = math.radians(68)
        psi = _spread([(front - half, front + half, 2 * half / (2 * math.pi) * girth / FINE),
                       (front + half, front - half + 2 * math.pi, (1 - 2 * half / (2 * math.pi)) * girth / back_gap)], around=True)
    else:
        psi = _spread([(0.0, 2 * math.pi, girth / back_gap)], around=True)
    nx = len(psi)
    arc = (a - z_cut) * 1.1 if kind == "football" else math.radians(90 + math.degrees(math.asin(CUT))) * b
    if design is not None:                                    # rows: close together down the design's height
        t0, t1 = (0.05, 0.96) if kind == "football" else (0.14, 0.99)
        rows_out = _spread([(0.0, t0, t0 * arc / COARSE), (t0, t1, (t1 - t0) * arc / FINE), (t1, 1.0, max(2, (1 - t1) * arc / COARSE))])[1:]
    else:
        rows_out = _spread([(0.0, 1.0, arc / back_gap)])[1:]
    rows_in = _spread([(0.0, 1.0, arc / back_gap)])[1:]

    def sheet(rows, shrink, outside):
        cut = to_cut(psi, shrink)
        theta = rows[:, None] * cut[None, :]
        d = _dirs(psi[None, :], theta)
        r = plain(d, shrink)
        # the wall's details are worked out on the ball's plain outside surface, straight out from each point
        on_ball = as_seen(kind, d) * plain(d, 0.0)[..., None]
        out_add, in_add = wall_parts(kind, a, b, on_ball, wall, design, marks, seam_w)
        r = r + out_add if outside else r - in_add
        pts = d * r[..., None]
        level = (rows >= 0.999)[:, None] | (pts[..., 2] < z_cut)
        pts[..., 2] = np.where(level, z_cut, pts[..., 2])     # the last row lies exactly on the flat bottom
        top = np.array([[0.0, 0.0, float(plain(np.array([0.0, 0.0, 1.0]), shrink))]])
        return np.vstack([top, pts.reshape(-1, 3)]), len(rows)
    outer, n_out = sheet(rows_out, 0.0, True)
    inner, n_in = sheet(rows_in, wall, False)
    faces = []

    def skin(first, n_rows, outward):
        """The faces of one sheet: a fan round the top point, then bands between each row and the next."""
        i = np.arange(nx)
        j = (i + 1) % nx
        ring = first + 1
        fan = np.column_stack([np.full(nx, first), ring + i, ring + j])
        faces.append(fan if outward else fan[:, ::-1])
        for k in range(n_rows - 1):
            p, q = ring + k * nx, ring + (k + 1) * nx
            band = np.vstack([np.column_stack([p + i, q + i, q + j]), np.column_stack([p + i, q + j, p + j])])
            faces.append(band if outward else band[:, ::-1])
    skin(0, n_out, True)
    off = len(outer)
    skin(off, n_in, False)
    i = np.arange(nx)
    j = (i + 1) % nx
    last_out, last_in = 1 + (n_out - 1) * nx, off + 1 + (n_in - 1) * nx
    faces.append(np.vstack([np.column_stack([last_out + i, last_in + i, last_in + j]), np.column_stack([last_out + i, last_in + j, last_out + j])]))
    verts, faces = np.vstack([outer, inner]), np.vstack(faces)
    solid = M(manifold3d.Mesh64(vert_properties=verts.astype(np.float64), tri_verts=faces.astype(np.uint64)))
    if solid.is_empty() or solid.status() != manifold3d.Error.NoError or solid.volume() < 0:
        solid = M(manifold3d.Mesh64(vert_properties=verts.astype(np.float64), tri_verts=faces[:, ::-1].astype(np.uint64)))
    return solid, z_cut


def football_extras(a, b, light_w, z_cut, marks):
    """What a football needs besides its shell, as it prints (standing on end): the opening for the light in what will
    be its underside, its laces on what will be its top, and a thin foot under its tip to keep it steady while it prints.
    Returns (what to cut away, the laces, the foot)."""
    # the opening: round, with a pointed top so it prints without supports
    r = min(light_w / 2, 0.55 * b)
    drop = CS.circle(r, 96) + makers.poly([(-r * 0.7071, r * 0.7071), (r * 0.7071, r * 0.7071), (0.0, r * 1.4142)])
    hole = drop.extrude(b * 2.0).transform(np.array([[0.0, 0.0, 1.0, -b * 2.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))   # out through the -x side
    laces = M()
    if marks:                                                 # bars across the top seam, each with a sloping underside
        span = a * LACE_SPAN
        bar_w, bar_l = max(1.6, a * 0.022), max(9.0, b * 0.34)
        bars = []
        for k in range(LACES):
            z = -span / 2 + span * k / (LACES - 1)
            side = float(girth_at(a, b, z))
            bar = M.cube((LACE_UP + 2.0, bar_l, bar_w)).translate((side - 2.0, -bar_l / 2, z - bar_w / 2))
            under = M.cube((0.3, bar_l, 0.05)).translate((side - 0.6, -bar_l / 2, z - bar_w / 2 - LACE_UP - 1.0))
            bars.append(M.batch_hull([bar, under]))
        laces = M.batch_boolean(bars, manifold3d.OpType.Add)
    foot = M.cylinder(0.5, 22.0, 22.0, 96).translate((0, 0, z_cut))       # two layers thick, snapped off afterwards
    return hole, laces, foot


# ----------------------------------------------------------------------------
# The base, with the light inside it
# ----------------------------------------------------------------------------
def base_for(kind, a, b, z_cut, light_w, light_h, cable):
    """A round base with a pocket that holds the light. A round ball's open rim sits in a shallow dish in its top; a
    football lies in a hollow shaped to it, its opening over the light. Returns (solid, how high the ball's middle is
    above the bed when it sits on the base)."""
    fit = makers_fit()
    floor = 3.0
    pocket_r = light_w / 2 + 0.6
    if kind == "football":
        sink = max(6.0, 0.16 * b)
        height = floor + light_h + sink
        radius = max(0.6 * a, pocket_r + 4.0)
        solid = makers.soft_extrude(CS.circle(radius, 128), height, 0.0, 1.5)
        grow = fit + 0.3                                      # the football's own shape, a little bigger, to hollow the top with
        zs = np.linspace(-(a + grow), a + grow, 90)
        prof = [(0.0, float(zs[0]))] + [(float(girth_at(a + grow, b + grow, z)), float(z)) for z in zs[1:-1]] + [(0.0, float(zs[-1]))]
        ball = M.revolve(makers.poly(prof), 96).rotate((0, 90, 0))
        middle = height - sink + b
        solid = solid - ball.translate((0, 0, middle))
    else:
        rim_out = math.sqrt(max(b * b - z_cut * z_cut, 1.0))
        dish = 1.5
        height = floor + light_h + dish
        radius = max(rim_out + 8.0, pocket_r + 4.0)
        solid = makers.soft_extrude(CS.circle(radius, 128), height, 0.0, 1.5)
        # (the dish widens upwards the way the ball's side leans, so the ball's rim reaches its floor)
        lean = -z_cut / rim_out
        solid = solid - M.cylinder(dish + 0.01, rim_out + fit + 0.3, rim_out + fit + 0.3 + dish * lean + 0.3, 128).translate((0, 0, height - dish))
        middle = height - dish - z_cut
    solid = solid - M.cylinder(height, pocket_r, pocket_r, 96).translate((0, 0, floor))
    if cable:                                                 # a way out at the back for a lead, or a finger to lift the light
        solid = solid - M.cube((10.0, radius + 1.0, height), True).translate((0, (radius + 1.0) / 2, floor + height / 2))
    return solid, middle


def base_words(text, font, radius, height):
    """Words standing 0.8 mm proud round the front of the base's side, each letter turned to face out."""
    from . import text2d
    letter = min(0.42 * height, 12.0)
    k = letter / text2d._cap_height(text2d._open(font))
    glyphs = text2d._shaped(font, text, k)
    if not glyphs:
        return M()
    total = glyphs[-1][1] + glyphs[-1][2]
    if total / radius > math.radians(100):                    # across the front, not round the sides
        return base_words(text, font, radius, height * math.radians(100) / (total / radius) * 0.98)
    pieces = []
    for g, x0, adv, _ in glyphs:
        if g.is_empty():
            continue
        mid = x0 + adv / 2
        gb = g.bounds()
        piece = g.translate((-mid, -(letter / 2))).extrude(1.2).rotate((90, 0, 0))
        piece = piece.translate((0, -(radius - 0.4), height * 0.5))
        pieces.append(piece.rotate((0, 0, math.degrees((mid - total / 2) / radius))))
        del gb
    return M.batch_boolean(pieces, manifold3d.OpType.Add) if pieces else M()


def makers_fit():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


# ----------------------------------------------------------------------------
# Toppers: something for a round ball to wear (group D, 4 December 2026)
# ----------------------------------------------------------------------------
TOPPERS = {"none": "Nothing", "crown": "A crown", "cap": "A cap", "ears": "Bunny ears", "bow": "A bow", "party": "A party hat"}
SEAT = 0.36            # every topper stands on a flat ring whose inside edge (this share of the ball's radius) rests on the ball
RIM_H, RIM_W = 3.0, 2.0  # a low rim on top of the ball, inside that ring, so the topper can't slide or tip off (mm, never scaled)
LIP = RIM_H + 1.0      # the topper's inside is straight up this far before it slopes in, to clear the rim
SEG = 160


def seat_of(b):
    """(the seat ring's inside radius, how far above the ball's middle that ring rests). The ring rests on the ball like a
    ring on an orange: it finds the middle by itself and can't slide off sideways."""
    r = SEAT * b
    return r, math.sqrt(b * b - r * r)


def ball_rim(b, fit):
    """The low rim on top of a round ball that a topper's ring drops over (with the printer's fit and a little more, so
    it lifts off easily). Hidden under the topper. As the ball is made: its middle at the origin."""
    r, rest = seat_of(b)
    ro = r - (fit + 0.25)
    ri = ro - RIM_W
    bottom = math.sqrt(b * b - ri * ri) - 0.8                # down into the wall, so it is one with the ball
    top = math.sqrt(b * b - ro * ro) + RIM_H
    return _ring(ri, ro, top - bottom).translate((0, 0, bottom)) if ri > 2.0 else M()


def _ring(r_in, r_out, h):
    return M.cylinder(h, r_out, r_out, SEG) - M.cylinder(h + 2.0, r_in, r_in, SEG).translate((0, 0, -1.0))


def _clear_the_ball(solid, r, r_out=None):
    """Make a topper printable and fit the ball: nothing below its flat ring; inside the ring, straight up past the
    ball's rim and then a cone sloping at 45 degrees, clearing the top of the ball (the steepest a ceiling can be printed without supports); and with r_out, anything
    hanging outside the ring is cut back at 45 degrees too (so ears and a bow stand on the ring, not in the air)."""
    keep = solid ^ M.cube((1000.0, 1000.0, 1000.0)).translate((-500.0, -500.0, 0.0))
    hollow = M.cylinder(LIP + 0.02, r, r, SEG).translate((0, 0, -0.02)) + M.cylinder(r + 0.5, r + 0.5, 0.0, SEG).translate((0, 0, LIP - 0.5))
    keep = keep - hollow                                     # (one cut: two that only touched left a skin between them)
    if r_out is not None:                                    # outside the ring: only what stands above a 45-degree slope
        tall = 400.0
        allowed = M.cylinder(tall, r_out, r_out + tall, SEG)
        keep = keep ^ allowed
    return keep


def _round2d(cs, r):
    return cs.offset(-r, ROUND, circular_segments=48).offset(r, ROUND, circular_segments=48)


def _wrap(cs2d, r_in, t):
    """A flat outline (x along the ring, y up) bent round into a band `t` thick whose inside is r_in from the middle."""
    solid = cs2d.extrude(t).refine_to_length(1.5)

    def bend(v):
        ang = v[:, 0] / (r_in + t / 2)
        rad = r_in + v[:, 2]
        return np.column_stack([rad * np.sin(ang), -rad * np.cos(ang), v[:, 1]])
    return solid.warp_batch(bend)


def _flat_part(cs2d, thick, x=0.0, y=0.0, lean=0.0, turn=0.0):
    """A flat outline (x across, y up) stood up facing the front, `thick` mm deep, leaned out `lean` degrees."""
    part = cs2d.extrude(thick).translate((0, 0, -thick / 2)).rotate((90, 0, 0))
    if lean:
        part = part.rotate((0, lean, 0))
    return part.rotate((0, 0, turn)).translate((x, y, 0))


def _bow_sizes(b):
    """(knot half-width, loop height, half the bow's width, its thickness, the tab's width and height)."""
    k = max(3.5, 0.09 * b)
    return k, 0.42 * b, 0.62 * b, max(3.0, 0.06 * b), 1.6 * k, max(5.0, 0.1 * b)


def _bow_socket(b, t, fit):
    """The block on the front of a bow topper's ring with a slot the bow's tab pushes into (the printer's fit all round):
    (its width, depth, height, the slot as a solid to cut). The block's inside face is on the ring's inside edge."""
    r, _ = seat_of(b)
    _, _, _, pt, tab_w, tab_h = _bow_sizes(b)
    bw, bd = tab_w + 2 * fit + 4.8, pt + 2 * fit + 4.8
    bh = tab_h + 1.6
    slot = M.cube((tab_w + 2 * fit, pt + 2 * fit, tab_h + 1.0)).translate((-(tab_w / 2 + fit), -(r + bd / 2) - (pt / 2 + fit), bh - tab_h))
    return bw, bd, bh, slot


def bow_piece(b):
    """The bow, flat as it prints (outline in x and y, `thickness` up in z): two loops with openings, a knot standing
    1 mm proud in the second colour, two tails, and a tab at the bottom that pushes into the ring's socket.
    Returns (bow, knot, the knot's centre height on the bow)."""
    k, H, W, pt, tab_w, tab_h = _bow_sizes(b)
    cy = tab_h + 1.5 + 0.62 * H
    loops = CS()
    for side in (-1, 1):
        loop = CS.batch_hull([CS.circle(0.5 * H, 96).translate((side * (W - 0.5 * H), cy + 0.08 * H)), CS.circle(0.22 * H, 48).translate((side * k * 0.6, cy))])
        hole = loop.offset(-max(2.4, 0.11 * b), ROUND, circular_segments=48) - CS.square((2 * k * 1.8, 4 * H)).translate((-k * 1.8, -H))
        loops = loops + (loop - hole)
    tails = CS()
    for side in (-1, 1):
        x0, x1, low = side * k * 0.4, side * W * 0.42, tab_h + 1.5
        tail = makers.poly([(x0 - side * k * 0.4, cy - k * 0.6), (x0 + side * k * 1.2, cy - k * 0.6), (x1 + side * k * 0.9, low),
                            (x1, low + k * 0.9), (x1 - side * k * 0.9, low)])
        tails = tails + tail
    knot = _round2d(CS.square((2 * k, 2.3 * k), True).translate((0, cy)), k * 0.4)
    tab = CS.square((tab_w, cy)).translate((-tab_w / 2, 0.0))
    flat = _round2d(loops + tails, 0.8) + knot + tab
    bow = makers.soft_extrude(flat, pt, 0.0, 0.6)
    top = makers.soft_letters(knot.offset(-0.4, ROUND), 1.0, pt)
    return bow, top, cy


def _bow_standing(bow, knot, b):
    """The flat bow stood up in its socket, as it is used: its front (where the knot stands proud) facing the front."""
    r, _ = seat_of(b)
    _, _, _, pt, _, tab_h = _bow_sizes(b)
    t = max(3.0, 0.06 * b)
    _, bd, bh, _ = _bow_socket(b, t, 0.15)
    move = (0.0, -(r + bd / 2) + pt / 2, bh - tab_h)
    return bow.rotate((90, 0, 0)).translate(move), knot.rotate((90, 0, 0)).translate(move)


def topper_pieces(kind, b, fit):
    """A topper, both as it is used (on the ball) and as it prints: (used main, used details, printed main, printed details).
    Every topper prints as it is used, except the bow, which prints flat and pushes into its socket."""
    main, accent = topper_parts(kind, b)
    if kind != "bow":
        return main, accent, main, accent
    t = max(3.0, 0.06 * b)
    _, _, _, slot = _bow_socket(b, t, fit)
    main = main - slot
    bow, knot, _ = bow_piece(b)
    up, up_knot = _bow_standing(bow, knot, b)
    away = makers.size_of(main.project())[0] / 2 + makers.size_of(bow.project())[1] / 2 + 6
    flat_bow = bow.rotate((0, 0, 90))
    fb = flat_bow.bounding_box()
    shift = (away - (fb[0] + fb[3]) / 2 + 0.0, -(fb[1] + fb[4]) / 2, 0.0)
    return main + up, up_knot, main + flat_bow.translate(shift), knot.rotate((0, 0, 90)).translate(shift)


def topper_parts(kind, b):
    """A topper for a round ball of radius b, standing on its flat ring at z = 0, the ball's top below it.
    Returns (the main part, the details in a second colour); either may be empty."""
    r, _ = seat_of(b)
    t = max(3.0, 0.06 * b)                                   # walls: 3 mm at least, whatever the size
    r_out = r + t
    accent = M()
    if kind == "crown":
        n, rise, low = 6, 0.5 * b, 0.2 * b
        length = 2 * math.pi * (r + t / 2)
        step = length / n
        pts = [(0.0, 0.0), (length, 0.0)]
        top = [(length, low)]
        for k in range(n, 0, -1):                          # points with round tips, valleys between
            top += [((k - 0.5) * step, rise), ((k - 1) * step, low)]
        outline = makers.poly(pts + top)
        soft = max(2.5, 0.045 * b)
        outline = outline.offset(-soft, ROUND, circular_segments=32).offset(soft, ROUND, circular_segments=32)    # soft tips
        band = _wrap(outline.translate((-length / 2, 0)), r, t)
        jewels = []
        jr = max(2.0, 0.055 * b)
        for k in range(n):                                  # a round jewel under each point
            ang = 2 * math.pi * (k + 0.5) / n - math.pi
            j = M.cylinder(r_out + 2.0, jr, jr, 48).rotate((90, 0, 0)).translate((0, 0, low * 0.5)).rotate((0, 0, math.degrees(ang)))
            jewels.append(j)
        gems = M.batch_boolean(jewels, manifold3d.OpType.Add)
        main, accent = band - gems, band ^ gems
    elif kind == "party":
        H = 2.6 * r_out
        outer = M.cylinder(H, r_out, 0.0, SEG)
        inner = M.cylinder(H * r / r_out, r, 0.0, SEG).translate((0, 0, -0.01))
        hat = outer - inner
        stripes = M.batch_boolean([M.cube((400.0, 400.0, H * 0.12)).translate((-200.0, -200.0, H * f)) for f in (0.14, 0.42)],
                                  manifold3d.OpType.Add)
        rp = max(4.0, 0.15 * b)
        c = H + rp * 0.55
        pom = M.batch_hull([M.sphere(rp, 64).translate((0, 0, c)), M.sphere(0.3, 8).translate((0, 0, c - rp * 1.42))])
        hat = hat - pom
        main, accent = hat - stripes, (hat ^ stripes) + pom
    elif kind == "cap":
        dome = M.sphere(r_out, SEG).scale((1.0, 1.0, (r + LIP + t) / r_out)) ^ M.cube((1000.0, 1000.0, 1000.0)).translate((-500.0, -500.0, 0.0))
        brim_cs = (CS.circle(1.0, 96).scale((r_out * 0.95, r_out * 0.95)).translate((0, -r_out * 0.62))) - CS.circle(r_out - 0.5, SEG)
        brim = brim_cs.extrude(3.0)
        bump = M.cylinder(3.0, max(3.0, 0.06 * b), max(3.0, 0.06 * b), 48).translate((0, 0, r + LIP + t - 1.2))
        main, accent = dome - bump, brim + bump
    elif kind == "ears":
        band = _ring(r, r_out, max(3.0, 0.09 * b))
        ew, eh = 0.38 * b, 0.95 * b
        ear = makers.poly([(-ew * 0.32, 0.0), (ew * 0.32, 0.0), (ew * 0.5, eh * 0.45), (ew * 0.36, eh * 0.85), (0.0, eh),
                           (-ew * 0.36, eh * 0.85), (-ew * 0.5, eh * 0.45)])
        ear = _round2d(ear, ew * 0.3)
        inner = _round2d(makers.poly([(-ew * 0.16, eh * 0.2), (ew * 0.16, eh * 0.2), (ew * 0.28, eh * 0.5), (ew * 0.18, eh * 0.8),
                                      (0.0, eh * 0.9), (-ew * 0.18, eh * 0.8), (-ew * 0.28, eh * 0.5)]), ew * 0.12)
        main, accent = band, M()
        for side in (-1, 1):
            x = side * (r + t / 2)
            et = max(5.0, 0.1 * b)                            # chunky ears, not cardboard
            whole = _flat_part(ear, et, x, 0.0, side * 12.0)
            pink = _flat_part(inner, et, x, 0.0, side * 12.0)
            main = main + (whole - pink)
            accent = accent + (pink ^ whole)
    elif kind == "bow":                                       # the ring with a socket at the front; the bow itself plugs in
        bw_, bd_, bh_, _ = _bow_socket(b, t, 0.15)
        main = _ring(r, r_out, max(3.0, 0.07 * b)) + M.cube((bw_, bd_, bh_)).translate((-bw_ / 2, -(r + bd_), 0.0))
    else:
        return M(), M()
    outer_cut = r_out if kind == "ears" else None
    main = _clear_the_ball(main, r, outer_cut)
    accent = _clear_the_ball(accent, r, outer_cut) if not accent.is_empty() else accent
    if not accent.is_empty():
        main = main - accent

    def no_crumbs(part):
        if part.is_empty():
            return part
        bits = [q for q in part.decompose() if q.volume() > 1.0]
        return M.compose(bits) if bits else M()
    return no_crumbs(main), no_crumbs(accent)


# ----------------------------------------------------------------------------
# A picture of how it looks with the light on
# ----------------------------------------------------------------------------
GLOW = np.array([[0.0, 34, 14, 4], [0.12, 120, 58, 14], [0.35, 232, 142, 52], [0.65, 255, 204, 124], [1.0, 255, 246, 220]])


def lit_picture(kind, a, b, wall, design, marks, seam_w, z_cut, size=640, back=False):
    """The front (or the back) of the ball as it looks in the dark with the light on: bright where the wall is thin,
    dark where it is thick. A picture only (see-through round the ball), worked out from the very thicknesses that will
    be printed."""
    football = kind == "football"
    span = (a if football else b) * 1.12
    low = -b if football else z_cut
    base_h = b * 0.42
    total_h = (b - low) + base_h + b * 0.16
    scale = size / max(2 * span, total_h)
    W, H = int(2 * span * scale), int(total_h * scale)
    xs = (np.arange(W) + 0.5) / scale - span
    zs = b + b * 0.08 - (np.arange(H) + 0.5) / scale
    X, Z = np.meshgrid(xs, zs)
    rho = girth_at(a, b, X) if football else np.sqrt(np.clip(b * b - X ** 2, 0, None))      # the ball's half-height at each x
    on = (np.abs(X) < (a if football else b)) & (np.abs(Z) < rho) & (Z > low - 1e-6 if not football else True)
    Y = -np.sqrt(np.clip(rho ** 2 - Z ** 2, 0, None))
    facing = np.clip(-Y / np.maximum(rho if football else b, 1e-6), 0, 1)
    pts = np.stack([-X, -Y, Z] if back else [X, Y, Z], axis=-1)    # (from behind: its right is on your left)
    out_add, in_add = wall_parts(kind, a, b, pts, wall, design, marks, seam_w)
    thick = wall + out_add + in_add
    if football and marks:                                    # the laces, seen edge on along the top
        span_l, bar_w = a * LACE_SPAN, max(1.6, a * 0.022)
        for k in range(LACES):
            x0 = -span_l / 2 + span_l * k / (LACES - 1)
            thick = np.where((np.abs(X - x0) < bar_w / 2) & (Z > rho - 3.5), thick + 2.5, thick)
    light = np.exp(-(thick - THINNEST) * 0.75) * (0.3 + 0.7 * facing ** 0.6)
    rgb = np.stack([np.interp(light, GLOW[:, 0], GLOW[:, c]) for c in (1, 2, 3)], axis=-1)
    page = np.zeros((H, W, 4), dtype=np.uint8)
    page[..., :3] = np.where(on[..., None], rgb, 0)
    page[..., 3] = np.where(on, 255, 0)
    # the base: a dark drum under the ball, lit a little along its top edge
    seat = low + (b * 0.16 if football else 0.0)
    half = 0.6 * a if football else math.sqrt(max(b * b - z_cut * z_cut, 1.0)) + 8.0
    in_base = (np.abs(X) < half) & (Z <= seat + base_h * 0.16 * np.sqrt(np.clip(1 - (X / half) ** 2, 0, 1)) - base_h * 0.16) \
        & (Z > seat - base_h - base_h * 0.16 * (1 - np.sqrt(np.clip(1 - (X / half) ** 2, 0, 1)))) & ~on
    edge = np.clip(1 - (seat - Z) / (base_h * 0.5), 0, 1)
    shade = (28 + 60 * edge ** 3)[..., None] * np.array([1.0, 0.82, 0.62])
    page[..., :3] = np.where(in_base[..., None], shade, page[..., :3])
    page[..., 3] = np.where(in_base, 255, page[..., 3])
    return Image.fromarray(page, "RGBA").filter(ImageFilter.GaussianBlur(0.6))


def as_file(picture):
    """The lit picture on a dark background with a soft glow round it, as a PNG file's bytes."""
    w, h = picture.size
    pad = int(w * 0.12)
    back = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (16, 13, 12, 255))
    halo = Image.new("RGBA", back.size, (0, 0, 0, 0))
    halo.paste(picture, (pad, pad), picture)
    glow = halo.filter(ImageFilter.GaussianBlur(w * 0.05))
    back = Image.alpha_composite(back, Image.blend(Image.new("RGBA", back.size, (0, 0, 0, 0)), glow, 0.55))
    back = Image.alpha_composite(back, halo)
    buf = io.BytesIO()
    back.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def ball_lamp(s, output, folder=None, bed=None):
    from .pictures import picture_file
    made = Made()
    kind = s["ball"]
    if kind == "football":
        b = s["size"] * 0.45
        a = b * LONG
    else:
        a = b = s["size"] / 2
    wall, thin, thick, marks, seam_w = s["wall"], s["min_t"], s["max_t"], bool(s["marks"]), s["seam"]
    front = back_design = None
    all_round = False
    half_w, half_h, up = design_window(kind, a, b)
    if s["photo"]:
        path = picture_file(s, folder, made)
        if s["fit"] == "wrap" and kind != "football":
            z_lo = -CUT * b + 0.12 * b
            front = wrap_thickness(path, b, z_lo, 0.8 * b, thin, thick, wall, s["contrast"])
            all_round = True
        else:
            if s["fit"] == "wrap":
                made.notes.append("A football's picture goes across its front (wrapping all the way round is for round balls).")
            front = design_thickness(path, half_w, half_h, up, thin, thick, wall, s["contrast"], s["fit"] == "whole")
    if s["back"] and s["back_text"].strip():
        if all_round:
            made.warnings.append("The picture already wraps all the way round, so there's no room for words on the back. "
                                 "Choose \"Fills the front\" to have both.")
        else:
            words = words_picture(s["back_text"], s["font"])
            if words is not None:
                back_design = letters_thickness(words, half_w * 0.92, half_h * 0.8, up, thin, wall)
                all_round = True
    design = either(front, back_design)
    ball, z_cut = shell(kind, a, b, wall, design, marks, seam_w, all_round)
    if ball.is_empty():
        made.warnings.append("The ball couldn't be made at this size. Try a bigger ball or a thicker wall.")
        return made
    used = ball                                               # the ball as it is used (a football without its printing foot)
    lace_part = None
    if kind == "football":
        hole, laces, foot = football_extras(a, b, s["light_w"], z_cut, marks)
        if not laces.is_empty() and int(s["lace_slot"]) != int(s["slot"]):     # laces in their own colour (black, for the reel's look)
            lace_part = (laces - ball) - hole
            bits = lace_part.decompose()                      # (just the laces outside, not the ends that poke through inside)
            most = max(q.volume() for q in bits)
            lace_part = M.compose([q for q in bits if q.volume() > 0.3 * most])
            used = ball - hole
        else:
            used = (ball + laces) - hole
        used = M.compose([q for q in used.decompose() if q.volume() > 1.0])   # (no specks where a lace meets a thin seam)
        ball = used + foot
    topper = s.get("topper", "none")
    if topper != "none" and kind != "football":               # the low rim the topper drops over
        rim = ball_rim(b, makers_fit())
        ball, used = ball + rim, used + rim
    ball, used = ball.translate((0, 0, -z_cut)), used.translate((0, 0, -z_cut))
    if lace_part is not None:
        lace_part = lace_part.translate((0, 0, -z_cut))
    base, middle = base_for(kind, a, b, z_cut, s["light_w"], s["light_h"], s["cable"])
    words_on_base = M()
    if s["base_text"].strip():
        bb = base.bounding_box()
        words_on_base = base_words(s["base_text"].strip(), s["font"], (bb[3] - bb[0]) / 2, bb[5] - 3.0)
        if not words_on_base.is_empty():
            words_on_base = words_on_base.translate((0, 0, 1.5)) - base
    made.add(s["slot"], ball, "ball")
    if lace_part is not None:
        made.add(int(s["lace_slot"]), lace_part, "laces")
    width = makers.size_of(ball.project())
    shift = width[0] / 2 + makers.size_of(base.project())[0] / 2 + 8
    made.add(s["base_slot"], base.translate((shift, 0, 0)), "base")
    if not words_on_base.is_empty():
        made.add(s["words_slot"], words_on_base.translate((shift, 0, 0)), "words on the base")
    hat, hat_detail = M(), M()
    if topper != "none" and kind == "football":
        made.notes.append("Toppers are for round balls: the football lamp is made without one.")
    elif topper != "none":
        hat, hat_detail, hat_print, detail_print = topper_pieces(topper, b, makers_fit())
        hb = hat_print.bounding_box()
        place = shift + makers.size_of(base.project())[0] / 2 + 8 - hb[0]
        made.add(s["topper_slot"], hat_print.translate((place, 0, 0)), "topper")
        if not detail_print.is_empty():
            made.add(s["topper2_slot"], detail_print.translate((place, 0, 0)), "topper details")
    # the picture shows the ball on its base, the way it is used
    seen = used.translate((0, 0, z_cut))                      # its middle back at the origin
    if kind == "football":
        seen = seen.rotate((0, -90, 0))                       # lying down, its laces on top and its opening underneath
    made.preview = [(s["base_slot"], base, "base"), (s["slot"], seen.translate((0, 0, middle)), "ball")]
    if lace_part is not None:
        made.preview.append((int(s["lace_slot"]), lace_part.translate((0, 0, z_cut)).rotate((0, -90, 0)).translate((0, 0, middle)), "laces"))
    if not words_on_base.is_empty():
        made.preview.append((s["words_slot"], words_on_base, "words on the base"))
    if not hat.is_empty():
        _, rest = seat_of(b)
        made.preview.append((s["topper_slot"], hat.translate((0, 0, middle + rest)), "topper"))
        if not hat_detail.is_empty():
            made.preview.append((s["topper2_slot"], hat_detail.translate((0, 0, middle + rest)), "topper details"))
    made.view = "front"
    lit = lit_picture(kind, a, b, wall, design, marks, seam_w, z_cut)
    made.home = lit
    made.extra_files.append(("how_it_looks_lit.png", as_file(lit), "How it looks with the light on (a picture)"))
    if all_round:
        made.extra_files.append(("how_it_looks_lit_back.png", as_file(lit_picture(kind, a, b, wall, design, marks, seam_w, z_cut, back=True)),
                                 "The back, with the light on (a picture)"))
    # --- what to say
    tall = ball.bounding_box()[5]
    if bed and (max(width) > min(bed[0], bed[1]) or tall > bed[2]):
        made.warnings.append(f"The ball prints {max(width):.0f} mm across and {tall:.0f} mm tall, bigger than your printer. Make it smaller.")
    if kind == "football":
        made.notes.append(f"The football is {2 * a:.0f} mm long and {2 * b:.0f} mm across. It prints standing on its end, which needs no supports, "
                          "on a thin round foot that keeps it steady: snap the foot off afterwards. Then it lies on the base with its opening "
                          "underneath, over the light.")
    else:
        made.notes.append(f"The ball is {2 * b:.0f} mm across and {b - z_cut:.0f} mm tall, open underneath. It prints standing on its open end "
                          "with no supports, and sits in the dish on top of the base, over the light.")
    made.notes.append("Print the ball in white filament, with the walls filled in solid (100% infill) and fine layers. It is all one colour: "
                      "the design" + (", seams and other details" if marks and kind != "plain" else "") + " show when the light is on, because the wall "
                      f"is thinner where it should glow ({thin:g} mm at its thinnest) and thicker where it should be dark ({thick:g} mm). "
                      "The very top inside may come out a little rough; it doesn't show.")
    made.notes.append("The Files step has a picture of how it should look lit" + (", front and back" if all_round else "")
                      + ". It is worked out from the thicknesses, not a photo of a print.")
    if front is not None and s["fit"] == "wrap" and kind != "football":
        made.notes.append("The picture wraps all the way round, its middle at the front and its two sides meeting at the back. "
                          "A wide picture (about three times as wide as it is tall) fits best; a narrower one goes round two or three times.")
    if back_design is not None:
        made.notes.append("The words on the back glow: the wall is thin where the letters are.")
    if not words_on_base.is_empty():
        made.notes.append("The words on the base stand out round its front, in their own colour (swap filament for the last layers of the "
                          "letters, or print it all in one colour).")
    if not hat.is_empty():
        if topper == "bow":
            made.notes.append("The bow prints lying flat, with its knot standing 1 mm proud in the details colour; push its tab "
                              "into the slot at the front of the ring.")
        made.notes.append(f"{TOPPERS[topper]} sits on top: print it standing on its flat ring, with no supports"
                          + (", in two colours (the details are the second)" if not hat_detail.is_empty() else "")
                          + ". Its ring drops over the low rim on top of the ball, so it sits in the middle and can't slide off, and it lifts "
                          "off when you want the ball plain. It sits above the picture.")
    made.notes.append(f"The base holds a light {s['light_w']:g} mm wide and {s['light_h']:g} mm tall inside it. Use a battery or USB LED puck light only: "
                      "never a candle or a hot bulb under a printed ball.")
    return made


TEMPLATES = {
    "ball_lamp": {
        "title": "Ball lamp (lithophane)", "group": GROUP, "outputs": ["3d"], "build": ball_lamp, "needs_folder": True,
        "about": "A basketball, soccer ball or football that glows with your design or photo when a light is on inside: a lithophane, "
                 "printed in one white filament, with the ball's seams, panels and laces showing too. On a base that holds a puck light.",
        "fields": [CHOICE("ball", "Ball", "basketball", BALLS), CHECK("photo", "A design or photo across the front", True),
                   when(F("picture", "Design or photo", "picture", "sample:reindeer"), photo=[True]),
                   when(CHOICE("fit", "The picture", "fill", {"fill": "Fills the front (its edges may be cropped)", "whole": "Is shown whole",
                                                              "wrap": "Wraps all the way round (round balls; a wide picture)"}), photo=[True]),
                   CHECK("back", "Words on the back (a name and number)", False),
                   when(F("back_text", "Words on the back", "lines", "SMITH\n23"), back=[True]),
                   F("base_text", "Words round the base (leave empty for none)", "text", ""),
                   F("font", "Font for the words", "font", "Arial Black"),
                   MM("size", "Ball size", 120, 60, 240),
                   when(F("contrast", "Contrast (%)", "number", 120, min=50, max=250, step=10), photo=[True]),
                   CHECK("marks", "The ball's seams, panels and laces (they show dark when lit)", True),
                   MM("light_w", "Puck light width", 70, 20, 120), MM("light_h", "Puck light height", 25, 8, 60),
                   CHECK("cable", "A gap at the back of the base (for a lead, or a finger to lift the light out)", True),
                   MM("wall", "Plain wall", 1.6, 1.2, 3, step=0.1), when(MM("min_t", "Design: thinnest (brightest)", 0.7, 0.6, 1.5, step=0.1), photo=[True]),
                   when(MM("max_t", "Design: thickest (darkest)", 2.8, 1.8, 4, step=0.1), photo=[True]),
                   when(MM("seam", "Seam width", 2.0, 1, 5, step=0.2), marks=[True]),
                   when(CHOICE("topper", "Something on top", "none", TOPPERS), ball=["basketball", "soccer", "plain"]),
                   when(SLOT("topper_slot", "Topper colour", 7), topper=["crown", "cap", "ears", "bow", "party"]),
                   when(SLOT("topper2_slot", "Topper details colour (jewels, stripes, inner ears)", 6), topper=["crown", "cap", "ears", "bow", "party"]),
                   SLOT("slot", "Ball colour (white)", 1), SLOT("base_slot", "Base colour", 3), SLOT("words_slot", "Base words colour", 1),
                   SLOT("lace_slot", "A football's laces (pick black for the darkest laces)", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
