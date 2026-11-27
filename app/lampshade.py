"""Picture lampshade: your picture glows through the shade when an LED tea light is inside (a lithophane).

The shade can be any classic lamp-shade shape: round, hexagon, octagon, square or a square with cut corners from above,
and straight, tapered, empire, bell, pagoda, lantern or globe from the side. The bottom edge can be plain, scalloped or
pointed, words can glow in the top band, and a base holds the tea light.

How it is made: the picture is worked out once as a grid of wall thicknesses (thin where the picture is light, so it glows;
thick where it is dark). The grid is then wrapped onto the shape: each column runs up the side at one place round the
outline, each row is one step up the side. The rows are spaced along the slope (not straight up), so a picture on a sloping
or curved side keeps its proportions. The inside stays smooth; the picture stands out on the outside.

Every shape keeps its sides within 45 degrees of upright, so it prints standing up with no supports, and the fancy edges
are drawn steep enough to print too.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from . import makers
from .makers import CHECK, CHOICE, CS, MM, SLOT, F, Made, when

GROUP = "Pictures and photos"
ROUND = manifold3d.JoinType.Round
M = manifold3d.Manifold
PITCH = 0.4                       # mm between the grid's rows and columns

PLANS = {"round": "Round", "hexagon": "Hexagon", "octagon": "Octagon", "square": "Square", "cut_square": "Square with cut corners"}
PROFILES = {"straight": "Straight (a drum)", "tapered": "Tapered", "empire": "Empire (more tapered)", "bell": "Bell",
            "pagoda": "Pagoda (flared at the bottom)", "lantern": "Lantern (rounded out)", "globe": "Globe"}
EDGES = {"plain": "Plain", "scallops": "Scallops", "points": "Points"}
SIDES = {"round": 0, "hexagon": 6, "octagon": 8, "square": 4, "cut_square": 4}
EDGE_DEPTH = {"plain": 0.0, "scallops": 6.0, "points": 7.0}
EDGE_WIDTH = {"scallops": 15.0, "points": 12.0}             # about how wide each scallop or point is
STEEPEST = 1.0                                               # the most a side may lean (1 = 45 degrees)
GLOBE_TALL = math.sqrt(2)                                    # a globe's ball is this many times as tall as half its width (cut where its side leans 45 degrees)
BAND_EXTRA = 1.0                                             # the plain bands stand this much prouder than the picture, framing it


# ----------------------------------------------------------------------------
# The shape
# ----------------------------------------------------------------------------
def plan_shape(plan, half):
    """The shade seen from above at its widest: `half` mm from the middle to the middle of a side. A flat side faces the
    front, and corners are rounded a little (so the wall can be thickened outwards without folding)."""
    if plan == "round":
        return CS.circle(half, 256)
    if plan == "square":
        cs = CS.square((2 * half, 2 * half), True)
    elif plan == "cut_square":
        c = 0.29 * half
        cs = makers.poly([(-half + c, -half), (half - c, -half), (half, -half + c), (half, half - c),
                          (half - c, half), (-half + c, half), (-half, half - c), (-half, -half + c)])
    else:
        n = SIDES[plan]
        R = half / math.cos(math.pi / n)
        cs = makers.poly([(R * math.cos(math.radians(-90 + 180 / n + 360 * k / n)),
                           R * math.sin(math.radians(-90 + 180 / n + 360 * k / n))) for k in range(n)])
    r = min(1.5, 0.06 * half)
    return cs.offset(-r, ROUND, 2.0, 64).offset(r, ROUND, 2.0, 64)


def outline_points(cs, count):
    """`count` points evenly spaced round a flat shape, starting at the middle of its front (straight in front of the
    middle) and going anticlockwise seen from above; and the length round it."""
    loop = max(cs.to_polygons(), key=lambda q: abs(makers.poly(q).area()))
    pts = np.asarray(loop, dtype=float)
    if np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]) < 0:
        pts = pts[::-1]                                       # anticlockwise
    nxt = np.roll(pts, -1, axis=0)
    cross = np.where((pts[:, 1] < 0) & (pts[:, 0] <= 0) & (nxt[:, 0] > 0))[0]
    k = int(cross[0]) if len(cross) else int(np.argmin(pts[:, 1]))
    a, b = pts[k], nxt[k]
    t = -a[0] / (b[0] - a[0]) if b[0] != a[0] else 0.0
    start = a + t * (b - a)
    pts = np.vstack([[start], np.roll(pts, -(k + 1), axis=0), [start]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(cum[-1])
    at = np.arange(count) * length / count
    return np.column_stack([np.interp(at, cum, pts[:, 0]), np.interp(at, cum, pts[:, 1])]), length


NECKED = ("lantern", "globe")                                # shapes with short straight necks (the plain bands) top and bottom


def widths(profile, u, necks=(0.0, 0.0)):
    """How wide the shade is at each height (u from 0 at the bottom to 1 at the top), as a share of its widest. A lantern
    and a globe curve only between their necks (`necks`: the share of the height each neck takes, bottom and top)."""
    u = np.asarray(u, dtype=float)
    if profile in NECKED:
        lo, hi = necks
        u = np.clip((u - lo) / max(1 - lo - hi, 1e-6), 0, 1)
    if profile == "tapered":
        return 1 - 0.2 * u
    if profile == "empire":
        return 1 - 0.5 * u
    if profile == "bell":
        return 0.5 + 0.5 * (1 - u) ** 3.2
    if profile == "pagoda":
        return 0.44 + 0.56 * (1 - u) ** 5
    if profile == "lantern":
        return 0.72 + 0.28 * np.sin(np.pi * u)
    if profile == "globe":                                    # a ball cut where its side leans 45 degrees
        return np.sqrt(np.clip(1 - (2 * u - 1) ** 2 * 0.48, 0, 1))
    return np.ones_like(u)


class Side:
    """The shade's side seen from the side: its width and height at each distance up the slope."""

    def __init__(self, profile, half, height, gentler=1.0, necks=(0.0, 0.0)):
        u = np.linspace(0, 1, 4001)
        self.m = 1 - gentler * (1 - widths(profile, u, (necks[0] / height, necks[1] / height)))
        self.r = half * self.m
        self.z = height * u
        step = np.hypot(np.diff(self.r), np.diff(self.z))
        self.s = np.concatenate([[0.0], np.cumsum(step)])
        self.length = float(self.s[-1])
        self.dm = np.gradient(self.m, self.s)                 # change in width share, and in height, per mm up the slope
        self.dz = np.gradient(self.z, self.s)
        self.lean = float(np.max(np.abs(np.gradient(self.r, self.z))))   # the steepest lean (1 = 45 degrees)

    def at(self, s):
        s = np.clip(s, 0, self.length)
        return (np.interp(s, self.s, self.m), np.interp(s, self.s, self.z),
                np.interp(s, self.s, self.dm), np.interp(s, self.s, self.dz))


def find_corners(tangent, step):
    """Where the outline turns a corner: (the middle of each corner, mm round from the start; half its length), or no
    corners for a round outline."""
    angle = np.arctan2(tangent[:, 1], tangent[:, 0])
    turn = np.abs((np.roll(angle, -1) - angle + np.pi) % (2 * np.pi) - np.pi)
    n = len(turn)
    bend = turn > 3 * (2 * np.pi / n)
    if bend.all() or not bend.any():
        return [], 0.0
    first = int(np.argmin(bend))                              # start counting from a straight part
    order = [(first + k) % n for k in range(n)]
    groups, now = [], []
    for i in order:
        if bend[i]:
            now.append(i)
        elif now:
            groups.append(now)
            now = []
    if now:
        groups.append(now)
    middles = []
    for g in groups:
        k = np.unwrap(np.array(g, dtype=float) * 2 * np.pi / n) * n / (2 * np.pi)
        middles.append(((float(np.mean(k)) + 0.5) % n) * step)
    return sorted(middles), max(len(g) for g in groups) * step / 2


def edge_heights(edge, along, length, corners=(), corner_half=0.0):
    """How far up the bottom edge starts at each place round the bottom (`along` mm from the front's middle): round
    scallops, or V points. A shade with a fancy edge prints upside down (standing on its top band), so the edge is
    printed last and needs no supports, whatever its shape. On a shape with corners, a scallop or a point sits on each
    corner, with whole ones along each flat side."""
    d = EDGE_DEPTH[edge]
    if d <= 0:
        return np.zeros_like(along)
    target = EDGE_WIDTH[edge]
    if len(corners):
        starts = np.asarray(corners, dtype=float)
        lengths = (np.roll(starts, -1) - starts) % length
        lengths[lengths <= 0] += length
        face = (np.searchsorted(starts, along % length, side="right") - 1) % len(starts)
        local = (along - starts[face]) % length
        width = (lengths / np.maximum(1, np.round(lengths / target)))[face]
        u = (local / width + 0.5) % 1.0
    else:
        width = np.full_like(along, length / max(6, round(length / target)))
        u = ((along - length / 2) / width) % 1.0
    x = np.abs(u - 0.5) * width                               # distance from the middle of its scallop or point
    a = width / 2
    if edge == "points":
        tip = 0.5                                             # (a little flat on each tip, so it stands firmly)
        return np.clip((x - tip) / np.maximum(a - tip, 1e-6), 0, 1) * d
    rho = (a * a + d * d) / (2 * d)                            # a round arc from one notch to the next
    return rho - np.sqrt(np.clip(rho * rho - x * x, 0, None))


def no_ledges(thick, flat_out, inner, out2, thinnest, upside_down=False):
    """Thicknesses that never step outwards faster than 45 degrees in the direction it prints (up, or down for a shade
    that prints upside down), so the outside has no ledges hanging over nothing (under a thick band, or under the dark
    parts of the picture): each one becomes a slope."""
    thick = thick.copy()
    across = inner[..., 0] * out2[None, :, 0] + inner[..., 1] * out2[None, :, 1]   # how far out the inside is, sideways
    z = inner[..., 2]
    rows = range(thick.shape[0] - 2, -1, -1) if upside_down else range(1, thick.shape[0])
    for j in rows:
        k = j + 1 if upside_down else j - 1                   # the row printed just before this one
        reach = across[k] + thick[k] / flat_out[k] + 0.95 * np.abs(z[j] - z[k])
        thick[j] = np.maximum(np.minimum(thick[j], (reach - across[j]) * flat_out[j]), thinnest)
    return thick


def ring_mesh(outer, inner):
    """A closed shell between two grids of points (rows up, columns round, anticlockwise from above)."""
    ny, nx, _ = outer.shape
    verts = np.vstack([outer.reshape(-1, 3), inner.reshape(-1, 3)])
    off = nx * ny
    J, I = np.meshgrid(np.arange(ny - 1), np.arange(nx), indexing="ij")
    a = (J * nx + I).ravel()
    b = (J * nx + (I + 1) % nx).ravel()
    c = ((J + 1) * nx + I).ravel()
    d = ((J + 1) * nx + (I + 1) % nx).ravel()
    faces = [np.column_stack([a, b, d]), np.column_stack([a, d, c]),
             np.column_stack([a + off, d + off, b + off]), np.column_stack([a + off, c + off, d + off])]
    i = np.arange(nx)
    j = (i + 1) % nx
    faces += [np.column_stack([i, i + off, j]), np.column_stack([j, i + off, j + off])]
    top = (ny - 1) * nx
    faces += [np.column_stack([top + i, top + j, top + i + off]), np.column_stack([top + j, top + j + off, top + i + off])]
    mesh = manifold3d.Mesh64(vert_properties=verts.astype(np.float64), tri_verts=np.vstack(faces).astype(np.uint64))
    return M(mesh)


# ----------------------------------------------------------------------------
# The picture as wall thicknesses
# ----------------------------------------------------------------------------
def grey_picture(path, contrast):
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return ImageEnhance.Contrast(im.convert("L")).enhance(contrast / 100.0)


def place(canvas, pic, centre_col, row_top):
    """Paste a picture onto a canvas that wraps round (columns past the end come back at the start)."""
    nx = canvas.shape[1]
    arr = np.asarray(pic, dtype=float)
    h, w = arr.shape
    cols = (np.arange(w) + centre_col - w // 2) % nx
    canvas[row_top:row_top + h, cols] = np.minimum(canvas[row_top:row_top + h, cols], arr[:canvas.shape[0] - row_top])


# ----------------------------------------------------------------------------
# How it looks lit
# ----------------------------------------------------------------------------
def _soften(a, radius=2):
    """A gentle blur (so the picture's dots join up into a smooth glow)."""
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / max(radius / 2, 0.5)) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, a)
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, a)


def lit_picture(outer, normals, thick, thinnest, base_w, base_h, size=640):
    """The front of the shade as it looks in the dark with the light on, standing on its base: bright where the wall is
    thin. Worked out from the very thicknesses that will be printed."""
    from .ball_lamp import GLOW
    facing = -normals[..., 1]
    seen = facing > 0.02
    x, z = outer[..., 0][seen], outer[..., 2][seen]
    light = np.exp(-(thick[seen] - thinnest) * 0.75) * (0.3 + 0.7 * facing[seen] ** 0.6)
    px = 2.4                                                  # pixels per mm while drawing
    span = max(float(np.max(np.abs(outer[..., 0]))), base_w / 2) * 1.08
    top = float(np.max(outer[..., 2])) + 4
    W, H = int(2 * span * px), int((top + base_h + 4) * px)
    col = np.clip(((x + span) * px).astype(int), 0, W - 1)
    row = np.clip(((top - z) * px).astype(int), 0, H - 1)
    total = np.zeros((H, W))
    count = np.zeros((H, W))
    np.add.at(total, (row, col), light)
    np.add.at(count, (row, col), 1.0)
    t, c = _soften(total), _soften(count)
    on = c > 0.08
    bright = np.where(on, t / np.maximum(c, 1e-6), 0)
    rgb = np.stack([np.interp(bright, GLOW[:, 0], GLOW[:, k]) for k in (1, 2, 3)], axis=-1)
    page = np.zeros((H, W, 4), dtype=np.uint8)
    page[..., :3] = np.where(on[..., None], rgb, 0)
    page[..., 3] = np.where(on, 255, 0)
    X = (np.arange(W) + 0.5) / px - span
    Z = top - (np.arange(H) + 0.5) / px
    XX, ZZ = np.meshgrid(X, Z)
    in_base = (np.abs(XX) < base_w / 2) & (ZZ < 0) & (ZZ > -base_h) & ~on
    edge = np.clip(1 + ZZ / (base_h * 0.6), 0, 1)
    page[..., :3] = np.where(in_base[..., None], ((26 + 70 * edge ** 3)[..., None] * np.array([1.0, 0.8, 0.6])).astype(np.uint8), page[..., :3])
    page[..., 3] = np.where(in_base, 255, page[..., 3])
    im = Image.fromarray(page, "RGBA").filter(ImageFilter.GaussianBlur(0.5))
    k = size / max(W, H)
    return im.resize((max(1, int(W * k)), max(1, int(H * k))), Image.LANCZOS)


# ----------------------------------------------------------------------------
# The base
# ----------------------------------------------------------------------------
BASE_FLOOR, POCKET, COLLAR_H, COLLAR_T, LEDGE = 2.0, 9.0, 4.0, 2.0, 4.0


def tea_light_base(inside_bottom, outside_bottom, light_w, fit):
    """A base the shade sits on: a ledge round the outside, a low collar that fits just inside the shade's bottom so it
    can't slide off, and a pocket in the middle for the tea light. Returns (solid, height of the ledge, does the light fit)."""
    ledge_z = BASE_FLOOR + POCKET
    body = makers.soft_extrude(outside_bottom.offset(LEDGE, ROUND, 2.0, 64), ledge_z, 0.0, 1.5)
    collar_out = inside_bottom.offset(-(fit + 0.1), ROUND, 2.0, 64)
    collar_in = collar_out.offset(-COLLAR_T, ROUND, 2.0, 64)
    collar = makers.extrude(collar_out - collar_in, COLLAR_H + 0.01, ledge_z - 0.01)
    pocket = CS.circle(light_w / 2 + 0.8, 128)
    fits = (pocket - collar_in).area() < 0.5
    solid = (body + collar) - makers.extrude(pocket, POCKET + COLLAR_H + 1, BASE_FLOOR)
    return solid, ledge_z, fits


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def lampshade(s, output, folder=None, bed=None):
    from .pictures import picture_file
    made = Made()
    plan, profile, edge = s["plan"], s["profile"], s["edge"]
    half, H = s["diameter"] / 2, s["height"]
    lo, hi, rim = s["min_t"], s["max_t"], s["rim"]
    copies = int(s["copies"])
    words = s["words"].strip()
    depth = EDGE_DEPTH[edge]
    bottom_band = rim + depth
    top_band = max(rim, 15.0) if words else rim
    necks = (bottom_band, top_band)
    if profile == "globe":
        H = round(GLOBE_TALL * half + bottom_band + top_band, 1)   # (a globe's height follows its width, so it stays round)
    # the grid: columns round the outline (at its widest), rows up the slope
    widest = plan_shape(plan, half)
    _, round_len = outline_points(widest, 64)
    nx = int(round_len / PITCH)
    flat, plan_len = outline_points(widest, nx)
    tangent = np.roll(flat, -1, axis=0) - np.roll(flat, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    out2 = np.column_stack([tangent[:, 1], -tangent[:, 0]])  # outwards, seen from above
    corner_reach = float(np.max(np.sum(flat * out2, axis=1))) / half   # (corners lean more than the flat sides as it narrows)
    side = Side(profile, half, H, necks=necks)
    softened = side.lean * corner_reach > STEEPEST
    if softened:                                              # wide and short: a gentler curve, so it prints without supports
        side = Side(profile, half, H, 0.85 * STEEPEST / (side.lean * corner_reach), necks)
    sides = SIDES[plan]

    if side.length < bottom_band + top_band + 15:
        made.warnings.append("The shade is too short for its bands and edge. Make it taller, or make the plain bands narrower.")
        return made
    m0 = float(side.at(0.0)[0])
    corners, corner_half = find_corners(tangent, plan_len * m0 / nx) if plan != "round" else ([], 0.0)
    lift = edge_heights(edge, np.arange(nx) * plan_len * m0 / nx, plan_len * m0, corners, corner_half)
    lift = lift / max(float(side.at(0.0)[3]), 0.5)            # (measured up the slope, so it rises as steeply as drawn)
    nb = max(2, int(math.ceil(bottom_band / PITCH)))
    up = np.linspace(bottom_band, side.length, max(2, int(math.ceil((side.length - bottom_band) / PITCH)) + 1))
    nu = len(up)
    S = np.empty((nb + nu, nx))
    for j in range(nb):                                       # the bottom band: each column starts where the edge is
        S[j] = lift + (bottom_band - lift) * j / nb
    S[nb:] = up[:, None]
    mm, zz, dm, dz = side.at(S)

    # the thicknesses: the picture in the middle, plain bands top and bottom, glowing words in the top band
    thick = np.full(S.shape, hi + BAND_EXTRA)
    pic_rows = np.where((up > bottom_band + 1.5) & (up < side.length - top_band - 1.5))[0]
    if len(pic_rows) > 4:
        im = grey_picture(picture_file(s, folder, made), s["contrast"])
        middle = float(np.mean(side.at(up[pic_rows])[0]))     # columns are narrower where the shade is narrower
        share = nx // copies
        k = min(share * 0.92 * middle / im.width, len(pic_rows) / im.height)
        pic = im.resize((max(1, int(im.width * k / middle)), max(1, int(im.height * k))), Image.LANCZOS)
        canvas = np.full((len(pic_rows), nx), 255.0)
        top_row = (len(pic_rows) - pic.height) // 2
        for c in range(copies):
            place(canvas, pic, c * share, top_row)
        g = canvas[::-1] / 255.0                              # row 0 at the bottom
        thick[nb + pic_rows] = lo + (1 - g) * (hi - lo)
    if words:
        from .ball_lamp import words_picture
        band_rows = np.where(up > side.length - top_band + 1.0)[0]
        band_rows = band_rows[band_rows < nu - int(1.0 / PITCH)]
        wp = words_picture(words, s["font"])
        if wp is not None and len(band_rows) > 6:
            at_top = float(np.mean(side.at(up[band_rows])[0]))
            rows_h = int(len(band_rows) * 0.92)
            k = rows_h / wp.height
            wide = int(wp.width * k / at_top)
            if wide > nx * 0.9:                               # long words: smaller, so they fit round once
                k *= nx * 0.9 / wide
                wide = int(nx * 0.9)
            wpic = wp.resize((max(1, wide), max(1, int(wp.height * k))), Image.LANCZOS)
            canvas = np.full((len(band_rows), nx), 255.0)
            place(canvas, wpic, 0, (len(band_rows) - wpic.height) // 2)
            g = canvas[::-1] / 255.0
            thick[nb + band_rows] = lo + g * (hi + BAND_EXTRA - lo)

    # the inside surface and its outward direction, then the outside: the inside pushed out by the thickness
    inner = np.empty(S.shape + (3,))
    inner[..., 0] = flat[None, :, 0] * mm
    inner[..., 1] = flat[None, :, 1] * mm
    inner[..., 2] = zz
    up_dir = np.stack([flat[None, :, 0] * dm, flat[None, :, 1] * dm, dz], axis=-1)
    round_dir = np.stack([np.broadcast_to(tangent[None, :, 0], S.shape), np.broadcast_to(tangent[None, :, 1], S.shape),
                          np.zeros(S.shape)], axis=-1)
    normals = np.cross(round_dir, up_dir)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    flip = np.sum(normals[..., :2] * out2[None, :, :], axis=-1) < 0
    normals[flip] *= -1
    flat_out = np.linalg.norm(normals[..., :2], axis=-1)      # pushed straight out sideways (so the top and bottom stay level),
    upside_down = edge != "plain"                           # (a fancy edge prints last, so it needs no supports)
    thick = no_ledges(thick, flat_out, inner, out2, lo, upside_down)
    outer = inner.copy()                                      # just far enough to make the wall the right thickness
    outer[..., :2] += normals[..., :2] / flat_out[..., None] ** 2 * thick[..., None]
    shade = ring_mesh(outer, inner)
    if shade.status() != manifold3d.Error.NoError or shade.is_empty():
        made.warnings.append("The shade couldn't be made in this shape at this size. Try it wider or taller.")
        return made
    if upside_down:
        made.add(s["slot"], shade.rotate((180, 0, 0)).translate((0, 0, shade.bounding_box()[5])), "lampshade (upside down)")
    else:
        made.add(s["slot"], shade, "lampshade")

    # the base
    if s["base"]:
        bottom_in = makers.poly(flat * m0)
        low = side.s[side.z <= COLLAR_H + 1.0]                  # the collar fits inside the narrowest part of the shade it reaches into
        collar_m = float(np.min(side.at(low)[0])) if len(low) else m0
        collar_in = makers.poly(flat * collar_m)
        bottom_out = bottom_in.offset((hi + BAND_EXTRA) / max(float(np.min(np.linalg.norm(normals[0, :, :2], axis=-1))), 0.5), ROUND, 2.0, 64)
        from .ball_lamp import makers_fit
        base, ledge_z, fits = tea_light_base(collar_in, bottom_out, s["light_w"], makers_fit())
        bb = shade.bounding_box()
        shift = (bb[3] - bb[0]) / 2 + makers.size_of(base.project())[0] / 2 + 8
        made.add(s["base_slot"], base.translate((shift, 0, 0)), "base")
        made.preview = [(s["base_slot"], base, "base"), (s["slot"], shade.translate((0, 0, ledge_z)), "lampshade")]
        made.view = "front"
        base_w = makers.size_of(base.project())[0]
        if not fits:
            made.warnings.append(f"A {s['light_w']:g} mm tea light doesn't fit inside the bottom of this shade. Make the shade wider, "
                                 "or pick a shape that is wider at the bottom.")
    else:
        base_w, ledge_z = 0.0, 0.0
    lit = lit_picture(outer, normals, thick, lo, base_w, ledge_z if s["base"] else 0.0)
    made.home = lit
    from .ball_lamp import as_file
    made.extra_files.append(("how_it_looks_lit.png", as_file(lit), "How it looks with the light on (a picture)"))

    # what to say
    if softened:
        made.notes.append("This shade's curve is a little gentler than usual, so that its sides and corners lean no more than "
                          "45 degrees and it prints without supports. A taller shade keeps the full shape.")
    if profile == "globe":
        made.notes.append(f"A globe's height follows its width (it is {H:g} mm tall), so it stays round.")
    bb = shade.bounding_box()
    if bed and (max(bb[3] - bb[0], bb[4] - bb[1]) > min(bed[0], bed[1]) or bb[5] > bed[2]):
        made.warnings.append(f"The shade is {max(bb[3] - bb[0], bb[4] - bb[1]):.0f} mm across and {bb[5]:.0f} mm tall, bigger than your printer. Make it smaller.")
    made.notes.append(f"A {PLANS[plan].lower()} {PROFILES[profile].split(' (')[0].lower()} shade, {2 * half:g} mm across inside at its widest and "
                      f"{bb[5]:.0f} mm tall. Print it standing up in white or natural filament, 100% infill, fine layers, no supports.")
    made.notes.append(f"The picture shows when a light is inside: the wall is {lo:g} mm where the picture is lightest (it glows) "
                      f"and {hi:g} mm where it is darkest. Use an LED tea light or LED bulb only (never a candle).")
    if sides and sides % copies and copies > 1:
        made.notes.append(f"Tip: with {sides} sides, {', '.join(str(n) for n in range(1, sides + 1) if sides % n == 0)} pictures "
                          "round it put each picture in the middle of a side.")
    if edge != "plain":
        made.notes.append(f"It prints upside down, standing on its top band: that way the {EDGES[edge].lower()} round the bottom "
                          "are printed last and need no supports. It is already turned over for you; turn it the right way up to use it.")
    if words:
        made.notes.append("The words in the top band glow: the wall is thin where the letters are.")
    if s["base"]:
        made.notes.append(f"The base holds a {s['light_w']:g} mm LED tea light in the pocket in its middle. The shade sits on the "
                          "ledge, round the low collar that stops it sliding off. Print the base in any colour.")
    made.notes.append("The Files step has a picture of how it looks lit. It is worked out from the thicknesses, not a photo of a print.")
    return made


TEMPLATES = {
    "lampshade": {
        "title": "Picture lampshade", "group": GROUP, "outputs": ["3d"], "build": lampshade, "needs_folder": True,
        "about": "A lampshade with your picture in it that glows when an LED tea light is inside: a lithophane. Choose a classic "
                 "shape (drum, tapered, empire, bell, pagoda, lantern or globe; round, hexagon, octagon or square), a fancy "
                 "edge, words that glow in the top band, and a base for the light.",
        "fields": [F("picture", "Picture", "picture", "sample:reindeer"),
                   CHOICE("plan", "Shape from above", "round", PLANS), CHOICE("profile", "Shape of the sides", "straight", PROFILES),
                   MM("diameter", "Width inside (at its widest)", 70, 45, 160), MM("height", "Height", 90, 40, 200),
                   F("copies", "Pictures round it", "number", 2, min=1, max=8, step=1),
                   CHOICE("edge", "Bottom edge", "plain", EDGES),
                   F("words", "Words that glow in the top band (leave empty for none)", "text", ""),
                   F("font", "Font for the words", "font", "Arial Black"),
                   CHECK("base", "A base that holds an LED tea light", True),
                   when(MM("light_w", "Tea light width", 38, 30, 60), base=[True]),
                   MM("min_t", "Thinnest (brightest)", 0.8, 0.4, 2, step=0.1), MM("max_t", "Thickest (darkest)", 3.0, 1.5, 5, step=0.1),
                   MM("rim", "Plain band top and bottom", 6, 2, 15),
                   F("contrast", "Contrast (%)", "number", 120, min=50, max=250, step=10), SLOT("slot", "Colour", 1),
                   when(SLOT("base_slot", "Base colour", 3), base=[True])]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
