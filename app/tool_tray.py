"""Tool tray from a photo (Reel 51, Build list 62): lay your tools on a sheet of A4 or Letter paper, take a photo from
straight above, and get a tray with a snug pocket the shape of each tool and a finger notch to lift it out.

  paper     the sheet is found as the biggest bright patch in the photo; its four corners come from straight lines fitted
            along its edges, and the photo is straightened (a perspective warp) so the sheet is exactly its real size,
            4 pixels to the millimetre. That is where every size comes from: nothing else in the photo is needed.
  tools     anything on the sheet that is darker or more colourful than the paper round it (the paper's own brightness is
            measured all over the sheet, so a gentle shadow or uneven light doesn't count as a tool). Holes inside a tool
            (scissors' finger loops) are filled, so each pocket is one clean shape.
  pockets   each tool's outline grown by your printer's push fit plus a little extra room (never scaled with the tray),
            with tight inside corners smoothed so the tool drops in. Tools lying closer than a wall's width share a pocket.
  notches   a round finger scoop beside each tool, on the side with the most room, down to just above the pocket floor,
            with a rounded bottom (it prints with no supports).
  tray      a rounded rectangle round everything with your border, soft top edges and a chamfered bottom. Prints flat on
            its back, as it comes. Bigger than the bed: a warning, with what to do.

The built-in example photo is app/puzzle_samples/tool_tray.png (drawn by draw_sample() below, with the true sizes of its
tools in SAMPLE_TOOLS for the tests). The design brief: research/tool-tray-art-direction.md.
"""
from __future__ import annotations

import functools
import math

import manifold3d
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from . import makers
from .makers import CHECK, CHOICE, CS, MM, F, Made, extrude

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Boxes and storage"
SLOTS = {"tray": 1, "tools": 8}

PAPERS = {"a4": ("A4 (210 x 297 mm)", 210.0, 297.0), "letter": ("Letter (8.5 x 11 in)", 215.9, 279.4),
          "a5": ("A5 (148 x 210 mm), for small tools", 148.0, 210.0)}
PPM = 4.0                 # pixels per mm in the straightened sheet
EDGE_SKIP = 3.0           # mm round the sheet's edge that is ignored (its edge is never perfectly sharp in a photo)
SMALLEST = 60.0           # mm2: anything smaller on the sheet is a speck, not a tool
FLOOR = 3.0               # the tray's floor under the pockets
WALL = 1.6                # the least wall between two pockets, or a pocket and a notch
NOTCH_R = 9.5             # the finger notch's radius (19 mm across: a fingertip is about 16-20 mm)
SOFT = 1.2                # how far the top edges are rounded over
CHAMFER = 0.8             # the 45 degree chamfer round the bottom edge


# ----------------------------------------------------------------------------
# Finding the paper and straightening the photo
# ----------------------------------------------------------------------------
def _load(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)            # (a phone photo turned the way it was taken)
    return im.convert("RGB")


def _quad_from_mask(mask):
    """The four corners (x, y in pixels) of a bright four-sided patch: the hull's farthest pair, then the farthest point
    from that line on each side, then straight lines fitted along the patch's edges and crossed."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull
    edge = mask & ~ndimage.binary_erosion(mask)
    ys, xs = np.nonzero(edge)
    pts = np.column_stack([xs, ys]).astype(float)
    hull = pts[ConvexHull(pts).vertices]
    d = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    a, c = hull[i], hull[j]
    n = np.array([-(c - a)[1], (c - a)[0]])
    side = (hull - a) @ n
    b, dd = hull[np.argmax(side)], hull[np.argmin(side)]
    quad = [a, b, c, dd]
    centre = np.mean(quad, axis=0)
    # straight lines along each edge (the middle 80% of it), crossed at the corners
    lines = []
    for k in range(4):
        p, q = quad[k], quad[(k + 1) % 4]
        u = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        nn = np.array([-u[1], u[0]])
        t = (pts - p) @ u
        off = np.abs((pts - p) @ nn)
        L = np.linalg.norm(q - p)
        near = pts[(off < max(4.0, L * 0.01)) & (t > 0.1 * L) & (t < 0.9 * L)]
        if len(near) < 10:
            lines.append((p, u))
            continue
        mid = near.mean(axis=0)
        _, _, vt = np.linalg.svd(near - mid, full_matrices=False)
        out = mid - centre
        nrm = np.array([-vt[0][1], vt[0][0]])
        mid = mid + 0.5 * nrm * np.sign(out @ nrm)      # (the edge pixels are the sheet's outermost ones: its edge is half a pixel out)
        lines.append((mid, vt[0]))
    corners = []
    for k in range(4):
        (p1, u1), (p2, u2) = lines[k - 1], lines[k]
        A = np.array([u1, -u2]).T
        try:
            s = np.linalg.solve(A, p2 - p1)
            corners.append(p1 + s[0] * u1)
        except np.linalg.LinAlgError:
            corners.append(quad[k])
    return np.array(corners)


def _order(corners):
    """Corners clockwise on screen (y down), starting with the one nearest the photo's top left."""
    c = corners.mean(axis=0)
    ang = np.arctan2(corners[:, 1] - c[1], corners[:, 0] - c[0])
    cw = corners[np.argsort(ang)]                                # (screen y points down, so rising angle is clockwise)
    k = int(np.argmin(cw[:, 0] + cw[:, 1]))
    return np.roll(cw, -k, axis=0)


def _homography(src, dst):
    """The 3 x 3 matrix taking each of the four `src` points to its `dst` point."""
    A, bvec = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        bvec += [u, v]
    h = np.linalg.solve(np.array(A, float), np.array(bvec, float))
    return np.append(h, 1.0).reshape(3, 3)


def find_paper(im, paper_w, paper_h):
    """Where the sheet is in a photo: (its four corners in the photo, clockwise from the top left, and how much its
    measured shape differs from the paper chosen (0.02 = 2%)). Raises ValueError with a plain sentence."""
    from scipy import ndimage
    small_scale = 1000.0 / max(im.size)
    sm = im.resize((max(1, round(im.width * small_scale)), max(1, round(im.height * small_scale))), Image.BILINEAR) \
        if small_scale < 1 else im
    small_scale = min(small_scale, 1.0)
    a = np.asarray(sm, dtype=float) / 255.0
    grey = a.mean(axis=2)
    sat = a.max(axis=2) - a.min(axis=2)
    # the paper: bright and nearly colourless; the brightness split is found from the photo itself (Otsu's method)
    hist, edges = np.histogram(grey, 128, (0, 1))
    w0 = np.cumsum(hist)
    m0 = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2)
    tot, mt = w0[-1], m0[-1]
    w1 = tot - w0
    between = np.where((w0 > 0) & (w1 > 0), (mt * w0 / tot - m0) ** 2 / np.maximum(w0 * w1, 1), 0)
    cut = edges[int(np.argmax(between)) + 1]
    bright = (grey > max(cut, 0.35)) & (sat < 0.22)
    bright = ndimage.binary_opening(bright, iterations=2)
    lab, n = ndimage.label(bright)
    if n == 0:
        raise ValueError("I couldn't find the sheet of paper in the photo.")
    sizes = ndimage.sum(bright, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    sheet = ndimage.binary_fill_holes(ndimage.binary_closing(lab == k, iterations=3))
    if sheet.sum() < 0.08 * sheet.size:
        raise ValueError("The sheet of paper is too small in the photo (or I couldn't find it).")
    corners = _order(_quad_from_mask(sheet)) / small_scale
    # check it really is a four-sided sheet: the patch should fill the four-sided shape
    poly = makers.poly([tuple(p * small_scale) for p in corners])
    if abs(poly.area() - sheet.sum()) > 0.06 * sheet.sum():
        raise ValueError("I couldn't find the sheet's four corners: keep the whole sheet in the photo, flat, with nothing over its edges.")
    s01 = (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2
    s12 = (np.linalg.norm(corners[2] - corners[1]) + np.linalg.norm(corners[3] - corners[0])) / 2
    # (a photo taken a little at a slant changes the shape a bit, so it only counts as wrong when it looks more like
    # another paper size than the one chosen)
    got = max(s01, s12) / min(s01, s12)
    ratio = lambda w, h: max(w, h) / min(w, h)                     # noqa: E731
    want = ratio(paper_w, paper_h)
    nearest = min((abs(got - ratio(w, h)), name) for name, w, h in PAPERS.values())
    return corners, (0.0 if abs(got - want) <= nearest[0] + 0.01 * want else abs(got - want) / want)   # (A4 and A5 are near alike)


def straighten(im, corners, paper_w, paper_h):
    """The sheet cut out of the photo and made square-on: (picture at PPM pixels a mm, its width and height in mm).
    The sheet's longer edges in the photo stay its longer edges."""
    c = corners
    s01 = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
    s12 = np.linalg.norm(c[2] - c[1]) + np.linalg.norm(c[3] - c[0])
    long_, short = max(paper_w, paper_h), min(paper_w, paper_h)
    W, H = (long_, short) if s01 >= s12 else (short, long_)
    wp, hp = int(round(W * PPM)), int(round(H * PPM))
    dst = [(0, 0), (wp, 0), (wp, hp), (0, hp)]
    h = _homography(dst, [tuple(p) for p in c])                 # (from the straight picture back into the photo)
    coeffs = tuple((h / h[2, 2]).flatten()[:8])
    return im.transform((wp, hp), Image.PERSPECTIVE, coeffs, Image.BILINEAR), W, H


# ----------------------------------------------------------------------------
# Finding the tools
# ----------------------------------------------------------------------------
def tool_mask(flat):
    """Which pixels of the straightened sheet are tools: darker or more colourful than the paper right round them."""
    from scipy import ndimage
    a = np.asarray(flat, dtype=float) / 255.0
    hp, wp = a.shape[:2]
    # the paper's own colour everywhere: bright pixels over a wide area, so a tool or a gentle shadow doesn't count
    step = 8
    sm = a[::step, ::step]
    big = int(60 * PPM / step) | 1
    paper = np.stack([ndimage.percentile_filter(sm[..., i], 85, size=big) for i in range(3)], axis=2)
    paper = np.stack([ndimage.uniform_filter(paper[..., i], size=big // 2 | 1) for i in range(3)], axis=2)
    paper = np.stack([ndimage.zoom(paper[..., i], (hp / sm.shape[0], wp / sm.shape[1]), order=1) for i in range(3)], axis=2)
    paper = np.maximum(paper[:hp, :wp], 0.05)
    ratio = a / paper
    lo, hi = ratio.min(axis=2), ratio.max(axis=2)
    # how far from paper: darker, or coloured (a soft shadow is a little darker in every colour alike, so it stays paper);
    # cut half way, so a pixel that is half tool and half paper at a tool's edge goes either way evenly
    tools = np.maximum(1.0 - lo, hi - lo) > 0.3
    skip = int(round(EDGE_SKIP * PPM))
    inner = np.zeros_like(tools)
    inner[skip:-skip, skip:-skip] = True
    tools &= inner
    tools = ndimage.binary_opening(tools, iterations=2)
    tools = ndimage.binary_closing(tools, iterations=4)
    tools = ndimage.binary_fill_holes(tools)
    return tools, skip


def _outline(component, H_mm):
    """A flat shape in mm (x right, y up, from the sheet's bottom left corner) round one tool's pixels."""
    from skimage import measure
    padded = np.pad(component.astype(float), 2)
    rings = measure.find_contours(padded, 0.5)
    ring = max(rings, key=len)
    rows, cols = ring[:, 0] - 2, ring[:, 1] - 2
    pts = [(c / PPM, H_mm - r / PPM) for r, c in zip(rows, cols)]       # (PIL samples each pixel at its middle)
    cs = makers.poly(pts).simplify(0.08)
    return cs.offset(0.4, ROUND, circular_segments=16).offset(-0.4, ROUND, circular_segments=16)


def _axis(cs):
    """A tool's middle and the direction it lies along (from the spread of its outline's area)."""
    pts = np.vstack([np.asarray(p) for p in cs.to_polygons()])
    b = cs.bounds()
    xs = np.linspace(b[0], b[2], 60)
    ys = np.linspace(b[1], b[3], 60)
    gx, gy = np.meshgrid(xs, ys)
    cand = np.column_stack([gx.ravel(), gy.ravel()])
    inside = _inside(cand, [np.asarray(p) for p in cs.to_polygons()])
    use = cand[inside] if inside.sum() > 10 else pts
    mid = use.mean(axis=0)
    _, _, vt = np.linalg.svd(use - mid, full_matrices=False)
    return mid, vt[0]


def _inside(pts, polys):
    """Which points are inside the shape (even-odd over all its rings)."""
    res = np.zeros(len(pts), bool)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    for p in polys:
        q = np.roll(p, -1, axis=0)
        x1, y1, x2, y2 = p[:, 0][None], p[:, 1][None], q[:, 0][None], q[:, 1][None]
        cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 - y1 == 0, 1e-12, y2 - y1) + x1)
        res ^= (cross.sum(axis=1) % 2).astype(bool)
    return res


def size_along(cs, u):
    """(length along direction u, width across it) of a flat shape, mm."""
    pts = np.vstack([np.asarray(p) for p in cs.to_polygons()])
    v = np.array([-u[1], u[0]])
    a, b = pts @ u, pts @ v
    return float(a.max() - a.min()), float(b.max() - b.min())


@functools.lru_cache(maxsize=8)
def read_photo(path, stamp, paper):
    """Everything found in a photo: {"tools": [{"outline", "mid", "axis", "length", "width", "edge"}], "w", "h",
    "off" (how far the sheet's shape is from the paper chosen)}. Raises ValueError with a plain sentence."""
    from scipy import ndimage
    _, pw, ph = PAPERS[paper]
    im = _load(path)
    corners, off = find_paper(im, pw, ph)
    flat, W, H = straighten(im, corners, pw, ph)
    mask, skip = tool_mask(flat)
    lab, n = ndimage.label(mask)
    tools = []
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() / PPM ** 2 < SMALLEST:
            continue
        ys, xs = np.nonzero(comp)
        touches = ys.min() <= skip or xs.min() <= skip or ys.max() >= comp.shape[0] - skip - 1 or xs.max() >= comp.shape[1] - skip - 1
        cs = _outline(comp, H)
        if cs.is_empty() or cs.area() < SMALLEST:
            continue
        mid, u = _axis(cs)
        L, Wd = size_along(cs, u)
        if Wd < 2.0:
            continue                                               # (a crease or a pencil line on the paper)
        tools.append({"outline": cs, "mid": mid, "axis": u, "length": L, "width": Wd, "edge": bool(touches)})
    tools.sort(key=lambda t: (round(-t["mid"][1] / 40), t["mid"][0]))   # in reading order: top row first, left to right
    return {"tools": tools, "w": W, "h": H, "off": off}


# ----------------------------------------------------------------------------
# The tray
# ----------------------------------------------------------------------------
def _ray_exit(polys, p, d):
    """How far from p along direction d the shape's outermost edge is."""
    best = 0.0
    for q in polys:
        a, b = q, np.roll(q, -1, axis=0)
        e = b - a
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        ok = np.abs(den) > 1e-12
        w = a - p
        t = np.where(ok, (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / np.where(ok, den, 1), -1)
        s = np.where(ok, (w[:, 0] * d[1] - w[:, 1] * d[0]) / np.where(ok, den, 1), -1)
        hit = ok & (t > 0) & (s >= 0) & (s <= 1)
        if hit.any():
            best = max(best, float(t[hit].max()))
    return best


def notch_spot(tool, pocket, others, taken, r=NOTCH_R):
    """Where a tool's finger notch goes: beside its middle on the side with room first, then beside its quarter points,
    then at its ends. None if there is nowhere without breaking into another pocket or notch."""
    mid, u = tool["mid"], tool["axis"]
    v = np.array([-u[1], u[0]])
    polys = [np.asarray(p) for p in pocket.to_polygons()]
    L = tool["length"]
    tries = []
    for along in (0.0, 0.22, -0.22, 0.38, -0.38):
        for side in (v, -v):
            tries.append((mid + u * along * L, side))
    tries += [(mid, u), (mid, -u)]
    for p, d in tries:
        t = _ray_exit(polys, p, d)
        if t <= 0:
            continue
        c = p + d * (t + r * 0.35)
        disc = makers.circle(2 * r).translate((float(c[0]), float(c[1])))
        room = disc.offset(WALL, ROUND)
        if any(not (room ^ o).is_empty() for o in others) or any(not (room ^ o).is_empty() for o in taken):
            continue
        return c, disc
    return None


def notch_cut(c, r, top, bottom):
    """A round finger scoop: straight sides down from the top, then a rounded bowl (faces up, so no supports)."""
    depth = top - bottom
    bowl = min(r, depth * 0.8)
    ball = M.sphere(1.0, 48).scale((r, r, bowl)).translate((float(c[0]), float(c[1]), bottom + bowl))
    shaft = M.cylinder(1.0, r, r, 48).translate((float(c[0]), float(c[1]), top + 0.5))
    return M.batch_hull([ball, shaft])


def tray(tools, depth, border, room, soft=True, notches=True):
    """The tray (on the bed at z = 0, in the sheet's own mm), the pockets' flat shape, where the notches went, and how
    many tools ended up sharing a pocket."""
    top = FLOOR + depth
    each = [t["outline"].offset(room, ROUND, circular_segments=24) for t in tools]
    # smooth tight inside corners (so the tool drops in), and join pockets closer than a wall
    each = [p.offset(1.5, ROUND, circular_segments=24).offset(-1.5, ROUND, circular_segments=24) for p in each]
    pockets = makers.union(*each).offset(WALL / 2, ROUND).offset(-WALL / 2, ROUND)
    pockets = makers.union(*[q for q in pockets.decompose() if q.area() > 1.0])     # (no slivers left by the smoothing)
    parts = pockets.decompose()
    shared = sum(1 for q in parts if sum(1 for p in each if (q ^ p).area() > 1.0) > 1)
    spots, discs = [], []
    if notches:
        for t, p in zip(tools, each):
            own = [q for q in parts if not (q ^ p).is_empty()]
            others = [q for q in parts if (q ^ p).is_empty()]
            found = notch_spot(t, makers.union(*own) if own else p, others, discs)
            if found is not None:
                spots.append(found[0])
                discs.append(found[1])
            else:
                spots.append(None)
    holes = makers.union(pockets, *discs)
    b = holes.bounds()
    Wt, Dt = b[2] - b[0] + 2 * border, b[3] - b[1] + 2 * border
    outline = makers.rounded_rect(Wt, Dt, 8.0).translate(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    body = extrude(outline, top)
    body = body ^ M.batch_hull([extrude(outline.offset(-CHAMFER, ROUND), 0.01), extrude(outline, top + 1, CHAMFER)])
    cut = extrude(pockets, depth + 1.0, FLOOR)
    for c, d in zip(spots, discs):
        if c is not None:
            cut = cut + notch_cut(c, NOTCH_R, top, FLOOR + 0.8)
    body = body - cut
    if soft:
        body = makers.round_top(body, outline - holes, top, SOFT)
    else:                                   # (still take the sharp edge off the pockets' mouths, so tools go in easily)
        body = makers.round_top(body, outline - holes, top, 0.4)
    return body, outline, pockets, spots, shared


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def tool_tray(s, output, folder=None, bed=None):
    from . import calibrate, puzzle
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    room = fit + float(s["room"])                                 # your push fit plus a little: never scaled
    depth, border = float(s["depth"]), float(s["border"])
    paper = s["paper"] if s["paper"] in PAPERS else "a4"
    path = puzzle.picture_path(s["picture"], folder)
    if path is None:
        made.warnings.append("I couldn't find the photo. Choose it again; showing the example photo for now.")
        path = puzzle.SAMPLES / "tool_tray.png"
    try:
        found = read_photo(str(path), path.stat().st_mtime, paper)
    except (ValueError, OSError) as e:
        made.warnings.append(f"{e} Take the photo from straight above, with the whole sheet showing on a darker table. "
                             "Showing the example photo for now.")
        sample = puzzle.SAMPLES / "tool_tray.png"
        found = read_photo(str(sample), sample.stat().st_mtime, "a4")
    tools = found["tools"]
    if not tools:
        made.warnings.append("I couldn't see any tools on the sheet. Lay them on plain white paper, apart from each other, "
                             "with light from above.")
        return made
    if found["off"] > 0.0:
        made.warnings.append(f"The sheet doesn't look like {PAPERS[paper][0].split(' (')[0]} paper: check the paper size above "
                             "(the sizes come from it).")
    if any(t["edge"] for t in tools):
        made.warnings.append("A tool goes over the edge of the sheet, so its pocket is cut short. Keep every tool on the paper.")

    body, outline, pockets, spots, shared = tray(tools, depth, border, room, bool(s["soft"]), bool(s["notch"]))
    b = outline.bounds()
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    move = lambda m: m.translate((-cx, -cy, 0.0))                 # noqa: E731  (the tray in the middle of the bed)
    made.add(SLOTS["tray"], move(body), "Tray")
    shown = [(SLOTS["tray"], move(body), "Tray")]
    if s["show_tools"]:
        for t in tools:
            h = max(depth * 0.75, min(depth + 3.0, t["width"] * 0.55))    # (thin tools shown a little thick, so they read)
            shown.append((SLOTS["tools"], move(makers.soft_extrude(t["outline"], h, FLOOR + 0.05, 0.8)), "your tool (not printed)"))
        made.preview = shown
    made.view = 0.45

    Wt, Dt = b[2] - b[0], b[3] - b[1]
    lim = (bed[0] - 10, bed[1] - 10)
    if not ((Wt <= lim[0] and Dt <= lim[1]) or (Dt <= lim[0] and Wt <= lim[1])):
        made.warnings.append(f"The tray is {Wt:.0f} x {Dt:.0f} mm, bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed. "
                             "Lay the tools closer together, use a smaller sheet of paper, make the border smaller, "
                             "or take two photos and make two trays.")
    if shared:
        made.warnings.append("Some tools lie so close together on the paper that they share a pocket. Leave a finger's width "
                             "between them and take the photo again.")
    missed = sum(1 for c in spots if c is None) if s["notch"] else 0
    if missed:
        made.notes.append(f"{missed} tool{'s' if missed > 1 else ''} had no room for a finger notch beside {'them' if missed > 1 else 'it'}: "
                          "spread the tools out a little on the paper, or make the border bigger.")
    sizes = "; ".join(f"{t['length']:.0f} x {t['width']:.0f} mm" for t in tools)
    made.notes.append(f"Found {len(tools)} tool{'s' if len(tools) != 1 else ''} on the {PAPERS[paper][0].split(' (')[0]} sheet "
                      f"({sizes}). The tray is {Wt:.0f} x {Dt:.0f} x {FLOOR + depth:.1f} mm, with {depth:g} mm deep pockets.")
    made.notes.append(f"Each pocket is {room:.2f} mm bigger all round than its tool (your printer's push fit plus "
                      f"{float(s['room']):g} mm). Print one small tool's corner first if you want to check the fit; if it is "
                      "too snug, add a little more room.")
    made.notes.append("For the best photo: plain white paper on a darker table, taken from straight above (not at a slant) "
                      "in even light, every tool apart and inside the paper. Shiny metal or white tools can look like paper: "
                      "if one is missed, draw round it on the paper with a thick black marker, take the tool away and photograph "
                      "the drawing.")
    made.notes.append("Pocket depth: about two thirds of your thickest tool's height leaves enough to grab. "
                      "Print it flat on its back, as it comes, with no supports.")
    return made


# ----------------------------------------------------------------------------
# The built-in example photo (drawn here, so the tests know its true sizes)
# ----------------------------------------------------------------------------
# true sizes on the A4 sheet (mm): length along the tool x width across it, and its middle measured from the sheet's
# bottom left corner (x right, y up)
SAMPLE_TOOLS = {"screwdriver": {"size": (166.0, 26.0), "mid": (42.0, 297.0 - 117.0)},
                "pencil": {"size": (167.0, 8.0), "mid": (88.0, 297.0 - 115.5)},
                "scissors": {"size": (126.0, 60.0), "mid": (152.0, 297.0 - 93.0)},
                "tape": {"size": (62.0, 62.0), "mid": (150.0, 297.0 - 205.0)}}


def _draw_sheet(k):
    """The A4 sheet with the tools on it, `k` pixels to the mm, seen square-on (y down from the top left)."""
    im = Image.new("RGB", (round(210 * k), round(297 * k)), (246, 245, 240))
    P = lambda *xy: [v * k for v in xy]                                       # noqa: E731
    shade = Image.new("L", im.size, 0)
    sd = ImageDraw.Draw(shade)
    parts = []
    # screwdriver: handle 34-130, collar 130-136, shaft 136-194, tip 194-200 (166 long, 26 wide)
    parts.append(("rounded_rectangle", P(29, 34, 55, 130), (214, 72, 43), {"radius": 10 * k}))
    parts.append(("rectangle", P(33, 130, 51, 136), (40, 40, 44), {}))
    parts.append(("rectangle", P(39, 136, 45, 194), (140, 147, 153), {}))
    parts.append(("polygon", P(39, 194, 45, 194, 44, 200, 40, 200), (120, 126, 132), {}))
    # pencil: point 32-48, body 48-182, ferrule 182-192, eraser 192-199 (167 long, 8 wide)
    parts.append(("polygon", P(84, 48, 92, 48, 88, 32), (226, 196, 150), {}))
    parts.append(("rectangle", P(84, 48, 92, 182), (242, 190, 40), {}))
    parts.append(("rectangle", P(84, 182, 92, 192), (160, 165, 170), {}))
    parts.append(("rounded_rectangle", P(84, 191, 92, 199), (232, 120, 140), {"radius": 1.5 * k}))
    # scissors: blades 30-95, loops to 156 (126 long, 60 wide)
    parts.append(("polygon", P(147, 30, 151, 30, 154, 98, 143, 98), (150, 156, 162), {}))
    parts.append(("polygon", P(153, 30, 157, 30, 161, 98, 150, 98), (128, 134, 140), {}))
    parts.append(("polygon", P(146, 92, 158, 92, 170, 126, 134, 126), (30, 90, 170), {}))
    for x in (138, 166):
        parts.append(("ellipse", P(x - 16, 124, x + 16, 156), (30, 90, 170), {}))
    parts.append(("ellipse", P(149, 91, 155, 97), (60, 60, 64), {}))
    # tape measure: 62 across
    parts.append(("ellipse", P(119, 174, 181, 236), (240, 184, 28), {}))
    # a faint shadow first (each tool drawn over it), so the photo has the soft shadows a real one has
    for fn, xy, fill, kw in parts:
        getattr(sd, fn)([v + 1.2 * k for v in xy], fill=50, **kw)
    shade = shade.filter(ImageFilter.GaussianBlur(1.5 * k))
    im = Image.composite(Image.new("RGB", im.size, (205, 204, 198)), im, shade)
    d = ImageDraw.Draw(im)
    for fn, xy, fill, kw in parts:
        getattr(d, fn)(xy, fill=fill, **kw)
    # details inside the tools (they are still tool, so they don't change any outline)
    for y in range(44, 124, 8):
        d.rectangle(P(33, y, 51, y + 3), fill=(176, 52, 30))
    d.line(P(86.7, 48, 86.7, 182), fill=(222, 170, 30), width=max(1, round(0.6 * k)))
    d.line(P(89.3, 48, 89.3, 182), fill=(222, 170, 30), width=max(1, round(0.6 * k)))
    d.polygon(P(86.5, 36, 89.5, 36, 88, 32), fill=(50, 50, 55))
    for x in (138, 166):
        d.ellipse(P(x - 10, 130, x + 10, 150), fill=(246, 245, 240))         # the finger loops (paper shows through)
    d.ellipse(P(130, 185, 170, 225), fill=(60, 62, 66))
    d.ellipse(P(144, 199, 156, 211), fill=(200, 202, 205))
    return im


def draw_sample(out_path):
    """Draw the example photo: the sheet a little turned and seen slightly at a slant, on a dark wooden table, in light
    that is a touch brighter on the right."""
    Wp, Hp = 1600, 1200
    k = 6.0
    sheet = _draw_sheet(k)
    # the sheet's corners in the photo: turned 6 degrees, its far (top) edge a little narrower, 3.5 px to the mm
    sc, ang = 3.5, math.radians(6.0)
    local = [(-105 * 0.965, -148.5), (105 * 0.965, -148.5), (105, 148.5), (-105, 148.5)]
    ca, sa = math.cos(ang), math.sin(ang)
    quad = [(800 + sc * (x * ca - y * sa), 610 + sc * (x * sa + y * ca)) for x, y in local]
    src = [(0, 0), (sheet.width, 0), (sheet.width, sheet.height), (0, sheet.height)]
    h = _homography(quad, src)                                            # photo -> sheet pixels
    coeffs = tuple((h / h[2, 2]).flatten()[:8])
    warped = sheet.transform((Wp, Hp), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    mask = Image.new("L", sheet.size, 255).transform((Wp, Hp), Image.PERSPECTIVE, coeffs, Image.BILINEAR)
    # the table: dark walnut with a gentle grain
    yy, xx = np.mgrid[0:Hp, 0:Wp].astype(float)
    grain = 0.5 + 0.25 * np.sin(yy / 9.0 + 3 * np.sin(xx / 210.0)) + 0.15 * np.sin(yy / 2.7 + xx / 400.0)
    base = np.array([88, 62, 44], float)
    table = np.clip(base[None, None, :] * (0.85 + 0.3 * grain[..., None]), 0, 255).astype(np.uint8)
    photo = Image.fromarray(table)
    shadow = mask.filter(ImageFilter.GaussianBlur(14)).point(lambda v: int(v * 0.55))
    photo = Image.composite(Image.new("RGB", photo.size, (30, 22, 16)), photo, shadow.transform(
        shadow.size, Image.AFFINE, (1, 0, -8, 0, 1, -10)))
    photo = Image.composite(warped, photo, mask)
    light = np.clip(0.9 + 0.1 * xx / Wp, 0, 1)[..., None]
    photo = Image.fromarray(np.clip(np.asarray(photo, float) * light, 0, 255).astype(np.uint8))
    photo = photo.filter(ImageFilter.GaussianBlur(0.7))
    photo.save(out_path, optimize=True)
    return quad


def _join():
    makers.TEMPLATES["tool_tray"] = {
        "title": "Tool tray from a photo", "group": GROUP, "outputs": ["3d"], "build": tool_tray, "needs_folder": True,
        "about": "Lay your tools on a sheet of A4 or Letter paper and take a photo from straight above: the paper gives the "
                 "true size, and you get a tray or drawer insert with a snug pocket the shape of each tool and a finger notch "
                 "to lift it out. Prints flat with no supports.",
        "fields": [F("picture", "Photo of your tools on a sheet of paper (from straight above)", "picture", "sample:tool_tray"),
                   CHOICE("paper", "Paper size", "a4", {k: v[0] for k, v in PAPERS.items()}),
                   MM("room", "Extra room round each tool (on top of your push fit)", 0.6, 0.0, 3.0, step=0.1),
                   MM("depth", "Pocket depth", 15, 4, 40),
                   MM("border", "Border round the tools", 10, 5, 30),
                   CHECK("notch", "A finger notch beside each tool", True),
                   CHECK("soft", "Soft rounded top edges", True),
                   CHECK("show_tools", "Show the tools in their pockets (not printed)", True)]}


_join()
