"""Articulator - the picture puzzle maker (chunky kids' tray puzzles).

A picture (yours, or one ChatGPT made through the Codex app) becomes a tray puzzle:
- the picture's outline is found, leaving out the plain background round it,
- its colours are reduced to a few filaments,
- the big colour areas become pieces, then they are joined, or cut with soft wavy lines, until there are about as
  many as the difficulty asks for,
- small things (eyes, a smile, a nose) stay as coloured inlays on top of the pieces,
- a tray with a raised rim holds them, each piece a little smaller than its spot so it drops in and lifts out.

Everything here runs on this computer. Sizes are in mm.
"""
from __future__ import annotations

import functools
import math
import re
from pathlib import Path

import manifold3d
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage as ndi
from skimage import measure

from . import checks, colors

CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
PX = 4.0                                   # pixels per mm while the picture is worked out
SAMPLES = Path(__file__).resolve().parent / "puzzle_samples"
PIECES = {"easy": 6, "medium": 12, "hard": 20}
PICTURE_ENDINGS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
SMALLEST_PIECE = 15.0                      # mm across: smaller than this is fiddly even for older children
# a flat piece can slide into the small-parts cylinder end first, so a piece is only too big to swallow if it is wider
# than the cylinder even at its narrowest, or longer than the cylinder is deep (with 1.5 mm to spare for the fit gap)
SAFE_WIDE = checks.SMALL_ACROSS + 1.5
SAFE_LONG = checks.SMALL_DEEP + 1.5
INLAY_THINNEST = 0.8                       # mm: a colour patch narrower than this won't print cleanly
SPREAD_GAP = 4.0                           # mm between pieces on the printer's plate

NAMED = {"white": (245, 245, 245), "black": (25, 25, 25), "grey": (130, 130, 130), "red": (210, 30, 30), "orange": (240, 140, 30),
         "yellow": (245, 215, 40), "green": (60, 160, 60), "dark green": (25, 90, 45), "blue": (40, 90, 200),
         "light blue": (140, 190, 235), "purple": (130, 60, 170), "pink": (240, 150, 190), "brown": (150, 80, 30),
         "dark brown": (75, 40, 20), "tan": (245, 200, 145), "cream": (250, 240, 215)}


def colour_name(rgb) -> str:
    names = list(NAMED)
    lab = colors._lab(np.array([NAMED[n] for n in names], dtype=float))
    d = np.linalg.norm(lab - colors._lab(np.array([rgb], dtype=float))[0], axis=1)
    return names[int(np.argmin(d))]


# ----------------------------------------------------------------------------
# Finding the picture
# ----------------------------------------------------------------------------
def picture_path(value, folder):
    """Where a puzzle's picture lives: 'sample:reindeer' is a built-in one, anything else is in the project's pictures folder."""
    v = str(value or "").strip()
    if v.startswith("sample:"):
        name = v[7:]
        if re.fullmatch(r"[A-Za-z0-9_\-]+", name) and (SAMPLES / f"{name}.png").exists():
            return SAMPLES / f"{name}.png"
        return None
    if not v or not re.fullmatch(r"[A-Za-z0-9_\- .()]+", v) or v.startswith(".") or folder is None:
        return None
    p = Path(folder) / "pictures" / v
    return p if p.suffix.lower() in PICTURE_ENDINGS and p.exists() else None


def keep_picture(folder, file_name, data: bytes) -> str:
    """Keep a copy of a picture in the project's pictures folder, as a PNG. Never replaces a picture already there.
    Returns the name to use in the recipe. A file that isn't a picture is refused with a plain message.
    A drawing (.svg) is kept as it is, with a picture of it beside it."""
    import io
    from . import drawing
    if drawing.looks_like_svg(file_name, data):
        return drawing.keep_drawing(folder, file_name, data)
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        raise ValueError("I couldn't read that as a picture. Try a PNG or JPG file.") from None
    im = ImageOps.exif_transpose(im)
    if im.width < 64 or im.height < 64:
        raise ValueError("That picture is too small. Use one at least 300 pixels across.")
    im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
    if max(im.size) > 2000:
        im.thumbnail((2000, 2000), Image.LANCZOS)
    stem = re.sub(r"[^A-Za-z0-9_\- ]+", "", Path(str(file_name)).stem).strip()[:40] or "picture"
    pics = Path(folder) / "pictures"
    pics.mkdir(parents=True, exist_ok=True)
    name, n = f"{stem}.png", 2
    while (pics / name).exists():
        name, n = f"{stem}_{n}.png", n + 1
    im.save(pics / name)
    return name


def _foreground(rgba):
    """Which pixels are the picture rather than its plain background. Returns None if there's no plain background."""
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    if (alpha < 128).mean() > 0.02:                                   # a see-through background
        fg = alpha >= 128
    else:
        lab = colors._lab(rgba[..., :3].reshape(-1, 3)).reshape(h, w, 3)
        edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        back = np.median(edge, axis=0)
        if np.mean(np.linalg.norm(edge - back, axis=1) < 14) < 0.7:   # the edges aren't one plain colour
            return None
        near = np.linalg.norm(lab - back, axis=2) < 14
        ids, _ = ndi.label(near)
        touching = np.unique(np.concatenate([ids[0], ids[-1], ids[:, 0], ids[:, -1]]))
        fg = ~np.isin(ids, touching[touching > 0])
    fg = ndi.binary_fill_holes(fg)
    fg = ndi.binary_opening(fg, iterations=2)
    ids, n = ndi.label(fg)
    if n == 0:
        return None
    sizes = ndi.sum(fg, ids, range(1, n + 1))
    fg = np.isin(ids, np.nonzero(sizes >= sizes.max() * 0.05)[0] + 1)
    if not 0.03 < fg.mean() < 0.97:
        return None
    return fg


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _shape_mask(shape, h, w):
    """A plain shape filling an h x w picture: rectangle, rounded rectangle or circle."""
    y, x = np.mgrid[0:h, 0:w]
    if shape == "circle":
        r = min(h, w) / 2
        return (x + 0.5 - w / 2) ** 2 + (y + 0.5 - h / 2) ** 2 <= r * r
    if shape == "rounded":
        r = min(h, w) * 0.14
        dx = np.maximum(np.abs(x + 0.5 - w / 2) - (w / 2 - r), 0)
        dy = np.maximum(np.abs(y + 0.5 - h / 2) - (h / 2 - r), 0)
        return dx * dx + dy * dy <= r * r
    return np.ones((h, w), dtype=bool)


# ----------------------------------------------------------------------------
# Picture -> colour areas -> pieces (all on a grid of PX pixels per mm)
# ----------------------------------------------------------------------------
def _extent(ys, xs):
    """The narrowest and the widest the pixels reach, measured across in twelve directions (in pixels)."""
    pts = np.column_stack([xs, ys]).astype(float)
    spans = []
    for a in np.linspace(0, math.pi, 12, endpoint=False):
        p = pts @ np.array([math.cos(a), math.sin(a)])
        spans.append(p.max() - p.min() + 1.0)
    return min(spans), max(spans)


def _across(ys, xs):
    """The widest the pixels reach, measured across in eight directions (in pixels)."""
    pts = np.column_stack([xs, ys]).astype(float)
    best = 0.0
    for a in np.linspace(0, math.pi, 8, endpoint=False):
        p = pts @ np.array([math.cos(a), math.sin(a)])
        best = max(best, p.max() - p.min())
    return best + 1.0


def _lobes(mask):
    """Split one area where it pinches in, like an ear on a head: each round part (lobe) gets its own number, 0, 1, 2...
    Two lobes stay together unless the neck between them is clearly narrower than both."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = max(0, ys.min() - 2), ys.max() + 3, max(0, xs.min() - 2), xs.max() + 3
    sub_ = mask[y0:y1, x0:x1]
    dt = ndi.distance_transform_edt(sub_)
    peaks = peak_local_max(dt, min_distance=int(6 * PX), threshold_abs=7 * PX, labels=sub_.astype(int), exclude_border=False)
    out = np.zeros(mask.shape, dtype=np.int64)
    if len(peaks) < 2:
        return out
    markers = np.zeros(sub_.shape, dtype=np.int64)
    for i, (py, px) in enumerate(peaks, 1):
        markers[py, px] = i
    lab = watershed(-dt, markers, mask=sub_)
    thick = {i: dt[lab == i].max() * 2 for i in range(1, len(peaks) + 1)}
    # join lobes that meet along a wide edge (no real neck), widest edges first
    changed = True
    while changed:
        changed = False
        ids = [i for i in np.unique(lab) if i > 0]
        best = None
        for i in ids:
            mi = lab == i
            ring = ndi.binary_dilation(mi) & ~mi
            for j in np.unique(lab[ring]):
                if j <= 0 or j <= i:
                    continue
                # how thick the shape is where the two lobes meet, against the thinner lobe's thickest part
                neck = dt[mi & ndi.binary_dilation(lab == j)].max() * 2
                ratio = neck / min(thick[i], thick[j])
                if ratio > 0.75 and (best is None or ratio > best[0]):
                    best = (ratio, i, j)
        if best:
            _, i, j = best
            lab[lab == j] = i
            thick[i] = max(thick[i], thick[j])
            changed = True
    ids = [i for i in np.unique(lab) if i > 0]
    renum = np.zeros(lab.max() + 1, dtype=np.int64)
    for n, i in enumerate(ids):
        renum[i] = n
    out[y0:y1, x0:x1][sub_] = renum[lab[sub_]]
    return out


def _neighbours(pid, k):
    """Which pieces touch piece k, and how long the shared edge is (in pixels)."""
    m = pid == k
    ring = ndi.binary_dilation(m) & ~m
    vals = pid[ring]
    vals = vals[vals >= 0]
    if not len(vals):
        return {}
    ids, counts = np.unique(vals, return_counts=True)
    return dict(zip(ids.tolist(), counts.tolist()))


def _carve(mask, n, seed, blobs=None, wave=7.0):
    """Cut one part (an antler, a head) into n chunky pieces of about the same size. Pieces grow from centres spread
    evenly over the part; their borders get a soft random wave about `wave` mm deep. Eyes, noses (`blobs`) stay whole
    on one piece. Returns a map of 0..n-1 inside the mask (-1 outside)."""
    ys, xs = np.nonzero(mask)
    out = np.full(mask.shape, -1, dtype=np.int64)
    if n <= 1 or len(ys) < n * 4:
        out[mask] = 0
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub_ = mask[y0:y1, x0:x1]
    pts = np.column_stack([ys - y0, xs - x0]).astype(np.float64)
    rng = np.random.default_rng(seed)
    sample = pts[rng.choice(len(pts), min(len(pts), 6000), replace=False)]
    # centres far apart, then evened out (k-means)
    centres = [sample[0]]
    for _ in range(n - 1):
        d = np.min([((sample - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres.append(sample[int(np.argmax(d))])
    centres = np.array(centres)
    for _ in range(25):
        near = np.argmin(((sample[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
        centres = np.array([sample[near == k].mean(axis=0) if (near == k).any() else centres[k] for k in range(n)])
    # each spot goes to the nearest centre, the distance nudged by a smooth random field so borders wave
    h, w = sub_.shape
    yy, xx = np.mgrid[0:h, 0:w]
    best = np.full((h, w), np.inf)
    lab = np.zeros((h, w), dtype=np.int64)
    step = max(1, int(5 * PX))
    for k in range(n):
        coarse = rng.normal(size=(h // step + 3, w // step + 3))
        field = ndi.zoom(ndi.gaussian_filter(coarse, 1.0), step, order=3)[:h, :w]
        field = field / (np.abs(field).max() + 1e-9)
        cost = np.hypot(yy - centres[k][0], xx - centres[k][1]) + field * wave * PX
        better = cost < best
        best[better] = cost[better]
        lab[better] = k
    lab[~sub_] = -1
    if blobs is not None:
        kids, kn = ndi.label(blobs[y0:y1, x0:x1] & sub_)
        for kk, sl in enumerate(ndi.find_objects(kids), 1):
            if sl is None:
                continue
            blob = kids[sl] == kk
            vals = lab[sl][blob]
            lab[sl][blob] = np.bincount(vals[vals >= 0]).argmax()
    # each piece in one bit: stray crumbs go to the piece beside them
    for k in range(n):
        ids, m_ = ndi.label(lab == k)
        if m_ > 1:
            sizes = ndi.sum(np.ones_like(ids), ids, range(1, m_ + 1))
            lab[(ids > 0) & (ids != int(np.argmax(sizes)) + 1)] = -2
    lost = lab == -2
    if lost.any():
        _, (iy, ix) = ndi.distance_transform_edt(lab < 0, return_indices=True)
        lab[lost] = lab[iy[lost], ix[lost]]
        lab[~sub_] = -1
    out[y0:y1, x0:x1][sub_] = lab[sub_]
    return out


@functools.lru_cache(maxsize=4)
def analyse(path_str, stamp, size_mm, shape, n_colours, target, big, follow=False):
    """Work a picture out: colour areas, details and pieces. Cached, so changing thicknesses doesn't redo it.
    follow: cut along the colour areas too. Off, the pieces follow the picture's shape only (the colours are printed on
    top in multicolour), but small things (eyes, a nose) are still kept whole on one piece.
    Returns a dict of flat shapes (CrossSections, in mm, centred on 0, 0) and notes."""
    notes = []
    im = ImageOps.exif_transpose(Image.open(path_str)).convert("RGBA")
    im.thumbnail((900, 900), Image.LANCZOS)
    rgba = np.asarray(im)
    fg = None
    if shape == "subject":
        fg = _foreground(rgba)
        if fg is None:
            notes.append("I couldn't find a plain background round the picture, so the puzzle is a rounded rectangle. "
                         "A picture on a plain white background gives a puzzle shaped like the picture.")
            shape = "rounded"
    if shape == "subject":
        ys, xs = np.nonzero(fg)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    else:
        h, w = rgba.shape[:2]
        if shape == "circle":
            s = min(h, w)
            y0, x0 = (h - s) // 2, (w - s) // 2
            y1, x1 = y0 + s, x0 + s
        else:
            y0, y1, x0, x1 = 0, h, 0, w
    rgba = rgba[y0:y1, x0:x1]
    scale = size_mm * PX / max(rgba.shape[:2])
    W, H = max(8, round(rgba.shape[1] * scale)), max(8, round(rgba.shape[0] * scale))
    pad = int(4 * PX)
    img = Image.fromarray(rgba)
    if scale < 0.9:                                   # thin outlines would fade when shrunk: thicken the dark lines first
        img = Image.merge("RGBA", (*img.convert("RGB").filter(ImageFilter.MinFilter(3)).split(), img.getchannel("A")))
    img = img.resize((W, H), Image.LANCZOS)
    if shape == "subject":
        m = Image.fromarray((fg[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
        inside = np.asarray(m) > 127
        inside = ndi.binary_fill_holes(ndi.binary_opening(inside, structure=_disk(2)))
    else:
        inside = _shape_mask(shape, H, W)
    inside = np.pad(inside, pad)
    rgb = np.asarray(img.convert("RGB").filter(ImageFilter.MedianFilter(3)))
    rgb = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    HH, WW = inside.shape

    # the picture's colours, reduced to a few
    pix = rgb[inside].astype(float)
    labels, palette = colors.reduce(pix, np.ones(len(pix)), n_colours)
    L = np.full((HH, WW), -1, dtype=np.int64)
    L[inside] = labels

    # thin lines (outlines, a smile): a line between two colour areas melts into them; a line inside one area is a detail
    # a colour that is mostly lines (the black ink, or the in-between shade at the edges of the ink) counts lines up to
    # about 5 mm wide as lines; any other colour only loses its slivers, so small things like an eye's sparkle stay
    # outlines get thinner as the picture gets smaller, so these sizes follow the picture's size (set for a 160 mm puzzle)
    k_size = size_mm / 160.0
    small_r, line_r = max(1, int(round(1.2 * PX * min(1.0, k_size)))), max(2, int(round(2.5 * PX * k_size)))
    core = np.zeros_like(inside)
    for c in range(len(palette)):
        m = L == c
        wide = ndi.binary_opening(m, structure=_disk(line_r))
        if wide.sum() < 0.5 * m.sum() and m.sum() > 0.03 * inside.sum():
            # mostly lines, and plenty of them: ink. A thick spot where outlines meet is still outline; only ink
            # standing on its own (an eye) stays a solid area
            ids, n = ndi.label(m, structure=np.ones((3, 3)))
            if n:
                total = ndi.sum(np.ones_like(ids), ids, range(1, n + 1))
                solid = ndi.sum(wide, ids, range(1, n + 1))
                own = np.concatenate([[False], solid >= 0.5 * total])
                wide = wide & own[ids]
            core |= wide
        else:
            core |= ndi.binary_opening(m, structure=_disk(small_r))
    Lc = np.where(core, L, -2)
    Lc[~inside] = -1
    Z, P = L.copy(), L.copy()                      # Z: the colour each spot counts as for cutting; P: the colour shown on top
    speck = int(2.0 * PX * PX)                     # 2 mm2
    area_id = np.full((HH, WW), -1, dtype=np.int64)            # each solid colour area numbered on its own
    n_area = 0
    for c in range(len(palette)):
        ids, n = ndi.label(core & (L == c))
        area_id[ids > 0] = ids[ids > 0] + n_area - 1
        n_area += n
    area_id[~inside] = -5                                      # outside the picture
    # each thin line, with its soft edge, is judged as one thing
    ids, n = ndi.label(inside & ~core, structure=np.ones((3, 3)))
    sizes = ndi.sum(np.ones_like(ids), ids, range(1, n + 1)) if n else []
    for k, sl in enumerate(ndi.find_objects(ids) if n else [], 1):
        if sl is None or sizes[k - 1] < speck:
            continue
        y0_, y1_ = max(0, sl[0].start - 4), min(HH, sl[0].stop + 4)
        x0_, x1_ = max(0, sl[1].start - 4), min(WW, sl[1].stop + 4)
        box = (slice(y0_, y1_), slice(x0_, x1_))
        comp = ids[box] == k
        ring = ndi.binary_dilation(comp, iterations=3) & ~comp
        vals = area_id[box][ring]
        vals = vals[(vals >= 0) | (vals == -5)]
        if not len(vals):
            continue
        ids_near, counts = np.unique(vals, return_counts=True)
        best = int(np.argmax(counts))
        if ids_near[best] < 0:
            continue                               # round the edge of the picture: melted away below
        where = np.argwhere(area_id == ids_near[best])[0]
        top = int(L[where[0], where[1]])
        own = L[box][comp]
        if np.mean(own == top) >= 0.5 and counts[best] >= 0.5 * len(vals):
            mine = comp & (L[box] == top)
            Lc[box][mine] = top                    # just a thin corner of its own area
            area_id[box][mine] = ids_near[best]
            continue
        if counts[best] < 0.9 * len(vals):
            continue                               # an outline between areas: melted away below
        if _extent(*np.nonzero(comp))[1] < 8 * PX:
            continue                               # a short stray mark (a broken-off bit of outline): melted away below
        Lc[box][comp] = -3                         # a detail (a smile line) drawn inside one area
        Z[box][comp] = top
        area_id[box][comp] = ids_near[best]
    melt = (Lc == -2)
    if melt.any() and (Lc >= 0).any():
        # a line melts into whichever area is nearest on each side, so an outline between two areas of the same
        # colour (an ear and a head) still keeps them apart for cutting
        _, (iy, ix) = ndi.distance_transform_edt(Lc < 0, return_indices=True)
        Z[melt] = Lc[iy[melt], ix[melt]]
        P[melt] = Lc[iy[melt], ix[melt]]
        area_id[melt] = area_id[iy[melt], ix[melt]]
    Z[~inside] = -1
    P[~inside] = -1
    area_id[~inside] = -1
    # a shade that only ever shows as the soft edge of the ink isn't a colour to print: it goes to the colour beside it
    edge_only = [c for c in range(len(palette)) if (core & (L == c)).sum() < 0.05 * max(1, (L == c).sum())]
    if edge_only and len(edge_only) < len(palette):
        drop = np.isin(P, edge_only)
        _, (iy, ix) = ndi.distance_transform_edt(drop | (P < 0), return_indices=True)
        P[drop] = P[iy[drop], ix[drop]]
        P[~inside] = -1

    def swallowable(ys, xs):
        """Too small to be a piece: small enough to swallow (or, if that rule is off, fiddly)."""
        if len(ys) == 0:
            return True
        narrow, wide = _extent(ys, xs)
        if big:
            return narrow < SAFE_WIDE * PX and wide < SAFE_LONG * PX
        return wide < SMALLEST_PIECE * PX

    # small things sitting inside one area (eyes, an eye's sparkle, buttons) belong to it for cutting; they stay as
    # coloured inlays on top. Smallest first, so a sparkle joins its eye, then the eye joins the face.
    blobs = np.zeros_like(inside)                  # things too small to be pieces (eyes, a nose): no cut goes through them
    ids_all = [a_ for a_ in np.unique(area_id) if a_ >= 0]
    if not follow:
        boxes = ndi.find_objects(area_id + 1)
        for a_ in ids_all:
            sl = boxes[a_]
            if sl is None:
                continue
            m = area_id[sl] == a_
            if m.sum() >= 20 * PX * PX and swallowable(*np.nonzero(m)):
                blobs[sl] |= m
    boxes = ndi.find_objects(area_id + 1)
    for a_ in sorted(ids_all, key=lambda q: int((area_id == q).sum())):
        sl = boxes[a_]
        if sl is None:
            continue
        y0_, y1_ = max(0, sl[0].start - 3), min(HH, sl[0].stop + 3)
        x0_, x1_ = max(0, sl[1].start - 3), min(WW, sl[1].stop + 3)
        box = (slice(y0_, y1_), slice(x0_, x1_))
        m = area_id[box] == a_
        if not m.any() or not swallowable(*np.nonzero(m)):
            continue
        ring = ndi.binary_dilation(m, iterations=2) & ~m
        vals = area_id[box][ring]
        if not len(vals) or (vals < 0).mean() > 0.02:
            continue
        near, counts = np.unique(vals, return_counts=True)
        if counts.max() < 0.9 * len(vals):
            continue
        host = int(near[np.argmax(counts)])
        hy, hx = np.argwhere(area_id == host)[0]
        area_id[box][m] = host
        blobs[box] |= m
        Z[box][m] = Z[hy, hx]

    if not follow:                                 # the shape alone decides the pieces
        area_id, _ = ndi.label(inside)
        area_id = area_id - 1

    # the areas become pieces; crumbs smaller than 40 mm2 go to the area beside them
    pid = np.full((HH, WW), -1, dtype=np.int64)
    n_pid = 0
    tiny = int(40 * PX * PX)
    found = np.unique(area_id[area_id >= 0])
    lobed = np.full_like(area_id, -1)
    n_lobe = 0
    for a_ in found:
        m = area_id == a_
        if int(m.sum()) < 4 * tiny:
            lobed[m] = n_lobe
            n_lobe += 1
            continue
        lobes = _lobes(m)
        lobed[m] = lobes[m] + n_lobe
        n_lobe += int(lobes[m].max()) + 1
    for a_ in range(n_lobe):
        ids, n = ndi.label(lobed == a_)
        if not n:
            continue
        sizes = ndi.sum(np.ones_like(ids), ids, range(1, n + 1))
        for k in range(1, n + 1):
            m = ids == k
            if sizes[k - 1] < tiny:
                pid[m] = -2
            else:
                pid[m] = n_pid
                n_pid += 1
    pid[inside & (pid == -1)] = -2
    if n_pid == 0:
        pid[inside] = 0
        n_pid = 1
    lost = pid == -2
    if lost.any():
        _, (iy, ix) = ndi.distance_transform_edt(pid < 0, return_indices=True)
        pid[lost] = pid[iy[lost], ix[lost]]


    def too_small(k):
        ys, xs = np.nonzero(pid == k)
        return swallowable(ys, xs)

    def merge(k):
        near = _neighbours(pid, k)
        if not near:
            return False
        pid[pid == k] = max(near, key=near.get)
        return True

    joined = 0
    alive = lambda: [k for k in np.unique(pid) if k >= 0]          # noqa: E731
    for _ in range(400):                                             # small bits join the neighbour they share most edge with
        small = [k for k in alive() if too_small(k)]
        if not small or len(alive()) < 2:
            break
        k = min(small, key=lambda q: int((pid == q).sum()))
        noticeable = int((pid == k).sum()) >= 150 * PX * PX
        if noticeable:
            blobs |= pid == k
        if not merge(k):
            break
        joined += noticeable
    for _ in range(400):                                             # too many pieces: the smallest joins a neighbour
        ks = alive()
        if len(ks) <= target:
            break
        k = min(ks, key=lambda q: int((pid == q).sum()))
        if not merge(k):
            break
    # more pieces needed: share them out between the parts by size, then carve each part
    ks = alive()
    if len(ks) < target:
        areas = {k: int((pid == k).sum()) for k in ks}
        piece_px = (SAFE_WIDE * PX) ** 2 if big else (SMALLEST_PIECE * PX) ** 2
        most = {k: max(1, int(areas[k] / (1.15 * piece_px))) for k in ks}       # no smaller than allowed
        share = {k: 1 for k in ks}
        for _ in range(target - len(ks)):
            room = [k for k in ks if share[k] < most[k]]
            if not room:
                break
            k = max(room, key=lambda q: areas[q] / (share[q] + 1))
            share[k] += 1
        next_id = max(ks) + 1
        for i, k in enumerate(ks):
            if share[k] < 2:
                continue
            m = pid == k
            lab = _carve(m, share[k], seed=11 + i, blobs=blobs)
            for j in range(1, share[k]):
                pid[lab == j] = next_id
                next_id += 1
        for _ in range(400):                                         # any piece that came out too small joins a neighbour
            small = [k for k in alive() if too_small(k)]
            if not small or len(alive()) < 2:
                break
            if not merge(min(small, key=lambda q: int((pid == q).sum()))):
                break
    ks = alive()
    if joined and big:
        notes.append(f"I joined {joined} small bit{'s' if joined != 1 else ''} onto bigger pieces, so every piece is bigger than the small-parts size check (a size check only, not a safety test).")
    if len(ks) < target:
        notes.append(f"This picture made {len(ks)} pieces. I couldn't cut more without pieces getting too small: make the puzzle bigger for more.")

    # smooth the edges: each spot goes to whichever piece (or colour) is strongest round it
    def smoothed(lab_map, values, sigma):
        best = np.full(lab_map.shape, -1.0, dtype=np.float32)
        out = np.full(lab_map.shape, -1, dtype=np.int64)
        for v in values:
            f = ndi.gaussian_filter((lab_map == v).astype(np.float32), sigma)
            better = (f > best) & inside
            best[better] = f[better]
            out[better] = v
        return out

    # no spikes: thin points of a piece (where cut lines meet) go to the piece beside them
    for _ in range(2):
        spur = np.zeros_like(inside)
        for k in ks:
            m = pid == k
            spur |= m & ~ndi.binary_opening(m, structure=_disk(int(2.5 * PX)))
        if not spur.any():
            break
        pid[spur] = -2
        _, (iy, ix) = ndi.distance_transform_edt(pid < 0, return_indices=True)
        pid[spur] = pid[iy[spur], ix[spur]]
        pid[~inside] = -1
    ks = [k for k in np.unique(pid) if k >= 0]
    pid = smoothed(pid, ks, 1.3 * PX)                  # soft, flowing cut lines
    P = smoothed(P, range(len(palette)), 0.5 * PX)

    def to_cs(mask, sigma):
        f = ndi.gaussian_filter(mask.astype(np.float32), sigma) if sigma else mask.astype(np.float32)
        polys = [np.column_stack([c[:, 1] / PX, (HH - c[:, 0]) / PX]) for c in measure.find_contours(f, 0.5) if len(c) >= 4]
        if not polys:
            return CS()
        return CS(polys, manifold3d.FillRule.EvenOdd).simplify(0.02)

    outline = to_cs(inside, 1.5)
    b = outline.bounds()
    move = (-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2)
    outline = outline.translate(move)
    pieces, taken = [], CS()
    order = sorted(ks, key=lambda q: -int((pid == q).sum()))
    for k in order:
        m = pid == k
        cs = (to_cs(m, 1.5).translate(move) ^ outline) - taken
        parts = cs.decompose()
        if not parts:
            continue
        cs = max(parts, key=lambda p: p.area())
        taken = taken + cs if not taken.is_empty() else cs
        zc = Z[m]
        zc = zc[zc >= 0]
        main = int(np.bincount(zc).argmax()) if len(zc) else 0
        pieces.append({"shape": cs, "colour": main})
    regions = []
    for c in range(len(palette)):
        cs = to_cs(P == c, 1.2).translate(move) ^ outline
        regions.append(cs)
    return {"outline": outline, "pieces": pieces, "regions": regions,
            "palette": [colors.to_hex(p) for p in palette], "rgb": [list(map(float, p)) for p in palette], "notes": notes}


# ----------------------------------------------------------------------------
# Laying pieces out on the printer's plate
# ----------------------------------------------------------------------------
def _centre(cs):
    b = cs.bounds()
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _apart(shapes, gap):
    grown = [s.offset(gap / 2, ROUND, circular_segments=16) for s in shapes]
    boxes = [g.bounds() for g in grown]
    for i in range(len(grown)):
        for j in range(i + 1, len(grown)):
            a, b = boxes[i], boxes[j]
            if a[0] > b[2] or b[0] > a[2] or a[1] > b[3] or b[1] > a[3]:
                continue
            if not (grown[i] ^ grown[j]).is_empty():
                return False
    return True


def layout(shapes, bed, gap=SPREAD_GAP):
    """Where each piece goes on the plate: the puzzle spread out (so you can still see the picture), or packed in rows
    if spreading it won't fit. Returns a list of (dx, dy) moves and whether everything fits on the plate."""
    centres = [_centre(s) for s in shapes]
    for k in np.arange(1.0, 2.01, 0.05):
        moves = [tuple(c * (k - 1)) for c in centres]
        moved = [s.translate(m) for s, m in zip(shapes, moves)]
        if _apart(moved, gap):
            lo = np.min([m.bounds()[:2] for m in moved], axis=0)
            hi = np.max([m.bounds()[2:] for m in moved], axis=0)
            if hi[0] - lo[0] <= bed[0] - 10 and hi[1] - lo[1] <= bed[1] - 10:
                return moves, True
            break
    # rows, tallest first
    sizes = [np.array(s.bounds()) for s in shapes]
    order = sorted(range(len(shapes)), key=lambda i: -(sizes[i][3] - sizes[i][1]))
    width = bed[0] - 10
    x = y = row_h = 0.0
    spots = {}
    for i in order:
        w, h = sizes[i][2] - sizes[i][0], sizes[i][3] - sizes[i][1]
        if x > 0 and x + w > width:
            x, y, row_h = 0.0, y + row_h + gap, 0.0
        spots[i] = (x - sizes[i][0], -y - sizes[i][3])
        x += w + gap
        row_h = max(row_h, h)
    total_h = y + row_h
    moves = [spots[i] for i in range(len(shapes))]
    moved = [s.translate(m) for s, m in zip(shapes, moves)]
    lo = np.min([m.bounds()[:2] for m in moved], axis=0)
    hi = np.max([m.bounds()[2:] for m in moved], axis=0)
    shift = -(lo + hi) / 2
    moves = [(m[0] + shift[0], m[1] + shift[1]) for m in moves]
    return moves, total_h <= bed[1] - 10


# ----------------------------------------------------------------------------
# The template
# ----------------------------------------------------------------------------
def _extrude(cs, h, z=0.0):
    if cs is None or cs.is_empty() or h <= 0:
        return manifold3d.Manifold()
    return cs.extrude(float(h)).translate((0.0, 0.0, float(z)))


def _clean(cs, thinnest=INLAY_THINNEST, least_area=2.0):
    """A colour patch without the slivers too thin to print."""
    if cs.is_empty():
        return cs
    cs = cs.offset(-thinnest / 2, ROUND, circular_segments=16).offset(thinnest / 2, ROUND, circular_segments=16)
    return CS.compose([p for p in cs.decompose() if p.area() >= least_area]) if not cs.is_empty() else cs


def hugging(outline, width):
    """The tray's edge: `width` mm outside the picture's outline, hugging it closely (it dips in between antlers);
    only the sharpest inside corners are softened."""
    soft = min(1.5, width)
    return outline.offset(width + soft, ROUND, circular_segments=48).offset(-soft, ROUND, circular_segments=48)


def lip(outline, outer, z0, height, width, steps=5):
    """A thin raised lip round the pieces, between the outline and the tray's edge, with a rounded top."""
    from . import makers
    r = min(width / 2, height)
    out = makers.soft_extrude(outer - outline, height, z0, r, steps=9, finish=False)       # one smooth curve, no steps
    return out if not out.is_empty() else _extrude(outer - outline, height, z0)


def make(s, output, folder, made):
    """Fill `made` (a makers.Made) with the puzzle."""
    from . import calibrate, makers
    path = picture_path(s["picture"], folder)
    if path is None:
        made.warnings.append("I couldn't find the puzzle's picture. Choose a picture again.")
        path = SAMPLES / "reindeer.png"
    target = PIECES.get(s["difficulty"], 12)
    a = analyse(str(path), path.stat().st_mtime, float(s["size"]), s["shape"], int(s["colours"]), target, bool(s["big"]),
                bool(s.get("follow", False)))
    made.notes.extend(a["notes"])
    outline, regions, palette = a["outline"], a["regions"], a["palette"]
    pieces = a["pieces"]
    made.palette = palette
    rim = float(s["rim"])
    names = [colour_name(c) for c in a["rgb"]]

    if output == "laser":
        # the tray is two layers glued together: a floor, with a frame on top that holds the pieces; the pieces are cut
        # on their own, spread out (so no two pieces share a cut line)
        material, gap = float(s["material"]), float(s["laser_gap"])
        tray_outer = hugging(outline, max(rim, 6.0))          # a wooden frame thinner than 6 mm snaps
        frame = tray_outer - outline
        shapes = [p["shape"].offset(-gap, ROUND) if gap > 0 else p["shape"] for p in pieces]
        shapes = [max(sh.decompose(), key=lambda q: q.area()) for sh in shapes if not sh.is_empty()]
        w = tray_outer.bounds()[2] - tray_outer.bounds()[0]
        moves, _ = layout(shapes, (10_000.0, 10_000.0), gap=4.0)
        moved = [sh.translate(m) for sh, m in zip(shapes, moves)]
        lo = min(sh.bounds()[0] for sh in moved)
        shift = (tray_outer.bounds()[0] + 2 * (w + 10.0) - lo, 0.0)
        made.cut(tray_outer)                                           # sheet 1: the floor
        made.cut(frame.translate((w + 10.0, 0.0)))                     # sheet 2: the frame that goes on top
        dark, lines = [], []
        for p, sh, m in zip(pieces, shapes, moves):
            made.cut(sh.translate(m).translate(shift))                 # the pieces
            for c, reg in enumerate(regions):
                if c == p["colour"]:
                    continue
                patch = _clean(reg ^ sh)
                if patch.is_empty():
                    continue
                if s["details"] == "engrave" and colors._lab(np.array([a["rgb"][c]]))[0][0] < 40:
                    dark.append((patch, m))
                elif s["details"] != "none":
                    lines.append((patch, m))
        if dark:
            made.cut(makers.union(*[q.translate(m).translate(shift) for q, m in dark]), "engrave")
        for q, m in lines:
            made.cut(q.translate(m).translate(shift), "score")
        # to look at: the floor, the frame glued on it, the pieces sitting in the frame
        made.preview = [(1, _extrude(tray_outer, material), "floor"), (1, _extrude(frame, material, material), "frame")]
        made.preview += [(1, _extrude(sh.offset(-0.15, ROUND), material, material), f"piece {i + 1}") for i, sh in enumerate(shapes)]
        if dark:
            made.preview.append((2, _extrude(makers.union(*[q for q, _ in dark]), 0.15, 2 * material), "engrave"))
        for q, _ in lines:
            line = q.offset(0.25, ROUND) - q.offset(-0.25, ROUND)
            made.preview.append((3, _extrude(line, 0.12, 2 * material), "score"))
        made.notes.append(f"{len(shapes)} pieces. In the file, left to right: the tray floor, the frame, then the pieces. "
                          "Glue the frame on top of the floor to make the tray; the pieces drop into the frame.")
        made.notes.append(f"The pieces and the frame should be the same {material:g} mm material. The laser's own cut width "
                          "gives the pieces a little room; add an extra gap if they fit too tightly.")
        return made

    fit = float(calibrate.current().get("fit", 0.15))
    gap = fit + float(s["loose"])
    thick, floor, inlay = float(s["thick"]), float(s["floor"]), float(s["inlay"])
    depth = max(1.0, thick * float(s["lip_pct"]) / 100)          # the lip comes up this far on the pieces (3/4 to start)
    tray_slot = int(s["tray_slot"])
    tray_outer = hugging(outline, rim)
    tray = _extrude(tray_outer, floor) + lip(outline, tray_outer, floor, depth, rim)
    tray_parts = []
    if s["floor_art"] == "lines":
        inner = makers.union(*[p["shape"].offset(-0.6, ROUND) for p in pieces])
        groove = outline.offset(-1.2, ROUND) - inner
        tray = tray - _extrude(groove, 1.6, floor - 0.6)
    elif s["floor_art"] == "colours":
        tray = tray - _extrude(outline, 1.6, floor - 0.6)
        for c, reg in enumerate(regions):
            patch = _clean(reg)
            if not patch.is_empty():
                tray_parts.append((c + 1, _extrude(patch, 0.6, floor - 0.6), f"floor {names[c]}"))
    tray_parts.insert(0, (tray_slot, tray, "tray"))

    piece_objects = []
    for i, p in enumerate(pieces):
        sh = p["shape"].offset(-gap, ROUND, circular_segments=24)
        sh = max(sh.decompose(), key=lambda q: q.area()) if not sh.is_empty() else sh
        if sh.is_empty():
            continue
        top = thick - inlay
        inlays = []
        for c, reg in enumerate(regions):
            if c == p["colour"]:
                continue
            patch = _clean(reg ^ sh)
            if not patch.is_empty():
                inlays.append((c + 1, patch))
        body = _extrude(sh, thick)
        if inlays:
            body = body - _extrude(makers.union(*[q for _, q in inlays]), inlay + 1.0, top)
        soften = makers.round_cutter(sh, thick, 1.0)               # each piece's top edge rounded over, colours and all
        trim = (lambda sol: sol - soften) if not soften.is_empty() else (lambda sol: sol)
        parts = [(p["colour"] + 1, trim(body), f"piece {i + 1}")]
        parts += [(slot, part, f"piece {i + 1} {names[slot - 1]}") for slot, part in
                  ((slot, trim(_extrude(q, inlay, top))) for slot, q in inlays) if not part.is_empty()]
        piece_objects.append({"name": f"Piece {i + 1}", "parts": parts, "shape": sh})

    made.solids = list(tray_parts)                       # the picture: pieces sitting in the tray
    for obj in piece_objects:
        for slot, sol, name in obj["parts"]:
            made.solids.append((slot, sol.translate((0, 0, floor)), name))
    bed = s.get("_bed") or (256.0, 256.0, 256.0)
    moves, fits = layout([o["shape"] for o in piece_objects], bed)
    made.plates = [{"id": "tray", "title": "Tray", "objects": [{"name": "Tray", "parts": tray_parts}]},
                   {"id": "pieces", "title": "Pieces", "objects": [
                       {"name": o["name"], "parts": [(slot, sol.translate((m[0], m[1], 0)), name) for slot, sol, name in o["parts"]]}
                       for o, m in zip(piece_objects, moves)]}]
    if not fits:
        made.warnings.append("The pieces don't all fit on the printer's plate at once. Make the puzzle smaller, or print them in two goes.")
    used = sorted({slot - 1 for o in piece_objects for slot, _, _ in o["parts"]} | {slot - 1 for slot, _, _ in tray_parts[1:]})
    made.notes.append(f"The tray's lip is {rim:g} mm wide and comes {depth:g} mm up the {thick:g} mm pieces "
                      f"({float(s['lip_pct']):g}%), so they stand {thick - depth:g} mm above it for little fingers to lift.")
    made.notes.append(f"{len(piece_objects)} pieces, {thick:g} mm thick. Each piece is {gap:.2f} mm smaller all round than its spot "
                      f"(your push-fit gap {fit:.2f} mm plus {float(s['loose']):.2f} mm so it drops in and lifts out easily).")
    made.notes.append("Colours: " + ", ".join(f"filament {c + 1} {names[c]}" for c in used)
                      + f"; the tray is filament {tray_slot}. In Bambu Studio, choose the real filament for each number. "
                        "Print the tray and the pieces from their own files.")
    return made
