"""Split a model by colour (Post 47, Build list 58; 10 December 2026).

A coloured model from Tripo or Meshy (a GLB, or an OBJ with its picture) is cut into solid glue-together parts, one for
each patch of colour (a hat, a scarf, a coat, boots), so every part prints in one filament with no painting. Each cut is
a straight cut that follows the edge between two colours as closely as a flat cut can; the parts join with loose pegs
in holes (the owner's calibrated push fit, never scaled), each part lies flat on its biggest cut face, and a numbered
"where each part goes" sheet (a picture and plain-words steps) comes out with the files.

How a model is cut:
  1. Its colours are read from the file it came from (as the scenery tool does), grouped into 2-8 flat colours, and
     colours that look nearly the same are merged.
  2. The surface is split into patches of one colour. Patches smaller than the smallest part size (eyes, buttons) take
     the colour round them, and the sheet says to paint them.
  3. Smallest patch first, each patch is cut off with one flat cut for each edge it has (a hat: one, round its brim; a
     scarf: two, above and below). A cut only takes the pieces of the model that are mostly that colour (so a cut
     across a hat doesn't also take a raised arm). If a flat cut can't follow a patch's edge well (a wavy edge), the patch
     is left on its neighbour and the notes say so. Nothing here can crash the app: a failed cut is just not made.
  4. Each glued face gets one or two pegs where there is room, and every part is turned to lie on its biggest cut face.

Art direction: research/colour-parts-art-direction.md (ChatGPT). Your model file is never changed.
"""
from __future__ import annotations

import io
import math

import manifold3d
import numpy as np

from . import calibrate, colors, colour_worker, makers, models, project, repair, scenes, splitter
from .makers import CHOICE, MM, F, Made

GROUP = "Finish a model"
M = manifold3d.Manifold
CS = manifold3d.CrossSection
ADD = manifold3d.OpType.Add
FLOOR = 0.6                 # cut off the bottom so the model stands flat (mm)
EPS = 0.05                  # how far from a cut its face is looked at (mm)
SAME_COLOUR = 14.0          # colours closer than this (Lab) are one colour
MOST_PARTS = 24
SPECK = 6.0                 # a bit of colour smaller than this (mm2) is a speck, not worth a mention
SMOOTH = 4                  # rounds of calming a texture's speckle
GOOD_CUT = 0.6              # a cut must take at least this share of its colour, and be at least this much that colour
PEG_WALL = 1.2              # plastic kept round and past a peg hole (mm)
LEAN = 0.72                 # a face pointing down more steeply than this (45 degrees) is an overhang
JOINS = {"pegs": "Pegs in holes (the parts line up by themselves)", "glue": "Flat faces, just glue"}
COLOUR_COUNT = {str(n): f"{n} colours" for n in range(2, 9)}

# the demo when no coloured model is given (ChatGPT's palette: research/colour-parts-art-direction.md)
DEMO = {"snow": "#F3F0E8", "red": "#C9363E", "coal": "#25282A", "carrot": "#F47A28"}

# everyday colour names, for the notes and the sheet
NAMES = {"white": "#f2f2f2", "cream": "#efe3c2", "light grey": "#c8c8c8", "grey": "#8a8a8a", "dark grey": "#4a4a4a",
         "black": "#1e1e1e", "brown": "#7a4a2a", "tan": "#c8a27a", "red": "#c8302c", "dark red": "#7a1c1c",
         "pink": "#f0a0b4", "orange": "#f07a28", "yellow": "#f4d03f", "gold": "#c9a23a", "light green": "#9fd38a",
         "green": "#3a9a4a", "dark green": "#1f5a32", "light blue": "#9cc8ef", "blue": "#2f6fd0", "deep blue": "#2843c4", "navy": "#1f2f5a",
         "purple": "#7a4aa8", "skin": "#f1c7a5"}


def gap():
    return float(calibrate.current()["fit"])


def colour_name(hexcode):
    lab = colors._lab(np.array([colors.from_hex(hexcode)]))[0]
    names = list(NAMES)
    labs = colors._lab(np.array([colors.from_hex(NAMES[n]) for n in names]))
    return names[int(np.argmin(np.linalg.norm(labs - lab, axis=1)))]


# ----------------------------------------------------------------------------
# The coloured model
# ----------------------------------------------------------------------------
def _ellipsoid(r, at):
    return M.sphere(1.0, 72).scale(r).translate(at)


def demo_snowman():
    """A coloured snowman made from simple shapes, 120 mm tall, to show how the tool works when no coloured model is
    given: (solid, colour readings' points, their colours 0-255). ChatGPT's sizes, fitted so every colour edge is a flat ring."""
    def band(z0, z1, r, soft):
        prof = [(0, z0), (r - soft, z0), (r, z0 + soft), (r, z1 - soft), (r - soft, z1), (0, z1)]
        return CS([prof]).revolve(96)
    body = M.batch_boolean([_ellipsoid((29, 29, 25.5), (0, 0, 22.5)), _ellipsoid((24, 24, 19), (0, 0, 59)),
                            _ellipsoid((19.5, 19.5, 16.5), (0, 0, 87.5))], ADD).trim_by_plane((0, 0, 1), 0.0)
    hat = band(99.0, 103.0, 22.5, 1.2) + band(102.0, 120.0, 15.0, 1.5)
    scarf = band(66.0, 79.0, 17.5, 1.5)
    nose = M.cylinder(18.0, 4.0, 1.2, 48).rotate((90, 0, 0)).rotate((-8, 0, 0)).translate((0, -16.0, 89.0))
    dots = [M.cylinder(3.0, 3.0, 3.0, 32).rotate((90, 0, 0)).translate((0, y, z)) for z, y in ((50.0, -20.1), (61.0, -23.0))]
    dots += [M.cylinder(3.0, 2.2, 2.2, 24).rotate((90, 0, 0)).translate((x, -15.9, 94.0)) for x in (-6.0, 6.0)]
    shapes = [(body, DEMO["snow"]), (hat, DEMO["coal"]), (scarf, DEMO["red"]), (nose, DEMO["carrot"])] + [(d, DEMO["coal"]) for d in dots]
    shapes = [(s.as_original(), c) for s, c in shapes]
    ids = {s.original_id(): c for s, c in shapes}
    whole = M.batch_boolean([s for s, _ in shapes], ADD)
    mesh = whole.to_mesh()
    v = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    t = np.asarray(mesh.tri_verts, dtype=np.int64)
    rgb = np.zeros((len(t), 3), dtype=np.uint8)
    starts = np.asarray(mesh.run_index, dtype=np.int64) // 3
    for k, oid in enumerate(np.asarray(mesh.run_original_id)):
        rgb[starts[k]:starts[k + 1]] = colors.from_hex(ids.get(int(oid), DEMO["snow"]))
    return whole, v[t].mean(axis=1), rgb


def _colours_of(value, folder, solid):
    """The colour readings of a model from Tripo or Meshy, lined up with the solid as it was loaded (the same steps as
    scenes.own_colours). Plain-English ValueError if it has none."""
    orig = scenes.original_of(value, folder)
    if orig is None:
        raise ValueError("This model has no colours of its own to split by. Bring in a coloured model from Tripo or Meshy "
                         "(a GLB keeps its colours inside it).")
    try:
        points, rgb = colors.samples(orig, colors.find_picture(orig))
    except colors.NoColors as e:
        raise ValueError(f"{e} A GLB file from Tripo or Meshy carries its colours inside it.") from None
    turned = points @ np.asarray(repair.orientation_matrix(*repair.default_up_front(orig))).T
    b = solid.bounding_box()
    lo, hi = turned.min(axis=0), turned.max(axis=0)
    ratio = (np.array(b[3:]) - np.array(b[:3])) / np.maximum(hi - lo, 1e-9)
    if ratio.max() > 1.12 * ratio.min():
        raise ValueError("I couldn't line the model's colours up with it (it has been turned or reshaped since it was made).")
    turned = (turned - (lo + hi) / 2) * float(ratio.mean()) + (np.array(b[:3]) + np.array(b[3:])) / 2
    return turned, rgb


def coloured(s, folder):
    """The model at its size, standing flat in the middle of the bed, with its colour readings: (solid, points, rgb,
    is the demo). Plain-English ValueError if it can't be had."""
    value = str(s.get("model") or "")
    demo = value.startswith("sample:") or not value
    if demo:
        solid, points, rgb = demo_snowman()
    else:
        solid = models.load(value, folder)
        points, rgb = _colours_of(value, folder, solid)
    b = solid.bounding_box()
    k = float(s["height"]) / max(b[5] - b[2], 1e-6)
    shift = np.array([-k * (b[0] + b[3]) / 2, -k * (b[1] + b[4]) / 2, -k * b[2]])
    solid = colour_worker.lighter(solid.scale((k, k, k)).translate(tuple(shift)))
    points = points * k + shift
    if not demo:                                              # a sculpt's underside is rarely flat: take a thin slice off
        cut = sorted(solid.trim_by_plane((0, 0, 1), FLOOR).decompose(), key=lambda p: -p.volume())
        if cut:
            solid = cut[0].translate((0, 0, -FLOOR))
            points = points - np.array([0, 0, FLOOR])
    if not repair.manifold_ok(solid):
        raise ValueError("That model isn't a sealed solid, so it can't be cut. Open it with Make my model move first, so it gets repaired.")
    return solid, points, np.asarray(rgb), demo


# ----------------------------------------------------------------------------
# Colours on the surface, and patches of one colour
# ----------------------------------------------------------------------------
def _merge_close(labels, palette, areas):
    """Colours that look nearly the same become one (two shades of a coat's white)."""
    palette = [np.asarray(c, dtype=float) for c in palette]
    labels = labels.copy()
    while len(palette) > 1:
        lab = colors._lab(np.array(palette))
        d = np.linalg.norm(lab[:, None] - lab[None, :], axis=2) + np.eye(len(palette)) * 1e9
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        if d[i, j] > SAME_COLOUR:
            break
        i, j = min(i, j), max(i, j)
        wi, wj = areas[labels == i].sum(), areas[labels == j].sum()
        palette[i] = (palette[i] * wi + palette[j] * wj) / max(wi + wj, 1e-9)
        labels[labels == j] = i
        labels[labels > j] -= 1
        palette.pop(j)
    cover = np.bincount(labels, weights=areas, minlength=len(palette))
    order = np.argsort(-cover)
    rank = np.empty(len(palette), dtype=np.int64)
    rank[order] = np.arange(len(palette))
    return rank[labels], [palette[k] for k in order]


def surface_colours(solid, points, rgb, count):
    """Each triangle's colour number, and the colours (the one covering most first)."""
    from scipy.spatial import cKDTree
    verts, faces = repair.from_manifold(solid)
    mids = verts[faces].mean(axis=1)
    _, nearest = cKDTree(points).query(mids, k=3, workers=-1)
    raw = face_rgb = rgb[nearest].astype(np.float64).mean(axis=1)
    near = colors._neighbours(faces)                          # calm a painted texture's speckle before grouping colours:
    for _ in range(SMOOTH):                                   # each triangle takes in a little of its neighbours' colour
        nb = np.where((near >= 0)[:, :, None], face_rgb[np.maximum(near, 0)], face_rgb[:, None, :])
        face_rgb = 0.4 * face_rgb + 0.2 * nb.sum(axis=1)
    areas = colors.face_areas(verts, faces)
    labels, palette = colors.reduce(face_rgb, areas, int(count))
    labels = colors.tidy(labels, verts, faces, areas)
    used = np.unique(labels)                                  # each colour as the model shows it (not as calmed)
    labels = np.searchsorted(used, labels)
    palette = [np.average(raw[labels == k], axis=0, weights=areas[labels == k]) for k in range(len(used))]
    labels, palette = _merge_close(labels, palette, areas)
    return verts, faces, areas, labels, palette


def _patch_graph(faces, near, labels):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    same = (near >= 0) & (labels[np.maximum(near, 0)] == labels[:, None])
    rows = np.repeat(np.arange(len(faces)), 3)[same.ravel()]
    cols = near.ravel()[same.ravel()]
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(faces), len(faces)))
    return connected_components(graph, directed=False)[1]


def _borders(faces, near, patch, verts):
    """How long the edge between each two touching patches is: {(a, b): mm}."""
    a = np.repeat(np.arange(len(faces)), 3)
    b = near.ravel()
    ok = (b >= 0) & (patch[a] != patch[np.maximum(b, 0)])
    i0, i1 = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    length = np.linalg.norm(verts[i1] - verts[i0], axis=1)
    out = {}
    for pa, pb, ln in zip(patch[a[ok]], patch[b[ok]], length[ok]):
        out[(int(pa), int(pb))] = out.get((int(pa), int(pb)), 0.0) + float(ln)
    return out


def patches(verts, faces, areas, labels, smallest):
    """Patches of one colour, with the small ones folded into the patch they touch most. Returns (patch of each
    triangle, colour of each triangle, how many small bits were folded in by colour {colour: count})."""
    near = colors._neighbours(faces)
    labels = labels.copy()
    folded = {}
    for _ in range(60):
        patch = _patch_graph(faces, near, labels)
        n = int(patch.max()) + 1
        size = np.bincount(patch, weights=areas, minlength=n)
        too_many = n > MOST_PARTS
        border = _borders(faces, near, patch, verts)
        edge = np.zeros(n)
        for (a, _), ln in border.items():
            edge[a] += ln
        across = 4.0 * size / np.maximum(edge, 1e-9)          # about how wide it is (a disc's width, twice a stripe's)
        small = [p for p in np.argsort(size) if math.sqrt(size[p]) < smallest or (edge[p] > 0 and across[p] < smallest)]
        if too_many and not small:
            small = list(np.argsort(size)[:n - MOST_PARTS])
        if not small:
            return patch, labels, folded
        colour = np.zeros(n, dtype=np.int64)
        colour[patch] = labels
        changed = False
        for p in small:
            touching = [(ln, q) for (a, q), ln in border.items() if a == p and size[q] > size[p]]
            if not touching:
                continue
            q = max(touching)[1]
            if size[p] >= SPECK:                              # (specks along an edge aren't worth a mention)
                folded[int(colour[p])] = folded.get(int(colour[p]), 0) + 1
            labels[patch == p] = colour[q]
            changed = True
            if not too_many:
                continue
            break
        if not changed:
            return patch, labels, folded
    return _patch_graph(faces, near, labels), labels, folded


def _seams(p, patch, faces, near, verts):
    """The edges of patch p, each as a ring of points: [(points, length mm, the triangles just across it)], longest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    fidx = np.flatnonzero(patch == p)
    nb = near[fidx]
    other = (nb < 0) | (patch[np.maximum(nb, 0)] != p)
    rows, js = np.nonzero(other)
    if not len(rows):
        return []
    f = fidx[rows]
    across = nb[rows, js]
    a, b = faces[f, js], faces[f, (js + 1) % 3]
    used, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    ia, ib = inv[:len(a)], inv[len(a):]
    g = coo_matrix((np.ones(len(ia)), (ia, ib)), shape=(len(used), len(used)))
    n, comp = connected_components(g, directed=False)
    length = np.linalg.norm(verts[a] - verts[b], axis=1)
    out = []
    for k in range(n):
        here = comp[ia] == k
        ln = float(length[here].sum())
        if ln >= 3.0:
            out.append((verts[used[comp == k]], ln, across[here]))
    return sorted(out, key=lambda x: -x[1])


def _plane(points):
    """The flat cut that best follows a ring of points: (unit normal, offset, how far the ring strays from it in mm)."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    n = vt[-1] / np.linalg.norm(vt[-1])
    stray = float(np.sqrt(np.mean(((points - c) @ n) ** 2)))
    return n, float(n @ c), stray


# ----------------------------------------------------------------------------
# Cutting
# ----------------------------------------------------------------------------
class Owner:
    """Which solid each triangle of the coloured surface ended up in: by its own corners, which a flat cut never moves."""

    def __init__(self, verts, faces):
        self.verts, self.faces = verts, faces
        self.mids = verts[faces].mean(axis=1)

    @staticmethod
    def _key(pts):
        return [tuple(r) for r in np.round(np.asarray(pts, dtype=np.float64) * 1e3).astype(np.int64)]

    def split(self, face_ids, solids):
        if len(solids) == 1:
            return [face_ids]
        where = {}
        for k, s in enumerate(solids):
            v = np.asarray(s.to_mesh().vert_properties, dtype=np.float64)[:, :3]
            for key in self._key(v):
                where.setdefault(key, k)
        corners = self.faces[face_ids]
        votes = np.zeros((len(face_ids), len(solids)))
        for j in range(3):
            keys = self._key(self.verts[corners[:, j]])
            for i, key in enumerate(keys):
                k = where.get(key)
                if k is not None:
                    votes[i, k] += 1
        lost = votes.sum(axis=1) == 0
        if lost.any():                                       # (a corner moved): the nearest solid's surface instead
            from scipy.spatial import cKDTree
            d = []
            for s in solids:
                v = np.asarray(s.to_mesh().vert_properties, dtype=np.float64)[:, :3]
                d.append(cKDTree(v).query(self.mids[face_ids[lost]])[0])
            votes[np.flatnonzero(lost), np.argmin(np.array(d), axis=0)] = 1
        who = np.argmax(votes, axis=1)
        return [face_ids[who == k] for k in range(len(solids))]


def _join(parts):
    parts = [p for p in parts if not p.is_empty()]
    if not parts:
        return M()
    return parts[0] if len(parts) == 1 else M.batch_boolean(parts, ADD)


def cut_by_colour(solid, verts, faces, areas, patch, labels, smallest):
    """Cut the model into parts by its colour patches. Returns (pieces [{"solid", "faces", "colour", "planes"}],
    cuts [(normal, offset)], patches left on a neighbour [(colour, why)])."""
    owner = Owner(verts, faces)
    near = colors._neighbours(faces)
    n_patch = int(patch.max()) + 1
    size = np.bincount(patch, weights=areas, minlength=n_patch)
    colour = np.zeros(n_patch, dtype=np.int64)
    colour[patch] = labels
    all_faces = np.arange(len(faces))
    bits = [b for b in solid.decompose() if b.volume() > 0.5]
    pieces = [{"solid": b, "faces": f, "planes": []} for b, f in zip(bits, owner.split(all_faces, bits))]
    cuts, kept_on = [], []
    min_vol = max(1.0, 0.05 * smallest ** 3)
    body = int(np.argmax(size))
    for p in [int(q) for q in np.argsort(size) if q != body]:
        mine = patch == p
        at = [k for k, pc in enumerate(pieces) if mine[pc["faces"]].any()]
        if not at:
            continue
        k = max(at, key=lambda k: areas[pieces[k]["faces"][mine[pieces[k]["faces"]]]].sum())
        pc = pieces[k]
        p_area = areas[pc["faces"][mine[pc["faces"]]]].sum()
        if p_area >= 0.98 * areas[pc["faces"]].sum():
            continue                                          # already a part of its own
        try:
            got = _cut_patch(pc, mine, p, patch, faces, near, verts, areas, owner, min_vol)
        except Exception:                                     # noqa: BLE001 - a messy sculpt: leave this colour on its neighbour
            got = None
        if isinstance(got, str) or got is None:
            kept_on.append((int(colour[p]), got or "the cut there didn't work out"))
            continue
        part, rest, planes = got
        cuts += planes
        pieces[k:k + 1] = [part] + rest
    for pc in pieces:
        if len(pc["faces"]):
            pc["colour"] = int(np.argmax(np.bincount(labels[pc["faces"]], weights=areas[pc["faces"]])))
        else:
            pc["colour"] = int(colour[body])
    return pieces, cuts, kept_on


def _cut_patch(pc, mine, p, patch, faces, near, verts, areas, owner, min_vol):
    """Cut patch p off the piece it is on, with a flat cut along each of its edges. Returns (the new part, the rest as
    pieces, the cuts) or a plain reason it can't be cut cleanly."""
    rings = _seams(p, patch, faces, near, verts)
    if not rings:
        return "it has no edge to cut along"
    in_piece = np.zeros(len(faces), dtype=bool)
    in_piece[pc["faces"]] = True
    mids = owner.mids
    pf = pc["faces"][mine[pc["faces"]]]
    centre = np.average(mids[pf], axis=0, weights=areas[pf])
    planes, outlines = [], []
    p_area = areas[pf].sum()
    size = np.bincount(patch, weights=areas)
    for pts, ln, across in rings:
        if (~in_piece[across]).mean() > 0.5:                  # what was across this edge is already cut off
            continue
        if size[np.bincount(patch[across]).argmax()] < size[p]:
            continue                                          # a smaller patch on this one (a nose, a spot): it is cut on its own
        n, d, stray = _plane(pts)
        span = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max())
        if n @ centre < d:                                    # point the cut's normal towards the colour
            n, d = -n, -d
        wrong = areas[pf[mids[pf] @ n < d - 0.3]].sum()
        if wrong > min(0.05 * p_area, 0.5 * math.pi * span * span):
            continue                                          # a hole in this colour where something else sits (a nose)
        if stray > max(1.5, 0.25 * span):
            return "its edge isn't flat enough for a straight cut"
        R = turn_to(n, (0, 0, 1))
        flat = pc["solid"].transform(_m34(R))
        lo, hi = flat.slice(d - 2 * EPS).area(), flat.slice(d + 2 * EPS).area()
        d += 2 * EPS if hi < lo else -2 * EPS                 # just off the edge, on its narrow side (never along a flat face)
        planes.append((n, d))
        outlines.append((R, CS.hull_points((pts @ R.T)[:, :2]).offset(0.6 + 0.04 * span, splitter.ROUND, 2.0, 24)))
        if len(planes) >= 6:
            break
    if not planes:
        return "its edges aren't ones a straight cut can follow"
    got = _try_cut(pc, planes, None, mine, pf, areas, owner, min_vol)
    if isinstance(got, str) and len(planes) == 1:
        # a nose or a hand on a round body: the flat cut also takes a slice of the body round it, so cut only inside
        # the edge (the part keeps a short plug that sits in a matching dip in the body)
        plug = _try_cut(pc, planes, outlines[0], mine, pf, areas, owner, min_vol)
        if not isinstance(plug, str):
            return plug
    return got


def _in_shape(pts, shape):
    """Which of these points lie inside a flat shape (even-odd rule over its outlines)."""
    inside = np.zeros(len(pts), dtype=bool)
    x, y = pts[:, 0], pts[:, 1]
    for poly in shape.to_polygons():
        q = np.asarray(poly, dtype=float)
        for (x1, y1), (x2, y2) in zip(q, np.roll(q, -1, axis=0)):
            cross = (y1 > y) != (y2 > y)
            at = x1 + (y - y1) * (x2 - x1) / ((y2 - y1) if y2 != y1 else 1e-12)
            inside ^= cross & (x < at)
    return inside


def _try_cut(pc, planes, outline, mine, pf, areas, owner, min_vol):
    cand, removed = pc["solid"], []
    for n, d in planes:
        above, below = cand.split_by_plane(tuple(float(x) for x in n), float(d))
        if not below.is_empty():
            removed.append(below)
        cand = above
        if cand.is_empty():
            return "the cut missed it"
    if outline is not None:                                   # only what lies inside the edge, seen down the cut
        R, shape = outline
        n, d = planes[0]
        bb = pc["solid"].bounding_box()
        far = float(np.linalg.norm(np.array(bb[3:]) - np.array(bb[:3]))) + 10.0
        prism = shape.extrude(far).translate((0, 0, d - 1.0)).transform(_m34(R.T))
        outside = cand - prism
        cand = cand ^ prism
        if not outside.is_empty():
            removed.append(outside)
        if cand.is_empty():
            return "the cut missed it"
    comps = [c for c in cand.decompose() if c.volume() > 1e-3]
    if not comps:
        return "the cut missed it"
    # which side of the cuts each triangle's middle is on (its corners can be on both: a long thin triangle down a nose)
    mid = owner.mids[pc["faces"]]
    inside = np.ones(len(mid), dtype=bool)
    for n, d in planes:
        inside &= mid @ np.asarray(n) > d
    if outline is not None:
        R, shape = outline
        inside &= _in_shape((mid @ R.T)[:, :2], shape)
    split = owner.split(pc["faces"][inside], comps)
    take, leave = [], []
    for c, fs in zip(comps, split):
        total = areas[fs].sum()
        mine_a = areas[fs[mine[fs]]].sum()
        (take if total > 0 and mine_a > 0.5 * total else leave).append((c, fs))
    if not take:
        return "the cut missed it"
    part_faces = np.concatenate([fs for _, fs in take])
    got = areas[part_faces[mine[part_faces]]].sum()
    recall = got / max(areas[pf].sum(), 1e-9)
    precision = got / max(areas[part_faces].sum(), 1e-9)
    if recall < GOOD_CUT or precision < GOOD_CUT:
        return "its edge isn't flat enough for a straight cut"
    part = _join([c for c, _ in take])
    if part.volume() < min_vol:
        return "it is too small to be a part of its own"
    rest = _join([c for c, _ in leave] + removed)              # (joining along a cut leaves only flat slivers, dropped here;
    rest_bits = [b for b in rest.decompose() if b.volume() > 0.5]   # taking the part away would leave skins where they share a surface)
    if not rest_bits:
        return "it is the whole piece"
    rest_faces = np.setdiff1d(pc["faces"], part_faces)
    pieces = [{"solid": b, "faces": f, "planes": []} for b, f in zip(rest_bits, owner.split(rest_faces, rest_bits))]
    return {"solid": part, "faces": part_faces, "planes": planes, "plug": outline is not None}, pieces, planes


# ----------------------------------------------------------------------------
# Joints, pegs and laying each part flat
# ----------------------------------------------------------------------------
def turn_to(a, b):
    """The turn (3 x 3) that takes direction a onto direction b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        p = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(a, [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _m34(R, t=(0, 0, 0)):
    return np.hstack([np.asarray(R, float), np.asarray(t, float).reshape(3, 1)])


def joints(pieces, cuts):
    """Which parts are glued to which: [(part on the cut's side it points to, the other part, normal, offset, the shared
    face as a flat shape seen down the normal, its area)]."""
    found = {}
    for n, d in cuts:
        R = turn_to(n, (0, 0, 1))
        T = _m34(R)
        ups, downs = {}, {}
        for i, pc in enumerate(pieces):
            bb = pc["solid"].bounding_box()
            corners = np.array([[x, y, z] for x in (bb[0], bb[3]) for y in (bb[1], bb[4]) for z in (bb[2], bb[5])]) @ n
            if corners.min() > d + 0.5 or corners.max() < d - 0.5:
                continue
            flat = pc["solid"].transform(T)
            ups[i] = flat.slice(d + EPS)
            downs[i] = flat.slice(d - EPS)
        for a, sa in ups.items():
            if sa.is_empty():
                continue
            for b, sb in downs.items():
                if a == b or sb.is_empty():
                    continue
                shared = sa ^ sb
                area = shared.area()
                if area > 1.0 and area > found.get((a, b), (None,) * 5 + (0.0,))[5]:
                    found[(a, b)] = (a, b, n, d, shared, area)
    return list(found.values())


def thin_dips(pieces, found, wall=PEG_WALL):
    """Parts that plug into a dip (a nose on a round body) where the body under the dip keeps less than `wall` mm of
    plastic, so the dip could print through as a hole: [(plug part, body part, share of the floor that is missing)]."""
    out = []
    for a, b, n, d, shared, area in found:
        if not pieces[a].get("plug") or area < 1.0:
            continue
        R = turn_to(n, (0, 0, 1))
        floor = shared.extrude(wall).translate((0, 0, d - EPS - wall)).transform(_m34(R.T))
        vol = floor.volume()
        if vol <= 1e-6:
            continue
        missing = (floor - pieces[b]["solid"]).volume() / vol
        if missing > 0.15:
            out.append((a, b, round(missing, 2)))
    return out


def _peg_solid(r, L):
    """A loose peg lying along x with a flat side to print on, its ends chamfered (as the Model splitter's)."""
    prof = [(0, 0), (r - 0.4, 0), (r, 0.4), (r, L - 0.4), (r - 0.4, L), (0, L)]
    peg = CS([prof]).revolve(40).rotate((0, 90, 0))
    flat = r * 0.3
    peg = (peg ^ M.cube((L + 2, 2 * r + 2, 2 * r), True).translate((L / 2, 0, -r + flat + r))).translate((0, 0, r - flat))
    pb = peg.bounding_box()
    return peg.translate((-pb[0], -(pb[1] + pb[4]) / 2, -pb[2]))


def _spots(shared, r):
    """Where pegs could go on a glued face: the best spots first, then others round them."""
    out = []
    for region in sorted(shared.decompose(), key=lambda c: -c.area()):
        if region.area() < 4.0:
            continue
        try:
            best = splitter.peg_spots(region, r)
        except Exception:                                     # noqa: BLE001
            best = []
        out += best
        inner = region.offset(-(r + gap() + PEG_WALL), splitter.ROUND, 2.0, 24)
        for x, y in best[:1]:
            for k in range(8):
                a = k * math.pi / 4
                for dist in (2.4 * (r + gap()) + 1.0,):
                    q = (x + dist * math.cos(a), y + dist * math.sin(a))
                    if not inner.is_empty() and not (inner ^ CS.circle(0.05, 8).translate(q)).is_empty():
                        out.append(q)
    return out


def peg_holes(pieces, found, height):
    """Holes for loose pegs at each glued face. Returns ({piece: [hole solids]}, [(r, L, where, axis)] pegs, faces
    with no room for a peg)."""
    holes = {i: [] for i in range(len(pieces))}
    pegs, no_room = [], []
    radii = (2.5, 1.75) if height >= 70 else (1.75,)
    g = gap()
    for a, b, n, d, shared, _ in found:
        R = turn_to(n, (0, 0, 1))
        back = _m34(R.T)
        placed = 0
        for r in radii:
            hole_r = r + g
            for x, y in _spots(shared, r):
                if placed >= 2:
                    break
                for L in (12.0, 10.0, 8.0, 6.0):
                    deep = L / 2 + 0.5
                    up = M.cylinder(deep + 0.2, hole_r, hole_r, 32).translate((x, y, d - 0.2)).transform(back)
                    down = M.cylinder(deep + 0.2, hole_r, hole_r, 32).translate((x, y, d - deep)).transform(back)
                    room_up = M.cylinder(deep + PEG_WALL, hole_r + PEG_WALL, hole_r + PEG_WALL, 32).translate((x, y, d + 0.1)).transform(back)
                    room_dn = M.cylinder(deep + PEG_WALL, hole_r + PEG_WALL, hole_r + PEG_WALL, 32).translate((x, y, d - 0.1 - deep - PEG_WALL)).transform(back)
                    ok = True
                    for i, room in ((a, room_up), (b, room_dn)):
                        if (room - pieces[i]["solid"]).volume() > 0.02 * room.volume():
                            ok = False
                            break
                        if any((room ^ h).volume() > 1e-3 for h in holes[i]):
                            ok = False
                            break
                    if ok:
                        holes[a].append(up)
                        holes[b].append(down)
                        axis = R.T @ np.array([0, 0, 1.0])
                        pegs.append((r, L, R.T @ np.array([x, y, d]), axis))
                        placed += 1
                        break
            if placed:
                break
        if not placed:
            no_room.append((a, b))
    return holes, pegs, no_room


def lay_flat(solid, faces_out, stands_on_floor):
    """Turn a part to lie on its biggest flat face: faces_out is [(area, direction out of the part)]. A part that
    stood on the bed in the model may stand as it is. Returns (laid part, how)."""
    options = sorted(faces_out, key=lambda f: -f[0])
    if stands_on_floor:                                       # a body standing on its own feet stays standing, unless a cut
        foot = solid.slice(0.2).area()                        # face is much bigger than its feet
        options.append((2.0 * foot, np.array([0, 0, -1.0])))
        options.sort(key=lambda f: -f[0])
    for area, out in options:
        R = turn_to(out, (0, 0, -1))
        laid = solid.transform(_m34(R))
        bb = laid.bounding_box()
        foot = laid.slice(bb[2] + 0.2).area()
        if foot >= 0.6 * area / (2.0 if out[2] < -0.999 and stands_on_floor else 1.0):
            return laid.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2])), ("stands" if out[2] < -0.999 and stands_on_floor else "cut")
    bb = solid.bounding_box()
    return solid.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2])), "stands"


def steep_share(solid):
    """How much of a part's surface hangs down more steeply than 45 degrees (not counting what sits on the bed)."""
    v, f = repair.from_manifold(solid)
    if not len(f):
        return 0.0
    tri = v[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(nrm, axis=1)
    nz = nrm[:, 2] / np.maximum(area, 1e-12)
    low = tri[:, :, 2].max(axis=1) < 0.3
    bad = (nz < -LEAN) & ~low
    return float(area[bad].sum() / max(area.sum(), 1e-9))


# ----------------------------------------------------------------------------
# The whole split, and the words
# ----------------------------------------------------------------------------
def where_words(bb, whole):
    """Where a part is on the model, in plain words: "at the top", "near the bottom, at the front"..."""
    mid = np.array([(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2])
    lo, hi = np.array(whole[:3]), np.array(whole[3:])
    f = (mid - lo) / np.maximum(hi - lo, 1e-6)
    words = ["at the bottom", "near the bottom", "in the middle", "near the top", "at the top"][min(4, int(f[2] * 5))]
    side = []
    if f[1] < 0.3:
        side.append("at the front")
    elif f[1] > 0.7:
        side.append("at the back")
    if f[0] < 0.3:
        side.append("on the left")
    elif f[0] > 0.7:
        side.append("on the right")
    return ", ".join([words] + side)


def plan(s, folder=None):
    """Everything about the split, before it is laid out to print: a dict, or ValueError in plain words."""
    solid, points, rgb, demo = coloured(s, folder)
    verts, faces, areas, labels, palette = surface_colours(solid, points, rgb, int(s["colours"]))
    smallest = float(s["smallest"])
    patch, labels, folded = patches(verts, faces, areas, labels, smallest)
    notes = []
    try:
        pieces, cuts, kept_on = cut_by_colour(solid, verts, faces, areas, patch, labels, smallest)
    except Exception:                                         # noqa: BLE001 - never crash on a messy sculpt
        pieces, cuts, kept_on = [{"solid": solid, "faces": np.arange(len(faces)), "planes": [], "colour": 0}], [], []
        notes.append("I couldn't cut this model up by its colours (its shape is too tangled there), so it is one part. "
                     "Try fewer colours or a bigger smallest part.")
    # the body is the biggest part; the rest are numbered in the order they go on
    pieces.sort(key=lambda pc: -pc["solid"].volume())
    found = joints(pieces, cuts) if len(pieces) > 1 else []
    order, seen = [0], {0}
    links = []
    k = 0
    while k < len(order):
        i = order[k]
        for a, b, n, d, shared, area in found:
            for me, other, sign in ((a, b, 1.0), (b, a, -1.0)):
                if me == i and other not in seen:
                    seen.add(other)
                    order.append(other)
                    links.append((other, i))
        k += 1
        if k == len(order) and len(order) < len(pieces):
            rest = [j for j in range(len(pieces)) if j not in seen]
            order.append(rest[0])
            seen.add(rest[0])
    number = {i: n + 1 for n, i in enumerate(order)}
    return {"solid": solid, "palette": palette, "pieces": pieces, "order": order, "number": number, "joints": found,
            "links": links, "folded": folded, "kept_on": kept_on, "notes": notes, "demo": demo, "verts": verts, "faces": faces,
            "labels": labels, "areas": areas}


def colour_parts(s, output, folder=None, bed=None):
    made = Made()
    bed = tuple(bed or (256.0, 256.0, 256.0))
    try:
        p = plan(s, folder)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    except Exception:                                         # noqa: BLE001 - never crash the app on a messy sculpt
        made.warnings.append("Something in this model's shape stopped me cutting it by colour. Try fewer colours, a bigger "
                             "smallest part, or repair the model again (Home, then Make my model move).")
        return made
    pieces, order, number, found = p["pieces"], p["order"], p["number"], p["joints"]
    hexes = [colors.to_hex(c) for c in p["palette"]]
    names = [colour_name(h) for h in hexes]
    made.palette = hexes[:8] + list(colors.SLOT_COLORS[len(hexes[:8]):8])
    whole_bb = p["solid"].bounding_box()
    H = whole_bb[5] - whole_bb[2]
    if p["demo"]:
        made.notes.append("The built-in samples have no colours of their own, so this shows a coloured snowman to show how "
                          "it works. Pick your own coloured model from Tripo or Meshy (a GLB keeps its colours).")
    made.notes += p["notes"]

    # pegs
    pegs, no_room = [], []
    holes = {i: [] for i in range(len(pieces))}
    if s["join"] == "pegs" and found:
        try:
            holes, pegs, no_room = peg_holes(pieces, found, H)
        except Exception:                                     # noqa: BLE001
            holes, pegs, no_room = {i: [] for i in range(len(pieces))}, [], [(a, b) for a, b, *_ in found]
    finished = []
    for i, pc in enumerate(pieces):
        part = pc["solid"]
        if holes[i]:
            try:
                cut = part - _join(holes[i])
                if repair.manifold_ok(cut):
                    part = cut
            except Exception:                                 # noqa: BLE001
                pass
        finished.append(part)

    # each part's flat faces, as directions out of it
    faces_out = {i: [] for i in range(len(pieces))}
    for a, b, n, d, shared, area in found:
        faces_out[a].append((area, -np.asarray(n)))
        faces_out[b].append((area, np.asarray(n)))
    laid, steep = {}, []
    for i, part in enumerate(finished):
        on_floor = part.bounding_box()[2] < 0.05
        try:
            laid[i], _ = lay_flat(part, faces_out[i], on_floor)
        except Exception:                                     # noqa: BLE001
            bb = part.bounding_box()
            laid[i] = part.translate((0, 0, -bb[2]))
        if steep_share(laid[i]) > 0.04:
            steep.append(number[i])

    # how it shows: the parts where they go, pulled apart along their cuts
    push = {order[0]: np.zeros(3)}
    step = 8.0 + 0.08 * H
    for child, parent in p["links"]:
        way = np.zeros(3)
        for a, b, n, *_ in found:
            if (a, b) == (child, parent):
                way = np.asarray(n)
            elif (a, b) == (parent, child):
                way = -np.asarray(n)
        push[child] = push.get(parent, np.zeros(3)) + way * step
    made.preview = []
    for i in order:
        slot = pieces[i]["colour"] + 1
        made.preview.append((slot, finished[i].translate(tuple(push.get(i, np.zeros(3)))), f"part {number[i]}"))
    made.view = 1.0

    # onto plates, one colour to a plate (so a one-colour printer just changes spool between plates)
    made.plates = []
    by_colour = {}
    for i in order:
        by_colour.setdefault(pieces[i]["colour"], []).append(i)
    peg_kinds = {}
    for r, L, *_ in pegs:
        peg_kinds[(r, L)] = peg_kinds.get((r, L), 0) + 1
    for c in sorted(by_colour):
        items = [{"id": f"part {number[i]}", "solids": [laid[i]], "qty": 1, "colored": [(c + 1, laid[i])]} for i in by_colour[c]]
        if c == pieces[order[0]]["colour"]:
            for (r, L), qty in sorted(peg_kinds.items()):
                peg = _peg_solid(r, L)
                items.append({"id": f"peg {2 * r:g} x {L:g} mm", "solids": [peg], "qty": qty + 1, "colored": [(c + 1, peg)]})
        plates = project.pack(items, bed)
        for k, plate in enumerate(plates):
            objs = [{"name": o["name"], "parts": [(slot, sol, o["name"]) for slot, sol in o["colored"]]} for o in plate["colored"]]
            title = f"{names[c].capitalize()} (filament {c + 1})" + (f", plate {k + 1}" if len(plates) > 1 else "")
            made.plates.append({"id": f"plate{len(made.plates) + 1}", "title": title, "objects": objs})
    made.solids = [part for plate in made.plates for o in plate["objects"] for part in o["parts"]]

    # the words
    lines = part_lines(p, names, whole_bb)
    steps = step_lines(p, names, pegs, found, s["join"], no_room)
    made.notes.append(f"Cut into {len(pieces)} part{'s' if len(pieces) != 1 else ''} in {len(by_colour)} colour"
                      f"{'s' if len(by_colour) != 1 else ''}, each part in one colour, so there is nothing to paint.")
    made.notes += lines + steps
    folded = sum(p["folded"].values())
    if folded:
        count = {}
        for c, n in p["folded"].items():
            if c < len(names):
                count[names[c]] = count.get(names[c], 0) + n
        what = ", ".join(f"{n} {k}" for k, n in count.items())
        made.notes.append(f"{folded} small bit{'s were' if folded != 1 else ' was'} too small to be a part ({what}), so "
                          f"{'they print' if folded != 1 else 'it prints'} in the colour round {'them' if folded != 1 else 'it'}. "
                          "Paint them, or draw them on with a paint pen. Make the smallest part smaller to cut them out.")
    kept = [(c, why) for c, why in p["kept_on"] if c < len(names)]
    if len(kept) == 1:
        c, why = kept[0]
        made.notes.append(f"A {names[c]} patch stays part of the piece it sits on ({why}). Paint it, or try fewer colours.")
    elif kept:
        count = {}
        for c, _ in kept:
            count[names[c]] = count.get(names[c], 0) + 1
        made.notes.append(f"{len(kept)} patches of colour ({', '.join(f'{n} {k}' for k, n in count.items())}) stay part of the "
                          "piece they sit on, because a straight cut can't follow their edges. Paint them, or try fewer colours.")
    if s["join"] == "pegs":
        if pegs:
            made.notes.append(f"{len(pegs)} peg{'s' if len(pegs) != 1 else ''} line the parts up (one spare of each size is on the "
                              f"plate). The holes are {gap():g} mm bigger all round than the pegs (your push fit); that "
                              "stays the same whatever size you make it.")
        if no_room:
            made.notes.append(f"{len(no_room)} glued face{'s are' if len(no_room) != 1 else ' is'} too small or thin for a peg: "
                              "just glue {}.".format("those" if len(no_room) != 1 else "that one"))
    made.notes.append("Each part lies flat on its biggest cut face (or stands on its own feet), ready to print. Use superglue or a plastic glue; "
                      "push the pegs in first, then glue the faces.")
    if steep:
        made.notes.append(f"Part{'s' if len(steep) != 1 else ''} {', '.join(map(str, sorted(steep)))} "
                          f"{'have' if len(steep) != 1 else 'has'} steep overhangs from the model's own shape: turn on "
                          "supports for those (tree supports leave the fewest marks).")
    made.notes.append("Your model file isn't changed: these are new files.")
    if len(by_colour) > 4:
        made.notes.append(f"It uses {len(by_colour)} colours. Each plate is one colour, so print them one plate at a time.")
    try:
        thin = thin_dips(pieces, found)
    except Exception:                                         # noqa: BLE001 - a check must never stop the parts
        thin = []
    for a, b, missing in thin:
        made.warnings.append(f"Part {number[a]} ({names[pieces[a]['colour']]}) sits in a dip in part {number[b]}, and the plastic "
                             f"under that dip is thinner than {PEG_WALL:g} mm, so it may print with a hole there. Look at part "
                             f"{number[b]} in the slicer, or make the smallest part bigger so that colour stays painted on.")
    too_big = [number[i] for i in range(len(pieces)) if _too_big(laid[i], bed)]
    if too_big:
        made.warnings.append(f"Part{'s' if len(too_big) != 1 else ''} {', '.join(map(str, sorted(too_big)))} "
                             f"{'are' if len(too_big) != 1 else 'is'} bigger than your printer. Make the model smaller.")
    try:
        sheet = sheet_picture(p, made.preview, hexes, names, lines, steps)
        made.extra_files.append(("where each part goes.png", sheet, "A numbered picture of where each part goes"))
    except Exception:                                         # noqa: BLE001 - the parts matter more than the picture
        pass
    made.extra_files.append(("where each part goes.txt", ("Where each part goes\n\n" + "\n".join(lines + [""] + steps) + "\n").encode("utf-8"),
                             "Where each part goes, in words"))
    return made


def _too_big(part, bed):
    bb = part.bounding_box()
    w, d = sorted((bb[3] - bb[0], bb[4] - bb[1]))
    return d > max(bed[0], bed[1]) - 10 or w > min(bed[0], bed[1]) - 10 or bb[5] - bb[2] > bed[2]


def part_lines(p, names, whole_bb):
    out = []
    for i in p["order"]:
        pc = p["pieces"][i]
        n = p["number"][i]
        what = "the main body" if n == 1 else where_words(pc["solid"].bounding_box(), whole_bb)
        out.append(f"Part {n}: {names[pc['colour']]} (filament {pc['colour'] + 1}), {what}.")
    return out


def step_lines(p, names, pegs, found, join, no_room=()):
    out = []
    num, pieces = p["number"], p["pieces"]
    bare = {frozenset(pair) for pair in no_room}
    for k, (child, parent) in enumerate(p["links"]):
        a, b = num[child], num[parent]
        pegged = join == "pegs" and pegs and frozenset((child, parent)) not in bare
        out.append(f"Step {k + 1}: glue part {a} ({names[pieces[child]['colour']]}) onto part {b} "
                   f"({names[pieces[parent]['colour']]})" + (", pegs first" if pegged else "") + ".")
    joined = {c for c, _ in p["links"]} | {p["order"][0]}
    for i in p["order"]:
        if i not in joined:
            out.append(f"Part {num[i]} isn't glued to anything: it was a separate bit in your model.")
    if out:
        out.append("Match the numbers. Try the fit first. Then glue.")
    return out


# ----------------------------------------------------------------------------
# The "where each part goes" sheet
# ----------------------------------------------------------------------------
PAPER = (255, 255, 255)
INK = (43, 45, 48)
GUIDE = (186, 208, 232)


def _draw_parts(shown, palette, size):
    """The parts drawn in their colours, from the front and a little above, with where each part's middle shows."""
    from PIL import Image, ImageDraw
    from . import buildsheet
    R = buildsheet._view_matrix(-28.0, 18.0)
    tris, cols, owner = [], [], []
    for k, (slot, solid, name) in enumerate(shown):
        s2 = solid.simplify(0.15) if solid.num_tri() > 20000 else solid
        v, f = repair.from_manifold(s2)
        tris.append(v[f] @ R.T)
        cols.append(np.repeat(np.array([colors.from_hex(palette[slot - 1])], float), len(f), axis=0))
        owner.append(np.full(len(f), k))
    tri, col, own = np.concatenate(tris), np.concatenate(cols), np.concatenate(owner)
    w, h = size
    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    span = np.maximum(hi[:2] - lo[:2], 1e-6)
    k = min((w - 60) / span[0], (h - 60) / span[1])
    ox = (w - span[0] * k) / 2 - lo[0] * k
    oy = (h + span[1] * k) / 2 + lo[1] * k
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.45, 0.55, 0.7])
    light /= np.linalg.norm(light)
    lit = 0.45 + 0.55 * np.clip(nrm @ light, 0, 1) + 0.1 * np.clip(nrm[:, 2], 0, 1)
    order = np.argsort(tri[:, :, 2].mean(axis=1))
    im = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in order:
        if nrm[i, 2] <= 0:
            continue
        pts = [((x * k + ox) * 2, (oy - y * k) * 2) for x, y, _ in tri[i]]
        c = tuple(int(min(255, x)) for x in col[i] * lit[i]) + (255,)
        d.polygon(pts, fill=c, outline=c)
    spots = []
    for j in range(len(shown)):
        t = tri[own == j]
        facing = nrm[own == j][:, 2] > 0.3
        pts = t[facing] if facing.any() else t
        c = pts.reshape(-1, 3).mean(axis=0)
        flat = t.reshape(-1, 3)
        wide = float((flat[:, 0].max() - flat[:, 0].min()) * k)
        spots.append((c[0] * k + ox, oy - c[1] * k, wide, (flat[:, 0].min() * k + ox, flat[:, 0].max() * k + ox)))
    return im.resize((w, h), Image.LANCZOS), spots


def sheet_picture(p, shown, hexes, names, lines, steps) -> bytes:
    """A landscape sheet: the numbered parts pulled apart on the left, the parts and the steps on the right, and a
    strip of the filament colours along the bottom (ChatGPT's layout)."""
    from PIL import Image, ImageDraw
    from . import buildsheet
    W, Hh = 1800, 1150
    im = Image.new("RGB", (W, Hh), PAPER)
    d = ImageDraw.Draw(im)
    for y in range(40, Hh - 140, 40):                         # pale guide lines, like squared paper
        d.line([(40, y), (1150, y)], fill=GUIDE, width=1)
    pic, spots = _draw_parts(shown, list(hexes) + list(colors.SLOT_COLORS), (1120, 960))
    im.paste(pic, (40, 40), pic)
    big, mid, small = buildsheet._font(46, True), buildsheet._font(30, True), buildsheet._font(27)
    placed = []
    mid_x = sum(sp[0] for sp in spots) / max(len(spots), 1)
    for (x, y, wide, (left, right)), (_, _, name) in zip(spots, shown):   # dark round badges with white numbers
        x, y = x + 40, y + 40
        num = name.split()[-1]
        r = 26
        if wide < 90 or any(abs(x - a) < 64 and abs(y - b) < 64 for a, b in placed):
            # a small part (a nose) or a crowded spot: the badge sits beside it, with a line to it
            bx = (left + 40 - 70) if x < mid_x + 40 else (right + 40 + 70)
            d.line([(x, y), (bx, y)], fill=INK, width=3)
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=INK)
            x = bx
        placed.append((x, y))
        d.ellipse([x - r - 3, y - r - 3, x + r + 3, y + r + 3], fill=PAPER)
        d.ellipse([x - r, y - r, x + r, y + r], fill=INK)
        tw = d.textlength(num, font=mid)
        d.text((x - tw / 2, y - 19), num, fill=PAPER, font=mid)
    x0 = 1200
    d.text((x0, 40), "Where each part goes", fill=INK, font=big)
    y = 120
    for line in lines:
        n = int(line.split(":")[0].split()[-1])
        i = p["order"][n - 1]
        c = p["pieces"][i]["colour"]
        d.ellipse([x0, y, x0 + 40, y + 40], fill=tuple(colors.from_hex(hexes[c])), outline=INK, width=2)
        tw = d.textlength(str(n), font=small)
        light = sum(colors.from_hex(hexes[c])) > 420
        d.text((x0 + 20 - tw / 2, y + 4), str(n), fill=INK if light else PAPER, font=small)
        y = _wrapped(d, line.split(": ", 1)[1], x0 + 54, y + 2, W - x0 - 80, small) + 14
    y += 16
    d.text((x0, y), "Glue it together", fill=INK, font=mid)
    y += 48
    for line in steps:
        if line.startswith("Match the numbers"):
            continue                                          # (it is along the bottom)
        y = _wrapped(d, line, x0, y, W - x0 - 40, small) + 10
        if y > Hh - 170:
            break
    # the filament strip
    used = sorted({pc["colour"] for pc in p["pieces"]})
    sx, sy = 40, Hh - 110
    d.text((sx, sy + 8), "Filament:", fill=INK, font=mid)
    sx += int(d.textlength("Filament:", font=mid)) + 20
    for c in used:
        d.rounded_rectangle([sx, sy, sx + 70, sy + 50], 10, fill=tuple(colors.from_hex(hexes[c])), outline=INK, width=2)
        d.text((sx + 82, sy + 8), f"{c + 1} {names[c]}", fill=INK, font=small)
        sx += 110 + int(d.textlength(f"{c + 1} {names[c]}", font=small))
    d.text((max(sx + 20, W - 760), sy + 8), "Match the numbers. Try the fit. Then glue.", fill=INK, font=mid)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _wrapped(d, text, x, y, width, font):
    words, line = text.split(), ""
    for w in words:
        test = (line + " " + w).strip()
        if d.textlength(test, font=font) > width and line:
            d.text((x, y), line, fill=INK, font=font)
            y += 36
            line = w
        else:
            line = test
    if line:
        d.text((x, y), line, fill=INK, font=font)
        y += 36
    return y


def _join_library():
    makers.TEMPLATES["colour_parts"] = {
        "title": "Split a model by colour", "group": GROUP, "outputs": ["3d"], "build": colour_parts, "needs_folder": True,
        "about": "Cut a coloured model from Tripo or Meshy into glue-together parts, one for each colour (a hat, a scarf, "
                 "boots), so every part prints in one colour with nothing to paint. Pegs line the parts up, each part lies "
                 "flat on its cut, and a numbered sheet shows where each part goes.",
        "fields": [F("model", "Your coloured model (from Tripo or Meshy)", "model", "sample:bear"),
                   MM("height", "How tall", 120, 40, 400, step=5),
                   CHOICE("colours", "How many colours (at most)", "4", COLOUR_COUNT),
                   MM("smallest", "Smallest part (smaller bits take the colour round them)", 10, 3, 40, step=1),
                   CHOICE("join", "Join the parts with", "pegs", JOINS)],
    }
    if GROUP not in makers.GROUPS:
        makers.GROUPS.append(GROUP)


_join_library()
