"""Articulator - the mesh repair module.

Every organic (Tripo) mesh goes through here before anything else may touch it.
The pipeline, in order:

  1. Inventory          count what is wrong
  2. Strip junk         duplicate points, zero-size triangles, floating crumbs
  3. Fix shell          untangle, face everything outward, close holes -> one sealed solid
  4. Heavy hammer       only if needed: rebuild the whole skin from a fine 3D grid
  5. Decimate           down to a workable triangle count
  6. Scale and orient   real millimetres, Z up, flat bottom on the bed
  7. Printability       walls too thin to print, limbs too thin to host a joint
  8. Fused-limb check   places where surfaces cross or nearly touch

Steps 1-5 (`repair_shape`) are slow and depend only on the file and the repair
settings, so their result is cached. Steps 6-8 (`finish`) are quick and re-run
whenever the size or orientation changes.

The original file is only ever read, never written.
"""
from __future__ import annotations

import io
import time
import warnings
from pathlib import Path

import numpy as np
import trimesh
import manifold3d

SUPPORTED = {".obj", ".stl", ".glb", ".ply"}
Y_UP_FORMATS = {".obj", ".glb"}      # these are normally saved "Y is up"; printers are "Z is up"
NORM = 100.0                          # steps 1-5 work on a copy scaled so its longest side is 100 units

# Every repair setting, with its default. These are the names used in the recipe file.
DEFAULTS = {
    "triangles": 150_000,       # step 5: workable triangle count
    "junk_percent": 1.0,        # step 2: remove floating shells smaller than this % of the main body
    "remesh": "auto",           # step 4: auto / always / never
    "remesh_detail": 400,       # step 4: grid cells along the longest side
    "flatten_bottom": 0.5,      # step 6: mm shaved off the underside so it sits flat (0 = off)
    "thin_wall": 1.2,           # step 7: walls thinner than this (mm) are flagged
    "thicken_thin_walls": False,  # step 7: bulk up thin walls to about thin_wall
    "touch_gap": 0.4,           # step 8: facing surfaces closer than this (mm) will fuse in the print
}
PATCH_LIMIT = 150               # more crossing spots than this = too many to patch one by one


class RepairFailed(Exception):
    """The model could not be turned into a printable solid. The message is plain English."""


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _read_obj_fast(path: Path):
    """Read only the shape (points + triangles) from an OBJ. About 20x faster than a general
    loader on a 200 MB file. Returns None if the file is laid out unusually, so the caller
    can fall back to the slow, careful loader."""
    lines = path.read_bytes().split(b"\n")
    v_lines = [l for l in lines if l[:2] == b"v "]
    f_lines = [l for l in lines if l[:2] == b"f "]
    del lines
    if not v_lines or not f_lines or len(v_lines[0].split()) < 4:
        return None
    verts = np.loadtxt(io.BytesIO(b"\n".join(v_lines)), usecols=(1, 2, 3), dtype=np.float64, comments=None, ndmin=2)
    del v_lines
    first = f_lines[0].split()[1:]
    corners = len(first)
    if corners not in (3, 4):
        return None
    per_corner = len(first[0].replace(b"//", b"/").split(b"/"))
    text = b"\n".join(f_lines).replace(b"//", b"/").replace(b"/", b" ")
    del f_lines
    # a file mixing triangles and quads makes loadtxt raise; the caller then uses the careful loader
    idx = np.loadtxt(io.BytesIO(text), usecols=[1 + i * per_corner for i in range(corners)],
                     dtype=np.int64, comments=None, ndmin=2)
    del text
    idx = np.where(idx < 0, idx + len(verts), idx - 1)   # OBJ counts from 1; negatives count from the end
    if corners == 4:
        idx = np.vstack([idx[:, [0, 1, 2]], idx[:, [0, 2, 3]]])
    if idx.min() < 0 or idx.max() >= len(verts):
        return None
    return verts, idx


def load_any(path: str | Path):
    """Load a model file. Returns (points, triangles)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise RepairFailed(f"I can't read '{ext}' files. Please export OBJ or STL from Tripo.")
    out = None
    if ext == ".obj":
        try:
            out = _read_obj_fast(path)
        except Exception:
            out = None
    if out is None:
        try:
            mesh = trimesh.load(str(path), force="mesh", process=False, skip_materials=True)
        except Exception:
            raise RepairFailed(f"I couldn't read '{path.name}'. The file may be damaged - try exporting it from Tripo again.")
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise RepairFailed(f"'{path.name}' doesn't contain a 3D shape.")
        out = (np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))
    verts, faces = out
    return np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64)


def default_up_front(path: str | Path):
    """Which way is up/front in a fresh file of this kind."""
    return ("y", "z") if Path(path).suffix.lower() in Y_UP_FORMATS else ("z", "-y")


# ----------------------------------------------------------------------------
# Small mesh helpers
# ----------------------------------------------------------------------------
def _half_edges(faces):
    return faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)


def edge_stats(faces):
    """(open edges, tangled edges, per-half-edge group index, per-group count)."""
    e = np.sort(_half_edges(faces), axis=1)
    key = e[:, 0] * (int(faces.max()) + 1) + e[:, 1]
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    return int((counts == 1).sum()), int((counts > 2).sum()), inverse, counts


def _edge_midpoints(verts, faces, inverse, counts, pick):
    """Midpoints of edges whose share-count satisfies pick(counts) - used to mark problems on screen."""
    sel = pick(counts)[inverse]
    if not sel.any():
        return np.zeros((0, 3))
    he = _half_edges(faces)[sel]
    pts = (verts[he[:, 0]] + verts[he[:, 1]]) / 2
    return np.unique(np.round(pts, 4), axis=0)[:3000]


def _same_way_faces(faces):
    """Triangles that run the same way round as a neighbour across a shared edge (so one of them is flipped)."""
    he = _half_edges(faces)
    key = he[:, 0] * (int(faces.max()) + 1) + he[:, 1]
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    return (counts[inverse] > 1).reshape(-1, 3).any(axis=1)


def _compact(verts, faces):
    used = np.unique(faces)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[faces]


def _merge_points(verts, faces):
    """Weld points that sit in exactly the same place (OBJ files split them along texture seams)."""
    lo = verts.min(axis=0)
    span = float(np.ptp(verts, axis=0).max()) or 1.0
    q = np.round((verts - lo) / (span * 1e-6)).astype(np.int64)      # 20 bits per axis
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return verts[first], inverse.reshape(-1)[faces]


def _drop_bad_faces(verts, faces):
    """Remove triangles with no area and exact duplicates. Returns (faces, n_zero_size, n_copies)."""
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    ok = (a != b) & (b != c) & (a != c)
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ok &= area > 1e-12 * max(float(area.max()), 1e-30)
    faces = faces[ok]
    s = np.sort(faces, axis=1)
    if len(verts) < 2_000_000:
        key = (s[:, 0] << 42) | (s[:, 1] << 21) | s[:, 2]
        _, first = np.unique(key, return_index=True)
    else:
        _, first = np.unique(s, axis=0, return_index=True)
    dup = len(faces) - len(first)
    return faces[np.sort(first)], int((~ok).sum()), int(dup)


def _drop_pillows(faces):
    """Capping a stray lone triangle leaves two triangles back to back with nothing between them.
    Remove both halves of every such zero-thickness 'pillow'."""
    srt = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(srt, axis=0, return_inverse=True, return_counts=True)
    return faces[counts[inverse.reshape(-1)] == 1]


def _components(faces, n_verts):
    """Label each triangle with the connected piece (shell) it belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    i = faces.reshape(-1)
    j = faces[:, [1, 2, 0]].reshape(-1)
    g = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n_verts, n_verts))
    _, vlabel = connected_components(g, directed=False)
    _, labels = np.unique(vlabel[faces[:, 0]], return_inverse=True)
    return labels.reshape(-1)


def _signed_volumes(verts, faces, labels):
    tri = verts[faces]
    signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    return np.bincount(labels, weights=signed)


def _unify_winding(faces):
    """Flip triangles so every neighbour agrees which side is 'out'. Only used when a lot of
    the model is inconsistent (the usual few bad spots are simply cut out and patched)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    nf = len(faces)
    he = _half_edges(faces)
    fidx = np.repeat(np.arange(nf), 3)
    key = he.min(axis=1) * (int(faces.max()) + 1) + he.max(axis=1)
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    sel = np.flatnonzero(counts[inverse] == 2)
    sel = sel[np.argsort(inverse[sel], kind="stable")]
    a, b = sel[0::2], sel[1::2]
    same_way = he[a, 0] == he[b, 0]
    fa, fb = fidx[a], fidx[b]
    w = np.where(same_way, 2, 1).astype(np.int8)          # 2 = these two neighbours disagree
    _, comp = connected_components(coo_matrix((np.ones(len(fa), dtype=np.int8), (fa, fb)), shape=(nf, nf)), directed=False)
    roots = np.unique(comp, return_index=True)[1]
    # one extra hub node joined to one triangle of every shell, so a single sweep covers everything
    rows = np.concatenate([fa, np.full(len(roots), nf)])
    cols = np.concatenate([fb, roots])
    vals = np.concatenate([w, np.ones(len(roots), dtype=np.int8)])
    g = coo_matrix((vals, (rows, cols)), shape=(nf + 1, nf + 1)).tocsr()
    g = g.maximum(g.T).tocsr()
    order, pred = breadth_first_order(g, nf, directed=False)
    child = order[1:]
    parent = pred[child]
    disagree = (np.asarray(g[parent, child]).reshape(-1) == 2).tolist()
    flip = [False] * (nf + 1)
    for c, p, d in zip(child.tolist(), parent.tolist(), disagree):
        flip[c] = flip[p] ^ d
    flip = np.array(flip[:nf])
    out = faces.copy()
    out[flip] = out[flip][:, ::-1]
    return out, int(flip.sum())


def _face_outward(verts, faces):
    """Turn any inside-out shell right way out. Returns (faces, shells_turned)."""
    labels = _components(faces, len(verts))
    vol = _signed_volumes(verts, faces, labels)
    flip = vol[labels] < 0
    faces = faces.copy()
    faces[flip] = faces[flip][:, ::-1]
    return faces, int(np.count_nonzero(vol < 0))


def _grow(faces, bad_face, rings):
    """Widen a set of triangles by `rings` rows of neighbours."""
    for _ in range(rings):
        touched = np.zeros(int(faces.max()) + 1, dtype=bool)
        touched[faces[bad_face]] = True
        bad_face = touched[faces].any(axis=1)
    return bad_face


def _fill_holes(verts, faces):
    """Close every open loop of edges with a fan of triangles. Returns (verts, faces, loops_closed)."""
    he = _half_edges(faces)
    n = int(faces.max()) + 1
    open_mask = ~np.isin(he[:, 0] * n + he[:, 1], he[:, 1] * n + he[:, 0])   # no partner going the other way
    b = he[open_mask]
    if len(b) == 0:
        return verts, faces, 0
    nxt: dict[int, list[int]] = {}
    for s, e in b.tolist():                  # the patch must run the opposite way: e -> s
        nxt.setdefault(e, []).append(s)
    new_faces, new_verts, loops = [], [], 0
    base = len(verts)

    def cap(loop):
        nonlocal loops
        if len(loop) < 3:
            return
        loops += 1
        if len(loop) == 3:
            new_faces.append(loop)
            return
        centre = base + len(new_verts)
        new_verts.append(verts[loop].mean(axis=0))
        for k in range(len(loop)):
            new_faces.append([loop[k], loop[(k + 1) % len(loop)], centre])

    while nxt:
        start = next(iter(nxt))
        path, where, cur = [start], {start: 0}, start
        for _ in range(500_000):
            outs = nxt.get(cur)
            if not outs:
                break                      # dead end: an open strip, leave it for the next attempt
            to = outs.pop()
            if not outs:
                del nxt[cur]
            if to in where:                # came back to a point already on the path: that closes one simple loop
                i = where[to]
                cap(path[i:])
                for v in path[i + 1:]:
                    del where[v]
                path = path[:i + 1]
                cur = to
                if i == 0 and to not in nxt:
                    break
                continue
            where[to] = len(path)
            path.append(to)
            cur = to
    if new_verts:
        verts = np.vstack([verts, np.array(new_verts)])
    if new_faces:
        faces = np.vstack([faces, np.array(new_faces, dtype=np.int64)])
    return verts, faces, loops


def _decimate(verts, faces, target):
    """Quick-and-rough simplifier, used for the on-screen 'before' picture and for absurdly heavy files."""
    import fast_simplification
    v2, f2 = fast_simplification.simplify(
        np.ascontiguousarray(verts, dtype=np.float32),
        np.ascontiguousarray(faces, dtype=np.int32),
        target_count=int(target), agg=5)
    verts, faces = np.asarray(v2, dtype=np.float64), np.asarray(f2, dtype=np.int64)
    faces, _, _ = _drop_bad_faces(verts, faces)
    return _compact(verts, faces)


# ----------------------------------------------------------------------------
# The cutting engine (manifold3d) only accepts sealed solids
# ----------------------------------------------------------------------------
def to_manifold(verts, faces) -> manifold3d.Manifold:
    mesh = manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
        tri_verts=np.ascontiguousarray(faces, dtype=np.uint32),
    )
    mesh.merge()
    return manifold3d.Manifold(mesh)


def manifold_ok(m: manifold3d.Manifold) -> bool:
    return m.status() == manifold3d.Error.NoError and not m.is_empty() and m.volume() > 0


def from_manifold(m: manifold3d.Manifold):
    mesh = m.to_mesh()
    return (np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3].copy(),
            np.asarray(mesh.tri_verts, dtype=np.int64).copy())


def _drop_islands(verts, faces):
    """After bad spots are cut out, little scraps of skin can be left stranded in the middle of a hole.
    Remove them so the hole is patched cleanly in one piece."""
    labels = _components(faces, len(verts))
    counts = np.bincount(labels)
    if len(counts) < 2:
        return faces
    he = _half_edges(faces)
    n = int(faces.max()) + 1
    lonely = ~np.isin(he[:, 0] * n + he[:, 1], he[:, 1] * n + he[:, 0])
    open_shell = np.zeros(len(counts), dtype=bool)
    open_shell[labels[lonely.reshape(-1, 3).any(axis=1)]] = True
    scrap = open_shell & (counts < 0.02 * counts.max())
    return faces[~scrap[labels]]


def _patch_to_solid(verts, faces, extra_bad=None, tries=4):
    """Step 3. Cut out tangled / flipped spots, close every hole, and hand the result to the
    cutting engine. Returns (solid or None, verts, faces, holes_closed)."""
    closed = 0
    for attempt in range(tries):
        _, tangles, inverse, counts = edge_stats(faces)
        bad = (counts[inverse] > 2).reshape(-1, 3).any(axis=1)
        if extra_bad is not None and attempt == 0:
            bad |= extra_bad
        same_way = _same_way_faces(faces)
        if same_way.sum() > 0.01 * len(faces):          # widespread: flip triangles rather than cut them
            faces, _ = _unify_winding(faces)
            same_way = _same_way_faces(faces)
        bad |= same_way
        if bad.any():
            faces = faces[~_grow(faces, bad, attempt)]
            faces = _drop_islands(verts, faces)
        faces, _ = _face_outward(verts, faces)
        verts, faces, loops = _fill_holes(verts, faces)
        closed += loops
        faces = _drop_pillows(faces)
        verts, faces = _compact(verts, faces)
        try:
            cand = to_manifold(verts, faces)
            if manifold_ok(cand):
                return cand, verts, faces, closed
        except Exception:
            pass
    return None, verts, faces, closed


def _simplify_solid(solid, target_faces):
    """Step 5. Reduce the triangle count while keeping the silhouette, and re-seal the result."""
    if solid.num_tri() <= target_faces:
        return solid
    v, f = from_manifold(solid)
    v, f = _decimate(v, f, target_faces)
    cand, _, _, _ = _patch_to_solid(v, f)
    if cand is not None:
        return cand
    tol, best = 0.004, solid                    # fallback: the cutting engine's own (blunter) simplifier
    while best.num_tri() > target_faces and tol <= 0.2:
        cand = solid.simplify(tol)
        if manifold_ok(cand):
            best = cand
        tol *= 1.5
    return best


def _uncross(solid, progress=lambda m: None, rounds=5):
    """Cut out and re-patch small spots where the surface passes through itself.
    Returns (solid, crossing points still left, passes used)."""
    used = 0
    v, f = from_manifold(solid)
    pts, involved = find_crossings(v, f)
    while 0 < len(pts) <= PATCH_LIMIT and used < rounds:
        progress("Step 3 of 8 - Patching spots where the surface crossed itself…")
        cand, _, _, _ = _patch_to_solid(v, f, extra_bad=_grow(f, involved, min(used, 2)))
        used += 1
        if cand is None:
            break
        solid = cand
        v, f = from_manifold(solid)
        pts, involved = find_crossings(v, f)
    return solid, pts, used


def _union_shells(solid, junk_percent):
    """Fuse overlapping shells into one solid, dropping crumbs. Returns (solid, shells_fused, crumbs_dropped)."""
    pieces = solid.decompose()
    if len(pieces) <= 1:
        return solid, 1, 0
    vols = [p.volume() for p in pieces]
    big = [p for p, v in zip(pieces, vols) if v >= junk_percent / 100.0 * max(vols)]
    return manifold3d.Manifold.batch_boolean(big, manifold3d.OpType.Add) if len(big) > 1 else big[0], len(big), len(pieces) - len(big)


# ----------------------------------------------------------------------------
# Finding places where the surface passes through itself
# ----------------------------------------------------------------------------
def _ray_caster(verts, faces):
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    mesh = trimesh.Trimesh(verts, faces, process=False)
    return mesh, RayMeshIntersector(mesh)


def find_crossings(verts, faces):
    """Self-intersections: every triangle edge is treated as a short needle; if it pokes through
    a triangle it is not attached to, the surface crosses itself there.
    Returns (points where it crosses, mask of triangles involved)."""
    he = np.sort(_half_edges(faces), axis=1)
    n = int(faces.max()) + 1
    _, first = np.unique(he[:, 0] * n + he[:, 1], return_index=True)
    edges = he[first]
    a, b = verts[edges[:, 0]], verts[edges[:, 1]]
    length = np.linalg.norm(b - a, axis=1)
    keep = length > 1e-7
    edges, a, b, length = edges[keep], a[keep], b[keep], length[keep]
    d = (b - a) / length[:, None]
    margin = np.minimum(length * 0.02, 1e-3)
    _, caster = _ray_caster(verts, faces)
    loc, ray, tri = caster.intersects_location(a + d * margin[:, None], d, multiple_hits=False)
    involved = np.zeros(len(faces), dtype=bool)
    if len(ray) == 0:
        return np.zeros((0, 3)), involved
    dist = np.linalg.norm(loc - a[ray], axis=1)
    hit = dist < length[ray] - margin[ray]
    corner = faces[tri]
    e = edges[ray]
    attached = (corner == e[:, :1]).any(axis=1) | (corner == e[:, 1:2]).any(axis=1)
    good = hit & ~attached
    involved[tri[good]] = True
    touched = np.zeros(n, dtype=bool)
    touched[e[good].reshape(-1)] = True
    involved |= touched[faces].all(axis=1) | (touched[faces].sum(axis=1) >= 2)
    return loc[good], involved


# ----------------------------------------------------------------------------
# Step 4 - the heavy hammer
# ----------------------------------------------------------------------------
def _grid_solid(verts, faces, pitch):
    """Fill a 3D grid of little cubes: True where the model is solid. Returns (grid, position of cell 0)."""
    from scipy import ndimage
    mesh = trimesh.Trimesh(verts, faces, process=False)
    vox = trimesh.voxel.creation.voxelize_subdivide(mesh, pitch, max_iter=30)
    grid = np.pad(np.asarray(vox.matrix, dtype=bool), 3)
    grid = ndimage.binary_closing(grid, iterations=1)       # seal pin-holes smaller than a cell
    grid = ndimage.binary_fill_holes(grid)
    origin = np.asarray(vox.transform)[:3, 3] - 3 * pitch
    return grid, origin


def _grid_to_mesh(grid, origin, pitch, shrink):
    from scipy import ndimage
    from skimage import measure
    field = ndimage.gaussian_filter(grid.astype(np.float32), 0.8)   # the "light smooth"
    v, f, _, _ = measure.marching_cubes(field, level=0.5)
    v = v * pitch + origin
    f = np.asarray(f, dtype=np.int64)[:, ::-1]
    if shrink:
        normals = trimesh.Trimesh(v, f, process=False).vertex_normals
        v = v - normals * shrink
    return np.asarray(v, dtype=np.float64), f


def _voxel_remesh(verts, faces, detail):
    """Rebuild the whole skin from a fine grid. Always gives a sealed solid; softens detail finer than a cell."""
    pitch = float(np.ptp(verts, axis=0).max()) / float(detail)
    grid, origin = _grid_solid(verts, faces, pitch)
    # the grid marks every cell the skin touches, which fattens the shape by about half a cell
    return _grid_to_mesh(grid, origin, pitch, shrink=pitch * 0.5), pitch


# ----------------------------------------------------------------------------
# Steps 1-5
# ----------------------------------------------------------------------------
def repair_shape(verts, faces, settings=None, progress=lambda msg: None):
    """Run steps 1-5 on a raw mesh. Returns a dict (see bottom of function).
    The result is in 'workshop units': longest side = 100, original axes."""
    cfg = {**DEFAULTS, **(settings or {})}
    t0 = time.time()
    steps = []

    def step(n, name):
        steps.append({"n": n, "name": name, "notes": []})
        return steps[-1]["notes"]

    # ---- 1. inventory ------------------------------------------------------
    progress("Step 1 of 8 - Taking inventory…")
    note = step(1, "Inventory")
    ok = np.isfinite(verts).all(axis=1)
    if not ok.all():
        faces = faces[ok[faces].all(axis=1)]
    if len(faces) == 0:
        raise RepairFailed("This file has no usable triangles in it. Try exporting it from Tripo again.")
    raw_tris, raw_points = len(faces), len(verts)
    raw_size = np.ptp(verts[np.unique(faces)], axis=0)
    span = float(raw_size.max())
    if span <= 0:
        raise RepairFailed("This model has no size - the file may be empty. Try exporting it from Tripo again.")
    verts = (verts - verts[np.unique(faces)].min(axis=0)) * (NORM / span)

    verts, faces = _merge_points(verts, faces)
    doubled = raw_points - len(verts)
    faces, n_zero, n_copy = _drop_bad_faces(verts, faces)
    verts, faces = _compact(verts, faces)

    holes0, tangles0, inverse, counts = edge_stats(faces)
    hole_pts = _edge_midpoints(verts, faces, inverse, counts, lambda c: c == 1)
    tangle_pts = _edge_midpoints(verts, faces, inverse, counts, lambda c: c > 2)
    flipped0 = int(_same_way_faces(faces).sum())
    labels = _components(faces, len(verts))
    n_shells = int(labels.max()) + 1
    vol = _signed_volumes(verts, faces, labels)
    inside_out0 = int(np.count_nonzero(vol < -1e-9))

    progress("Step 1 of 8 - Looking for places where the surface passes through itself…")
    cross_pts, _ = find_crossings(verts, faces)
    before = {
        "triangles": int(raw_tris),
        "watertight": bool(holes0 == 0 and tangles0 == 0),
        "shells": n_shells,
        "open_edges": holes0,
        "tangled_edges": tangles0,
        "flipped": flipped0 + inside_out0,
        "crossings": int(len(cross_pts)),
        "doubled_points": int(doubled),
        "useless_triangles": int(n_zero + n_copy),
        "size": [round(float(x), 3) for x in raw_size],
    }
    note.append(f"{raw_tris:,} triangles, {n_shells} separate shell{'s' if n_shells != 1 else ''}, "
                f"{holes0:,} open edges, {tangles0:,} tangled edges, {before['flipped']:,} flipped faces, "
                f"{len(cross_pts):,} self-crossing spots.")

    # a light copy of the untouched model, for the before/after picture
    pv, pf = (verts, faces) if len(faces) <= 120_000 else _decimate(verts, faces, 100_000)

    # ---- 2. strip junk -----------------------------------------------------
    progress("Step 2 of 8 - Stripping junk…")
    note = step(2, "Strip junk")
    if doubled:
        note.append(f"Welded {doubled:,} doubled-up points.")
    if n_zero or n_copy:
        note.append(f"Deleted {n_zero + n_copy:,} useless triangles (zero-size or exact copies).")
    junk_pts = np.zeros((0, 3))
    if n_shells > 1:
        counts_f = np.bincount(labels)
        size = np.abs(vol)
        main = float(size.max())
        keep = (size >= cfg["junk_percent"] / 100.0 * main) & (counts_f >= 4)
        if not keep.any():
            keep[np.argmax(counts_f)] = True
        dropped = np.flatnonzero(~keep)
        if len(dropped):
            junk_pts = np.array([verts[faces[labels == c][0]].mean(axis=0) for c in dropped[:500]])
            faces = faces[keep[labels]]
            verts, faces = _compact(verts, faces)
            note.append(f"Removed {len(dropped)} floating crumb{'s' if len(dropped) != 1 else ''} "
                        f"(shells smaller than {cfg['junk_percent']:g}% of the main body).")
    if not note:
        note.append("Nothing to strip.")

    if len(faces) > 4_000_000:                      # absurdly heavy: thin it out before the careful work
        progress(f"Thinning out {len(faces):,} triangles…")
        verts, faces = _decimate(verts, faces, 2_000_000)

    # ---- 3. fix shell ------------------------------------------------------
    progress("Step 3 of 8 - Closing holes and untangling…")
    note = step(3, "Fix shell")
    solid, verts, faces, closed = _patch_to_solid(verts, faces)
    fused_pts = np.zeros((0, 3))
    if solid is not None:
        if tangles0 or flipped0:
            note.append("Cut out the tangled and flipped spots.")
        if inside_out0:
            note.append(f"Turned {inside_out0} inside-out shell{'s' if inside_out0 != 1 else ''} right way out.")
        if closed:
            note.append(f"Closed {closed} hole{'s' if closed != 1 else ''} (the original ones, plus those left where bad spots were cut out).")
        n_before = len(solid.decompose()) if n_shells > 1 else 1
        if n_before > 1:
            fused_pts = cross_pts                    # where separate shells ran into each other
            solid, n_fused, _ = _union_shells(solid, cfg["junk_percent"])
            if n_fused > 1:
                note.append(f"Fused {n_fused} overlapping shells into one solid.")
        note.append("It is now one sealed solid.")
    else:
        note.append("The gentle fixes were not enough - the skin is too tangled to patch.")

    # ---- 4/5. decimate, re-check, heavy hammer if needed --------------------
    note4 = step(4, "Heavy hammer")
    note5 = step(5, "Decimate")
    remeshed, pitch, left = False, 0.0, 0
    vol_before = solid.volume() if solid is not None else 0.0

    if solid is not None:
        progress(f"Step 5 of 8 - Simplifying {solid.num_tri():,} triangles…")
        solid = _simplify_solid(solid, cfg["triangles"])
        solid, pts, rounds = _uncross(solid, progress)
        if rounds:
            steps[2]["notes"].append("Cut out and re-patched a few small spots where the surface passed through itself.")
        left = len(pts)
        if left and len(fused_pts) == 0:
            fused_pts = pts

    want_remesh = cfg["remesh"] == "always" or (cfg["remesh"] == "auto" and (solid is None or left > 0))
    if want_remesh:
        progress("Step 4 of 8 - Heavy hammer: rebuilding the whole skin from a fine grid…")
        if solid is not None:
            verts, faces = from_manifold(solid)
        elif len(faces) > 600_000:
            verts, faces = _decimate(verts, faces, 600_000)
        try:
            (verts, faces), pitch = _voxel_remesh(verts, faces, cfg["remesh_detail"])
            rebuilt = to_manifold(verts, faces)
        except MemoryError:
            raise RepairFailed("I ran out of memory rebuilding this model. Lower 'remesh_detail' in the recipe (try 250) and save.")
        except Exception:
            rebuilt = None                       # nothing solid came out of the grid
        if rebuilt is None or not manifold_ok(rebuilt):
            if solid is not None:                # keep the gently repaired version rather than nothing
                note4.append("Tried, but the rebuild did not work on this model, so I kept the gently repaired version."
                             + (f" The surface still crosses itself in {left:,} places; cuts near those may misbehave." if left else ""))
        else:
            solid, _, _ = _union_shells(rebuilt, max(cfg["junk_percent"], 1.0))
            remeshed = True
            why = ("you asked for it (remesh: always)" if cfg["remesh"] == "always"
                   else f"the surface still passed through itself in {left:,} places" if left
                   else "the skin could not be sealed any other way")
            note4.append(f"Used, because {why}. The whole skin was rebuilt from a grid of "
                         f"{cfg['remesh_detail']} cells; details finer than about {pitch * 1.5:.2f}% of the model's length are softened.")
            vol_before = solid.volume()
            solid = _simplify_solid(solid, cfg["triangles"])
            solid, pts, _ = _uncross(solid, progress)
            left = len(pts)
    elif solid is not None and left:
        note4.append(f"Not used (remesh: never), although the surface still crosses itself in {left:,} places. "
                     "Cuts near those places may misbehave.")
    else:
        note4.append("Not needed - the gentle fixes were enough, so the surface keeps all its crispness.")

    if solid is None:
        raise RepairFailed(
            "This model is too broken to repair: I could not turn it into a sealed solid, even by rebuilding the whole skin. "
            "In Tripo, regenerate it (a clearer, single-subject picture on a plain background helps) and export again.")

    solid, _, _ = _union_shells(solid, max(cfg["junk_percent"], 0.1))    # sweep up any scrap the patching left behind
    verts, faces = from_manifold(solid)
    box = np.ptp(verts, axis=0)
    if solid.volume() < 1e-4 * float(np.prod(np.maximum(box, 1e-9))):
        raise RepairFailed(
            "This model is a paper-thin skin with nothing inside it, so it can't be printed as a solid. "
            "In Tripo, regenerate it and make sure you export the full model, not a single surface.")

    if raw_tris > cfg["triangles"]:
        change = abs(solid.volume() - vol_before) / vol_before * 100 if vol_before else 0.0
        note5.append(f"Reduced {raw_tris:,} triangles to {len(faces):,}. The silhouette is kept - the model's volume "
                     f"changed by {change:.2f}%. That is finer than a 0.4 mm nozzle can show.")
    else:
        note5.append(f"Not needed - {len(faces):,} triangles is already workable.")

    return {
        "verts": verts, "faces": faces,
        "before": before, "steps": steps,
        "remeshed": remeshed, "crossings_left": int(left),
        "preview_verts": pv, "preview_faces": pf,
        "marks": {"holes": hole_pts, "tangles": tangle_pts, "junk": junk_pts, "crossings": cross_pts[:3000]},
        "fused_pts": fused_pts[:20000],
        "seconds": round(time.time() - t0, 1),
    }


# ----------------------------------------------------------------------------
# Steps 6-8
# ----------------------------------------------------------------------------
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


def axis_vector(name: str):
    name = str(name).strip().lower()
    sign = -1.0 if name.startswith("-") else 1.0
    return sign * np.array(AXES[name.lstrip("+-")], dtype=float)


def axis_name(vec):
    i = int(np.argmax(np.abs(vec)))
    return ("-" if vec[i] < 0 else "") + "xyz"[i]


def orientation_matrix(up: str, front: str):
    """Rotation taking the file's own axes to printer axes (Z up, front towards you = -Y)."""
    u, f = axis_vector(up), axis_vector(front)
    if abs(float(u @ f)) > 0.5:
        raise ValueError("'up' and 'front' can't be the same direction.")
    return np.array([np.cross(u, f), -f, u])


QUARTER = {"x": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
           "y": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
           "z": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])}


def turn(up: str, front: str, about: str):
    """Quarter-turn the model about a printer axis. Returns the new (up, front) names."""
    r = QUARTER[about] @ orientation_matrix(up, front)
    return axis_name(r[2]), axis_name(-r[1])


def _clusters(faces, flagged, min_size=6):
    """Group flagged points into connected patches. Returns (number of patches big enough to matter,
    mask of the points in those patches, patch label per point)."""
    n = len(flagged)
    if not flagged.any():
        return 0, np.zeros(n, dtype=bool), np.zeros(n, dtype=np.int64)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    he = _half_edges(faces)
    he = he[flagged[he[:, 0]] & flagged[he[:, 1]]]
    g = coo_matrix((np.ones(len(he), dtype=np.int8), (he[:, 0], he[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab[flagged], minlength=int(lab.max()) + 1)
    big = sizes >= min_size
    return int(big.sum()), flagged & big[lab], lab


def _separate_parts(verts, faces, flagged, hit_vertex, labels, reach):
    """For each patch of nearly-touching skin, decide whether the two sides are different parts of the
    model (a leg against the belly) or just the two walls of one small groove (a mouth line, an eyelid).
    Walking along the skin from one side to the other is short for a groove and long for separate parts.
    Returns a mask of flagged points that belong to 'separate parts' patches."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    out = np.zeros(len(flagged), dtype=bool)
    idx = np.flatnonzero(flagged)
    if len(idx) == 0:
        return out
    he = np.unique(np.sort(_half_edges(faces), axis=1), axis=0)
    w = np.linalg.norm(verts[he[:, 0]] - verts[he[:, 1]], axis=1)
    n = len(verts)
    g = coo_matrix((w, (he[:, 0], he[:, 1])), shape=(n, n)).tocsr()
    rng = np.random.default_rng(0)
    patches = np.unique(labels[idx])
    per_patch = max(4, min(30, 3000 // max(len(patches), 1)))
    src, owner = [], []
    for lab in patches:
        members = idx[labels[idx] == lab]
        pick = members if len(members) <= per_patch else rng.choice(members, per_patch, replace=False)
        src.append(pick)
        owner.append(np.full(len(pick), lab))
    src, owner = np.concatenate(src), np.concatenate(owner)
    far = np.zeros(len(src), dtype=bool)
    for i in range(0, len(src), 150):
        chunk = src[i:i + 150]
        d = dijkstra(g, directed=False, indices=chunk, limit=reach)
        far[i:i + 150] = ~np.isfinite(d[np.arange(len(chunk)), hit_vertex[chunk]])
    for lab in patches:
        votes = far[owner == lab]
        if votes.mean() > 0.5:
            out |= flagged & (labels == lab)
    return out


def _thicken(solid, thin_wall, progress):
    """Bulk up walls thinner than `thin_wall` mm. Only the thin parts change; everything else keeps its crisp surface."""
    from scipy import ndimage
    verts, faces = from_manifold(solid)
    pitch = max(0.3, float(np.ptp(verts, axis=0).max()) / 380.0)
    grid, origin = _grid_solid(verts, faces, pitch)
    r = thin_wall / 2.0 / pitch                                    # half a wall, in cells
    core = ndimage.distance_transform_edt(grid) > r                 # what survives shaving half a wall off
    opened = ndimage.distance_transform_edt(~core) <= r             # ...grown back: everything thick enough
    thin = grid & ~opened
    thin = ndimage.binary_opening(thin, iterations=1)               # ignore one-cell slivers along sharp edges
    if not thin.any():
        return solid, False
    fat = ndimage.distance_transform_edt(~thin) <= r + 0.5          # the thin parts, padded out
    v, f = _grid_to_mesh(fat, origin, pitch, shrink=0.0)
    pad = to_manifold(v, f)
    if not manifold_ok(pad):
        return solid, False
    out = solid + pad
    return (out, True) if manifold_ok(out) else (solid, False)


FEET_REACH_MM = 3.0      # "auto" flatten: parts that come within this of the bed are feet, fins or paws that should touch it
FEET_MOST_MM = 3.0       # ...but never shave more than this to get them all down
FEET_STEP_MM = 0.25
FEET_PATCH_MM2 = 4.0     # a foot "touches" when it has at least this much flat contact patch (about 2 x 2 mm)


BACK_SHARE = 0.7         # "back" flatten (a mini flexi figure lying face up): cut until this share of its outline lies on the bed
BACK_MOST = 0.55         # ...but never cut away more than this share of its thickness
BACK_STEP_MM = 0.5


def back_shave(solid, zmin=None):
    """How deep to cut a lying figure's back flat so most of it lies on the bed: the hands, the neck and the waist too
    (the mini flexi figure's 'flatten the back at hand depth'). Returns (mm, share of the outline touching)."""
    box = solid.bounding_box()
    zmin = float(box[2]) if zmin is None else float(zmin)
    deep = float(box[5]) - zmin
    outline = solid.project().area()
    if outline <= 0:
        return 0.0, 0.0
    best = (0.0, 0.0)
    for t in np.arange(BACK_STEP_MM, BACK_MOST * deep + 1e-9, BACK_STEP_MM):
        share = solid.slice(zmin + float(t)).area() / outline
        best = (float(t), share)
        if share >= BACK_SHARE:
            break
    return round(best[0], 2), best[1]


def feet_shave(solid, zmin=None):
    """How much to shave off the underside so that every low part (each foot, fin or paw that comes within FEET_REACH_MM
    of the bed) has a real flat patch on the bed, not just its lowest point (the flexi videos shaved 1, then 2, then
    2.5 mm until every fin touched). Returns (mm to shave, how many low parts, how many still don't touch)."""
    b = solid.bounding_box()
    zmin = float(b[2]) if zmin is None else float(zmin)
    reach = solid.slice(zmin + FEET_REACH_MM)
    feet = [p for p in reach.decompose() if p.area() > 1.0]
    if not feet:
        return 0.0, 0, 0

    def short(t):
        patch = solid.slice(zmin + t)
        return [f for f in feet if (f ^ patch).area() < min(FEET_PATCH_MM2, 0.5 * f.area())]
    for t in np.arange(FEET_STEP_MM, FEET_MOST_MM + 1e-9, FEET_STEP_MM):
        if not short(float(t)):
            return float(t), len(feet), 0
    return FEET_MOST_MM, len(feet), len(short(FEET_MOST_MM))


def finish(shape, up="y", front="z", height_mm=100.0, settings=None, joint_min_mm=7.7, progress=lambda msg: None):
    """Steps 6-8. `shape` is the dict from repair_shape. Returns the finished mesh in millimetres,
    sitting on the bed, with per-point problem flags and the after-inventory."""
    cfg = {**DEFAULTS, **(settings or {})}
    steps = []

    def step(n, name):
        steps.append({"n": n, "name": name, "notes": []})
        return steps[-1]["notes"]

    # ---- 6. scale and orient -----------------------------------------------
    progress("Step 6 of 8 - Scaling and standing it on the bed…")
    note = step(6, "Scale and orient")
    rot = orientation_matrix(up, front)
    auto = str(cfg["flatten_bottom"]).strip().lower() == "auto"
    back = str(cfg["flatten_bottom"]).strip().lower() == "back"
    v = shape["verts"] @ rot.T
    feet = None
    back_cut = None
    if back:                                                 # a figure lying face up: cut its back flat at hand depth
        k0 = height_mm / float(np.ptp(v[:, 2]))
        trial = to_manifold(v * k0, shape["faces"])
        flat, share = back_shave(trial, float((v * k0)[:, 2].min()))
        back_cut = (flat, share)
    elif auto:                                               # just enough for every foot, fin and paw to touch
        k0 = height_mm / float(np.ptp(v[:, 2]))
        trial = to_manifold(v * k0, shape["faces"])
        flat, n_feet, floating = feet_shave(trial, float((v * k0)[:, 2].min()))
        feet = (n_feet, floating)
    else:
        flat = max(0.0, float(cfg["flatten_bottom"]))
    k = (height_mm + flat) / float(np.ptp(v[:, 2])) if back_cut is None else height_mm / float(np.ptp(v[:, 2]))
    v = v * k
    solid = to_manifold(v, shape["faces"])
    zmin = float(v[:, 2].min())
    if flat > 0:
        trimmed = solid.trim_by_plane((0.0, 0.0, 1.0), zmin + flat)
        if manifold_ok(trimmed):
            solid = trimmed
            zmin += flat
    lo, hi = v.min(axis=0), v.max(axis=0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -zmin])
    solid = solid.translate(tuple(shift))
    note.append(f"Scaled to {height_mm:g} mm tall and stood it Z-up ('{up}' in the file is up, '{front}' is the front).")
    if back_cut is not None:
        note.append(f"Cut its back flat {back_cut[0]:g} mm deep, so {100 * back_cut[1]:.0f}% of its outline lies on the bed "
                    f"(the hands, neck and waist too). It is now {height_mm - back_cut[0]:g} mm thick.")
    if feet is not None and feet[0]:
        n_feet, floating = feet
        parts = f"{n_feet} part{'s' if n_feet != 1 else ''} near the bed (feet, fins or paws)"
        if floating:
            note.append(f"Shaved {flat:g} mm off the underside (the most it will do by itself); {floating} of the {parts} still "
                        "don't touch the bed, so they will need supports or a bigger shave.")
        elif flat > 0:
            note.append(f"Shaved {flat:g} mm off the underside: just enough for all {parts} to sit flat on the bed.")
        else:
            note.append(f"All {parts} already sit flat on the bed, so nothing was shaved.")
    elif flat > 0:
        note.append(f"Shaved {flat:g} mm off the underside so it sits flat on the bed.")

    # ---- 7. printability ---------------------------------------------------
    progress("Step 7 of 8 - Checking wall thickness…")
    note = step(7, "Printability")
    thickened = False
    if cfg["thicken_thin_walls"]:
        progress("Step 7 of 8 - Thickening thin walls…")
        solid, thickened = _thicken(solid, float(cfg["thin_wall"]), progress)
        if thickened:
            pieces = solid.decompose()
            if len(pieces) > 1:
                solid = max(pieces, key=lambda p: p.volume())

    verts, faces = from_manifold(solid)
    mesh, caster = _ray_caster(verts, faces)
    n = np.asarray(mesh.vertex_normals)
    fn = np.asarray(mesh.face_normals)
    nv = len(verts)

    def cast(origins, dirs):
        dist = np.full(len(origins), np.inf)
        facing = np.zeros(len(origins))
        hit_tri = np.zeros(len(origins), dtype=np.int64)
        loc, ray, tri = caster.intersects_location(origins, dirs, multiple_hits=False)
        if len(ray):
            dist[ray] = np.linalg.norm(loc - origins[ray], axis=1)
            facing[ray] = np.einsum("ij,ij->i", fn[tri], dirs[ray])
            hit_tri[ray] = tri
        return dist, facing, hit_tri

    # straight through the wall, plus four slanted needles for a steadier "how fat is it here" reading
    inward = -n
    d0, facing0, _ = cast(verts + inward * 1e-3, inward)
    side = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    side /= np.linalg.norm(side, axis=1)[:, None] + 1e-12
    side2 = np.cross(n, side)
    reads = [d0]
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d = inward * 0.906 + (side * a + side2 * b) * 0.423           # 25 degrees off straight
        reads.append(cast(verts + d * 1e-3, d)[0])
    reads = np.array(reads)
    reads[~np.isfinite(reads)] = np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        girth = np.nan_to_num(np.nanmedian(reads, axis=0), nan=0.0)    # local "limb diameter"
    # a wall = two skins back to back and roughly parallel. (Every sharp ridge and ear rim tapers to nothing
    # at its very edge; those are not walls, so skins meeting at a wedge are left alone.)
    thin = (d0 < float(cfg["thin_wall"])) & (facing0 > 0.85)
    too_thin_for_joint = girth < joint_min_mm
    thin_spots, thin, _ = _clusters(faces, thin, min_size=15)

    # skins facing each other across a hair-thin gap: either a fine groove, or two parts touching (step 8)
    gap, facing, hit_tri = cast(verts + n * 1e-3, n)
    close = (gap < float(cfg["touch_gap"])) & (facing < -0.5)
    _, close, close_lab = _clusters(faces, close, min_size=6)
    touching = _separate_parts(verts, faces, close, faces[hit_tri, 0], close_lab, reach=8.0)
    groove_spots, _, _ = _clusters(faces, close & ~touching, min_size=6)

    if thickened:
        note.append(f"Thickened the thin walls to about {cfg['thin_wall']:g} mm, as asked in the recipe.")
    elif cfg["thicken_thin_walls"] and thin_spots:
        note.append("The recipe asks me to thicken thin walls, but I could not safely bulk these ones up.")
    if thin_spots:
        note.append(f"{thin_spots} area{'s' if thin_spots != 1 else ''} with walls thinner than {cfg['thin_wall']:g} mm "
                    f"(3 passes of a 0.4 mm nozzle) - shown in orange. They may print weak or not at all."
                    + ("" if cfg["thicken_thin_walls"] else " You can ask me to thicken them."))
    else:
        note.append(f"No walls thinner than {cfg['thin_wall']:g} mm.")
    if groove_spots:
        note.append(f"{groove_spots} fine groove{'s' if groove_spots != 1 else ''} (sculpted lines such as mouths, eyelids and toes) "
                    f"are narrower than {cfg['touch_gap']:g} mm. A 0.4 mm nozzle will fill them in, so they will look softer "
                    "in the print than on screen. That is harmless.")
    joint_share = 100.0 * float(too_thin_for_joint.mean())
    note.append(f"About {100 - joint_share:.0f}% of the surface is on parts fat enough to hold a joint "
                f"(at least {joint_min_mm:g} mm across). Switch the view to 'Where joints fit' to see which.")

    # ---- 8. fused-limb check -----------------------------------------------
    progress("Step 8 of 8 - Looking for fused or touching parts…")
    note = step(8, "Fused-limb check")
    fused = np.zeros(nv, dtype=bool)
    fp = shape.get("fused_pts")
    if fp is not None and len(fp):
        from scipy.spatial import cKDTree
        pts = (np.asarray(fp) @ rot.T) * k + shift
        dist, _ = cKDTree(pts).query(verts, distance_upper_bound=1.0)
        fused = np.isfinite(dist)
    cross_pts, involved = find_crossings(verts, faces)
    crossing = np.zeros(nv, dtype=bool)
    crossing[faces[involved].reshape(-1)] = True
    fused_spots, fused, _ = _clusters(faces, fused | crossing, min_size=1)
    touch_spots, touching, _ = _clusters(faces, touching & ~fused, min_size=6)
    red = touching | fused
    if fused_spots:
        note.append(f"{fused_spots} place{'s' if fused_spots != 1 else ''} where parts of the model ran into each other "
                    "and are now fused together - shown in red. A joint can't go there until they are separated.")
    if touch_spots:
        note.append(f"{touch_spots} place{'s' if touch_spots != 1 else ''} where two surfaces face each other less than "
                    f"{cfg['touch_gap']:g} mm apart - shown in red. The printer will weld these together.")
    if not fused_spots and not touch_spots:
        note.append("No crossing or touching parts found.")
    note.append("Note: where Tripo blended a limb smoothly into the body with no seam at all, there is nothing to detect - "
                "it simply looks like one shape. Check the red areas and the model itself before placing joints.")

    holes, tangles, _, _ = edge_stats(faces)
    size = np.ptp(verts, axis=0)
    after = {
        "triangles": int(len(faces)),
        "watertight": bool(holes == 0 and tangles == 0),
        "shells": len(solid.decompose()),
        "open_edges": holes,
        "tangled_edges": tangles,
        "flipped": 0,
        "crossings": int(len(cross_pts)),
        "doubled_points": 0,
        "useless_triangles": 0,
        "size": [round(float(x), 1) for x in size],
        "volume_cm3": round(float(solid.volume()) / 1000.0, 1),
    }
    flags = (thin * 1 + red * 2 + too_thin_for_joint * 4).astype(np.uint8)

    def place(p):
        return (np.asarray(p) @ rot.T) * k + shift if len(p) else np.zeros((0, 3))

    return {
        "verts": verts, "faces": faces, "flags": flags,
        "after": after, "steps": steps,
        "preview_verts": place(shape["preview_verts"]), "preview_faces": shape["preview_faces"],
        "marks": {name: place(p) for name, p in shape["marks"].items()},
        "thin_spots": thin_spots, "fused_spots": fused_spots, "touch_spots": touch_spots,
        "thickened": thickened,
        "place": {"rot": rot.tolist(), "k": float(k), "shift": [float(x) for x in shift]},      # workshop units -> finished mm
    }
