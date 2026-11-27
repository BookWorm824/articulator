"""Looking closely at a finished part before printing it (CAD studio A7).

  thickness   how thick the walls are, everywhere: a colour for every point of the skin (thin walls show red)
  tip         where its weight is centred and whether that is inside its footprint on the bed (will it stand or tip?)
  overlaps    separate parts that run into each other
  overhangs   how much of it faces down steeper than 45 degrees (the page colours those faces itself)

Walls are measured on a fine grid of little cubes: how deep each cube sits inside, and the deepest point near each spot
of the skin is half the wall there. It is a guide (to about a quarter of a millimetre), not a measurement.
"""
from __future__ import annotations

import base64

import numpy as np

THIN_MM, OK_MM = 1.2, 2.0          # under 1.2 mm is too thin to print well; 1.2 to 2 is thin but prints
MOST_CELLS = 170


def centre_of_mass(verts, faces):
    v = np.asarray(verts, dtype=np.float64)
    tri = v[np.asarray(faces)]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    total = vol.sum()
    if abs(total) < 1e-9:
        return v.mean(axis=0), 0.0
    return (vol[:, None] * tri.sum(axis=1) / 4.0).sum(axis=0) / total, float(total)


def footprint(verts, lift=0.3):
    """The outline round everything touching the bed (within `lift` mm of the bottom), as points [x, y]."""
    from scipy.spatial import ConvexHull
    v = np.asarray(verts, dtype=np.float64)
    low = v[v[:, 2] <= v[:, 2].min() + lift][:, :2]
    if len(low) < 3:
        return low
    try:
        return low[ConvexHull(low).vertices]
    except Exception:                                     # noqa: BLE001 - all in a line
        return low


def inside_by(pt, poly):
    """How far the point is inside the outline (mm; negative = outside)."""
    poly = np.asarray(poly)
    if len(poly) < 3:
        return -float(np.min(np.linalg.norm(poly - pt, axis=1))) if len(poly) else -1e9
    best, inside = 1e18, False
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(np.dot(pt - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(pt - (a + t * ab))))
        if (a[1] > pt[1]) != (b[1] > pt[1]) and pt[0] < (b[0] - a[0]) * (pt[1] - a[1]) / (b[1] - a[1] + 1e-18) + a[0]:
            inside = not inside
    return best if inside else -best


def will_it_tip(verts, faces):
    com, _ = centre_of_mass(verts, faces)
    foot = footprint(verts)
    margin = inside_by(com[:2], foot)
    high = max(float(com[2] - np.asarray(verts)[:, 2].min()), 1e-6)
    lean = float(np.degrees(np.arctan2(max(margin, 0.0), high)))  # how far it can lean before it tips over
    stands = margin > 1.0 and lean >= 10.0
    if stands:
        text = f"It stands: its weight is centred {margin:.1f} mm inside its footprint on the bed."
    elif margin > 1.0:
        text = (f"It stands, but only just: it is tall for its footprint and would tip if it leaned {lean:.0f} degrees, so a nudge "
                "could knock it over. A wider base or a stand would help.")
    elif margin > 0:
        text = f"It only just stands: its weight is {margin:.1f} mm inside the edge of its footprint, so a nudge could tip it. A wider base or a stand would help."
    else:
        text = f"It would tip over: its weight is {-margin:.1f} mm outside its footprint. Give it a wider base, move weight back over its feet, or put it on a stand."
    return {"com": [round(float(x), 2) for x in com], "footprint": [[round(float(x), 2), round(float(y), 2)] for x, y in foot],
            "margin": round(float(margin), 2), "lean": round(lean, 1), "stands": bool(stands), "text": text}


def inside_grid(verts, faces, pitch):
    """A 3D grid of little cubes, True where the cube's middle is inside the model, found by counting how many times a line
    straight up crosses the skin (so a closed hollow stays hollow). Returns (grid, position of cell 0)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    origin = v.min(axis=0) - 2.5 * pitch                  # (half a cube off, so flat faces fall between the cubes' middles)
    shape = np.ceil((v.max(axis=0) - origin) / pitch).astype(int) + 4
    tri = v[f]
    jit = pitch * np.array([0.00137, 0.00271])           # (columns never run exactly along an edge)
    i0 = np.ceil((tri[:, :, 0].min(axis=1) - origin[0] - jit[0]) / pitch).astype(int)
    i1 = np.floor((tri[:, :, 0].max(axis=1) - origin[0] - jit[0]) / pitch).astype(int)
    j0 = np.ceil((tri[:, :, 1].min(axis=1) - origin[1] - jit[1]) / pitch).astype(int)
    j1 = np.floor((tri[:, :, 1].max(axis=1) - origin[1] - jit[1]) / pitch).astype(int)
    nx, ny = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    count = nx * ny
    toggles = np.zeros(shape, dtype=np.int32)
    keep = np.nonzero(count)[0]
    for part in np.array_split(keep, max(1, int(count[keep].sum() // 2_000_000) + 1)):   # in batches, to keep memory low
        if not len(part):
            continue
        c = count[part]
        t_id = np.repeat(part, c)
        k = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        ii = i0[t_id] + k % nx[t_id]
        jj = j0[t_id] + k // nx[t_id]
        px = origin[0] + jit[0] + ii * pitch
        py = origin[1] + jit[1] + jj * pitch
        a, b, cc = tri[t_id, 0], tri[t_id, 1], tri[t_id, 2]
        d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
        ok = np.abs(d) > 1e-12
        d = np.where(ok, d, 1.0)
        w1 = ((b[:, 1] - cc[:, 1]) * (px - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (py - cc[:, 1])) / d
        w2 = ((cc[:, 1] - a[:, 1]) * (px - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (py - cc[:, 1])) / d
        w3 = 1 - w1 - w2
        hit = ok & (w1 >= 0) & (w2 >= 0) & (w3 >= 0)
        z = w1 * a[:, 2] + w2 * b[:, 2] + w3 * cc[:, 2]
        kz = np.clip(np.floor((z[hit] - origin[2]) / pitch).astype(int) + 1, 0, shape[2] - 1)
        np.add.at(toggles, (ii[hit], jj[hit], kz), 1)
    return (np.cumsum(toggles, axis=2) % 2).astype(bool), origin


def _thickness_field(verts, faces):
    """A way to measure the wall at any point of the skin: walk straight in (against the outward normal) through a grid of
    what is inside, until it comes out the other side."""
    from scipy import ndimage
    from . import repair
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    longest = float((v.max(axis=0) - v.min(axis=0)).max())
    pitch = max(longest / MOST_CELLS, 0.2)
    grid, origin = inside_grid(v, f, pitch - 1e-9)
    if grid.sum() < 8:                                     # (a skin that isn't closed: fall back to filling the grid)
        grid, origin = repair._grid_solid(v, f, pitch)
    field = grid.astype(np.float32)
    depth = ndimage.distance_transform_edt(grid) * pitch          # the old way too: how deep each cube is (good at edges and slopes)
    k = int(np.ceil(1.6 / pitch))
    near = ndimage.maximum_filter(depth, size=2 * k + 1)
    cap = 3.2
    steps = np.arange(0.0, cap + pitch, 0.25 * pitch)

    def at(points, normals):
        out = np.empty(len(points))
        for s in range(0, len(points), 40000):                       # (in batches, to keep memory low)
            pts, nrm = points[s:s + 40000], normals[s:s + 40000]
            path = pts[:, None, :] - nrm[:, None, :] * steps[None, :, None]          # (points, steps, xyz)
            idx = ((path - origin) / pitch).reshape(-1, 3).T
            val = ndimage.map_coordinates(field, idx, order=0, mode="constant", cval=0.0).reshape(len(pts), len(steps))
            seen = np.maximum.accumulate(val >= 0.5, axis=1)            # it has got inside the skin by here
            outside = seen & (val < 0.5)                                 # ...and come out the other side
            came_out = outside.any(axis=1)
            first = np.where(came_out, outside.argmax(axis=1), len(steps) - 1)
            prev = np.maximum(first - 1, 0)
            rows = np.arange(len(pts))
            a, b = val[rows, prev], val[rows, first]
            frac = np.clip((a - 0.5) / np.maximum(a - b, 1e-6), 0.0, 1.0)
            depth = steps[prev] + frac * (steps[first] - steps[prev])
            never_in = ~seen[:, -1]                                      # thinner than the grid can see
            walked = np.where(never_in, 0.5 * pitch, np.where(came_out, depth, cap))
            cell = np.clip(np.round((pts - nrm * pitch * 0.8 - origin) / pitch).astype(int), 0, np.array(grid.shape) - 1)
            deep = 2 * near[cell[:, 0], cell[:, 1], cell[:, 2]] - pitch
            out[s:s + 40000] = np.maximum(walked, deep)            # (each way only ever reads a wall too thin, so the larger is nearer)
        return np.clip(out, 0.0, cap)
    return at, pitch


def thickness(verts, faces, field=None):
    """(wall thickness at every point in mm, capped at about 3 mm; the grid size used)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    at, pitch = field or _thickness_field(v, f)
    n = np.zeros_like(v)
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for c in range(3):
        np.add.at(n, f[:, c], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return at(v, n), pitch


def thickness_samples(verts, faces, field=None, count=20000):
    """Wall thickness at points spread evenly over the skin (a fair share of every face, big flat ones too)."""
    import trimesh
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    at, pitch = field or _thickness_field(v, f)
    mesh = trimesh.Trimesh(v, f, process=False)
    pts, fi = trimesh.sample.sample_surface(mesh, count, seed=1)
    return at(pts, mesh.face_normals[fi]), pitch


def overhang_area(verts, faces, angle=45.0):
    v = np.asarray(verts, dtype=np.float64)
    tri = v[np.asarray(faces)]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(fn, axis=1) / 2
    nz = fn[:, 2] / np.maximum(2 * area, 1e-12)
    low = tri[:, :, 2].min(axis=1) > v[:, 2].min() + 0.3
    down = (nz < -np.cos(np.radians(90 - angle))) & low
    return float(area[down].sum()), float(area.sum())


def report(verts, faces, pieces=None):
    """Everything the Inspect card shows, as plain words plus the thickness of every point (one byte each, tenths of mm)."""
    out = {}
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    # will it tip: judged on the biggest piece (a figure, not the little parts beside it)
    tv, tf = v, f
    if pieces and len(pieces) > 1:
        from . import repair
        big = max(pieces, key=lambda p: p.volume())
        tv, tf = repair.from_manifold(big)
    out["tip"] = will_it_tip(tv, tf)
    field = _thickness_field(v, f)
    per_point, pitch = thickness(v, f, field)
    out["thickness"] = base64.b64encode(np.clip(np.round(per_point * 10), 0, 250).astype(np.uint8).tobytes()).decode()
    t, _ = thickness_samples(v, f, field)
    thin = t < THIN_MM - 0.05                              # (a wall of exactly 1.2 mm is fine)
    thinnest = float(np.median(t[thin])) if thin.any() else 0.0
    if thin.mean() > 0.002:
        out["thin_text"] = (f"Some walls are thinner than {THIN_MM:g} mm (red, about {100 * thin.mean():.0f}% of the skin, about "
                            f"{max(thinnest, 0.1):.1f} mm thick): they may print weak or not at all. Make them thicker.")
    elif (t < OK_MM).mean() > 0.002:
        out["thin_text"] = f"No walls under {THIN_MM:g} mm. Orange parts are {THIN_MM:g} to {OK_MM:g} mm: thin, but they print."
    else:
        out["thin_text"] = f"Every wall is at least {OK_MM:g} mm thick."
    out["thin_text"] += f" (Measured to about {pitch:.1f} mm.)"
    down, total = overhang_area(v, f)
    out["overhang_text"] = ("Nothing faces down steeper than 45°, so it prints without supports." if down < 1.0 else
                            f"About {down / 100:.1f} cm² faces down steeper than 45° (red, {100 * down / max(total, 1):.0f}% of it): your slicer "
                            "will add supports there, or turn it to stand another way.")
    if pieces and 1 < len(pieces) <= 16:
        hits = []
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                vol = (pieces[i] ^ pieces[j]).volume()
                if vol > 0.01:
                    hits.append((i + 1, j + 1, vol))
        out["overlap_text"] = ("Parts " + ", ".join(f"{a} and {b} ({vol:.1f} mm³)" for a, b, vol in hits) + " run into each other." if hits
                               else f"None of the {len(pieces)} parts run into each other.")
    else:
        out["overlap_text"] = ""
    out["pitch"] = round(pitch, 2)
    return out
