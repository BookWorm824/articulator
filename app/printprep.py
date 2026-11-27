"""Getting a sculpted model ready to print (sculpt studio B6).

  hollow     the model with its inside taken out, leaving walls of an even thickness, and drain holes (one at the
             bottom, one at the top) so resin or loose powder can get out; a big model then uses far less material
  summary    how big it is, how much it holds and roughly what it weighs in PLA, and how many triangles it has

Hollowing works on a fine grid of little cubes: how deep each cube sits inside the model is measured, and the inside
surface is drawn where that depth equals the wall. It is then cut out of the exact model, so the outside is untouched.
"""
from __future__ import annotations

import numpy as np

PLA_G_PER_CM3 = 1.24
WALL_RANGE = (1.2, 10.0)
DRAIN_RANGE = (1.5, 10.0)
MOST_CELLS = 220                  # grid cells along the longest side (keeps it to a few seconds)


def summary(verts, faces):
    """{size [mm], volume_cm3, grams (if printed solid in PLA), triangles}."""
    from . import repair
    v = np.asarray(verts, dtype=np.float64)
    solid = repair.to_manifold(v, np.asarray(faces))
    vol = float(solid.volume()) / 1000.0
    size = (v.max(axis=0) - v.min(axis=0)).round(1).tolist()
    return {"size": size, "volume_cm3": round(vol, 1), "grams": round(vol * PLA_G_PER_CM3, 1), "triangles": int(len(faces))}


def _middle_of_floor(cavity, z_lo, z_hi, fallback):
    """Where the drain goes: the middle of the cavity's floor (a slice a little above its lowest point), so it comes up
    through the bottom and not through a side wall. The lowest point itself if the middle isn't inside."""
    import manifold3d
    z = z_lo + min(1.0, (z_hi - z_lo) / 4)
    try:
        sec = cavity.slice(z)
        if sec.is_empty():
            return fallback
        biggest = max(sec.decompose(), key=lambda c: c.area())
        pts = np.vstack(biggest.to_polygons())
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        probe = manifold3d.CrossSection.square((0.2, 0.2), True).translate((cx, cy))
        if (biggest ^ probe).area() > 0.03:
            return np.array([cx, cy, z])
        return np.array([float(fallback[0]), float(fallback[1]), z])
    except Exception:                                              # noqa: BLE001 - odd shapes keep the lowest point
        return fallback


def hollow(verts, faces, wall, drain=0.0, progress=lambda m: None):
    """The model hollowed out with walls `wall` mm thick, and (if drain > 0) a drain hole of that size at the bottom and
    a vent at the top. Returns (verts, faces, notes). The model is returned unchanged, with a note, if it is too thin."""
    import manifold3d
    from scipy import ndimage
    from skimage import measure
    from . import repair
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    solid = repair.to_manifold(v, f)
    lo, hi = v.min(axis=0), v.max(axis=0)
    longest = float((hi - lo).max())
    pitch = max(longest / MOST_CELLS, wall / 5.0)
    progress("Hollowing it out: measuring how deep the inside goes…")
    grid, origin = repair._grid_solid(v, f, pitch)
    depth = ndimage.distance_transform_edt(grid) * pitch            # how far inside each cube is, in mm
    depth = ndimage.gaussian_filter(depth, 0.7)
    if depth.max() <= wall + pitch:
        return v, f, [f"It is too thin to hollow with {wall:g} mm walls, so it stays solid."]
    progress("Hollowing it out: drawing the inside…")
    iv, jf, _, _ = measure.marching_cubes(depth, level=wall + 0.8 * pitch)    # (depth is measured from the cubes' middles, and softened)
    iv = iv * pitch + origin
    jf = np.asarray(jf, dtype=np.int64)[:, ::-1]
    try:
        inner = repair.to_manifold(iv, jf)
    except Exception:                                              # noqa: BLE001 - a ragged inside: leave it solid
        return v, f, ["The inside came out too ragged to cut out, so it stays solid. Try a thicker wall."]
    if inner.is_empty() or inner.volume() < 1.0:
        return v, f, [f"There is no room inside for {wall:g} mm walls, so it stays solid."]
    # the cavity never pokes out: only what is safely inside the outside is taken away
    inner = inner ^ solid
    out = solid - inner
    notes = [f"Hollowed with {wall:g} mm walls: {inner.volume() / 1000:.1f} cm3 less to print."]
    if drain > 0:
        bits = sorted(inner.decompose(), key=lambda b: -b.volume())
        cav_v, _ = repair.from_manifold(bits[0])
        low = cav_v[np.argmin(cav_v[:, 2])]
        top = cav_v[np.argmax(cav_v[:, 2])]
        low = _middle_of_floor(bits[0], float(low[2]), float(top[2]), low)
        r = drain / 2
        hole = manifold3d.Manifold.cylinder(float(low[2] - lo[2]) + 2 * r + 1, r, r, 32).translate((float(low[0]), float(low[1]), float(lo[2]) - 1))
        vent = manifold3d.Manifold.cylinder(float(hi[2] - top[2]) + 2 * r + 1, r, r, 32).translate((float(top[0]), float(top[1]), float(top[2]) - 2 * r))
        out = out - hole - vent
        notes.append(f"Two {drain:g} mm holes let it drain: one in the bottom, one at the top.")
        if len(bits) > 1:
            notes.append(f"{len(bits) - 1} small pocket{'s are' if len(bits) > 2 else ' is'} closed off inside; that's fine for a filament printer.")
    ov, of = repair.from_manifold(out)
    return np.asarray(ov, dtype=np.float64), np.asarray(of), notes
