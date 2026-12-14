"""Starting from a lump of clay, and evening the clay out after big changes.

  start   a new project from a ball, an egg or a soft block, ready to sculpt
  even    save the model as it is now (sculpting, slices, shapes, keyring loop and all) as a new file beside the old
          one, and rebuild its skin evenly, so stretched, blocky places can take fine detail again. The old file is
          kept; nothing is overwritten.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

SHAPES = {
    # name: (size in mm across, front-to-back, tall), what it is
    "ball": ((40.0, 40.0, 40.0), "a ball"),
    "egg": ((32.0, 32.0, 44.0), "an egg"),
    "block": ((40.0, 30.0, 30.0), "a soft block"),
}


def lump(shape: str):
    """The starting clay: an evenly detailed closed surface. Returns (verts, faces) in mm, sitting on the bed."""
    if shape not in SHAPES:
        raise ValueError(f"I don't know the shape '{shape}'.")
    m = trimesh.creation.icosphere(subdivisions=6)
    v = np.asarray(m.vertices, dtype=np.float64)
    if shape == "block":                                  # push the ball out towards a box, keeping the corners soft
        e = 0.35
        v = np.sign(v) * np.abs(v) ** e
        v /= np.abs(v).max(axis=0)
    size = np.array(SHAPES[shape][0])
    v = v * (size / 2) / np.abs(v).max(axis=0)
    v[:, 2] -= v[:, 2].min()
    return v, np.asarray(m.faces)


def write_lump(folder: Path, name: str, shape: str) -> tuple[Path, float]:
    v, f = lump(shape)
    file = Path(folder) / f"{name}.stl"
    trimesh.Trimesh(v, f, process=False).export(file)
    return file, float(v[:, 2].max())


def next_file(folder: Path, part_id: str) -> Path:
    """A new file name for evened-out clay that never replaces an earlier one: dog_clay1.stl, dog_clay2.stl..."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in part_id)
    n = 1
    while (Path(folder) / f"{safe}_clay{n}.stl").exists():
        n += 1
    return Path(folder) / f"{safe}_clay{n}.stl"


def moved_joint(at_percent, old_size, new_lo, new_hi, drop):
    """A joint kept in percent of the old model's box -> percent of the new one, so it stays on the same spot.
    The old box is the model before slices lowered it (drop); the new one is the evened clay's own box."""
    from .project import mm_to_percent, percent_to_mm
    mm = np.asarray(percent_to_mm(at_percent, old_size), dtype=float) - [0.0, 0.0, drop]
    centre = (np.asarray(new_lo) + np.asarray(new_hi)) / 2
    mm = mm - [centre[0], centre[1], new_lo[2]]            # the repair puts the new model in the middle of the bed
    size = np.asarray(new_hi) - np.asarray(new_lo)
    return [round(float(x), 2) for x in mm_to_percent(mm.tolist(), size.tolist())]


def even(verts, faces, detail=400, progress=lambda m: None):
    """Rebuild the skin evenly from a fine grid, then smooth away the grid's little steps without shrinking the shape.
    Returns (verts, faces): many small even triangles (the repair thins them to the recipe's count afterwards)."""
    from . import repair
    progress("Evening out the clay: rebuilding the skin from a fine grid…")
    (v, f), _ = repair._voxel_remesh(np.asarray(verts, dtype=np.float64), np.asarray(faces), detail)
    progress("Evening out the clay: smoothing away the grid's steps…")
    m = trimesh.Trimesh(v, f, process=False)
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=14)
    return np.asarray(m.vertices), np.asarray(m.faces)


def snapshot_files(folder: Path, part_id: str) -> tuple[Path, Path]:
    """Where the recipe is kept as it was before the clay was first rebuilt into a new file (by saving fine detail or
    evening out), so "Start over" can go all the way back: (copy of the recipe, copy of the brush strokes)."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in part_id)
    return Path(folder) / f"{safe}_before_clay.yaml", Path(folder) / f"{safe}_before_clay_sculpt.npz"


def keep_snapshot(recipe_path: Path, part_id: str, sculpt_file: Path) -> bool:
    """Keep the recipe (and any brush strokes) as they are now, unless a copy was kept already. True if kept now."""
    import shutil
    text, strokes = snapshot_files(Path(recipe_path).parent, part_id)
    if text.exists():
        return False
    shutil.copyfile(recipe_path, text)
    if Path(sculpt_file).exists():
        shutil.copyfile(sculpt_file, strokes)
    return True


def read_detail_mesh(blob: bytes, most_faces: int = 2_000_000):
    """The sculpted skin sent by the page: uint32 points, uint32 triangles, then float32 x y z for each point and
    uint32 a b c for each triangle. Returns (verts, faces) or raises ValueError with a plain reason."""
    if len(blob) < 8:
        raise ValueError("nothing was sent")
    nv, nf = np.frombuffer(blob[:8], dtype="<u4")
    nv, nf = int(nv), int(nf)
    if nv < 4 or nf < 4 or nf > most_faces or len(blob) != 8 + nv * 12 + nf * 12:
        raise ValueError("the sizes don't add up")
    verts = np.frombuffer(blob[8:8 + nv * 12], dtype="<f4").reshape(-1, 3).astype(np.float64)
    faces = np.frombuffer(blob[8 + nv * 12:], dtype="<u4").reshape(-1, 3).astype(np.int64)
    if not np.isfinite(verts).all() or faces.max() >= nv:
        raise ValueError("some points are broken")
    return verts, faces


def next_piece(folder: Path, part_id: str) -> Path:
    """A file name for a piece made from the protected area that never replaces an earlier one: dog_piece1.stl..."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in part_id)
    n = 1
    while (Path(folder) / f"{safe}_piece{n}.stl").exists():
        n += 1
    return Path(folder) / f"{safe}_piece{n}.stl"


SCENE_OPS = {0: "model", 1: "join", 2: "cut", 3: "apart", 4: "overlap", 5: "peg"}


def read_scene(blob: bytes, most_faces: int = 3_000_000):
    """The sculpture sent by the page: uint32 how many skins, then for each: uint32 what to do (0 the model, 1 join on,
    2 cut out, 3 separate part, 4 keep the overlap, 5 a loose peg), uint32 points, uint32 triangles, float32 x y z..., uint32 a b c...
    Returns [(what, verts, faces)], the model first. ValueError if it doesn't add up."""
    if len(blob) < 4:
        raise ValueError("nothing was sent")
    n = int(np.frombuffer(blob[:4], dtype="<u4")[0])
    if not 1 <= n <= 200:
        raise ValueError("too many skins")
    at, out, total = 4, [], 0
    for _ in range(n):
        if len(blob) < at + 12:
            raise ValueError("cut short")
        op, nv, nf = (int(x) for x in np.frombuffer(blob[at:at + 12], dtype="<u4"))
        at += 12
        size = nv * 12 + nf * 12
        if op not in SCENE_OPS or nv < 4 or nf < 4 or len(blob) < at + size:
            raise ValueError("a skin doesn't add up")
        verts = np.frombuffer(blob[at:at + nv * 12], dtype="<f4").reshape(-1, 3).astype(np.float64)
        faces = np.frombuffer(blob[at + nv * 12:at + size], dtype="<u4").reshape(-1, 3).astype(np.int64)
        at += size
        total += nf
        if not np.isfinite(verts).all() or faces.max() >= nv or total > most_faces:
            raise ValueError("a skin is broken")
        out.append((SCENE_OPS[op], verts, faces))
    if at != len(blob) or out[0][0] != "model":
        raise ValueError("the model has to come first")
    return out


def peg_hole(verts, gap):
    """The hole for a loose peg: the peg made `gap` mm bigger all round and at both ends. A peg is a cylinder, so its
    own three directions (the long way is its axis) are found from its points, and the gap is added along each; it
    never grows with the size of the model."""
    v = np.asarray(verts, dtype=np.float64)
    c = v.mean(axis=0)
    _, _, way = np.linalg.svd(v - c, full_matrices=False)
    local = (v - c) @ way.T
    half = np.abs(local).max(axis=0)
    return (local * ((half + gap) / np.maximum(half, 1e-6))) @ way + c


def combine_scene(meshes):
    """The model with every piece joined on, kept only where it overlaps, or cut out (in that order, so a hole cuts
    through a piece joined on too); separate parts come back on their own. {model, apart, notes}"""
    from . import repair
    notes, apart = [], []
    model = repair.to_manifold(meshes[0][1], meshes[0][2])
    joins, overlaps, cuts, pegs = [], [], [], []
    for n, (op, v, f) in enumerate(meshes[1:], 1):
        if op == "peg":
            pegs.append((v, f))
            continue
        try:
            solid = repair.to_manifold(v, f)
            if solid.is_empty() or solid.volume() < 0.01:
                raise ValueError("empty")
        except Exception:                                      # noqa: BLE001 - one bad piece mustn't spoil the rest
            notes.append(f"Piece {n} couldn't be used (its skin isn't closed), so it was left out.")
            continue
        {"join": joins, "overlap": overlaps, "cut": cuts, "apart": apart}[op].append(solid)
    for s in joins:
        model = model + s
    for s in overlaps:
        model = model ^ s
    for s in cuts:
        model = model - s
    if model.is_empty() or model.volume() < 0.01:
        return {"model": None, "apart": apart, "notes": ["That would leave nothing of the model. Change what the pieces do and save again."]}
    if pegs:
        model, apart, more = _fit_pegs(model, apart, pegs)
        notes += more
    bits = sorted(model.decompose(), key=lambda b: -b.volume())
    loose = [b for b in bits[1:] if b.volume() >= 1.0]
    if loose:
        many = len(loose) > 1
        notes.append(f"{len(loose)} piece{'s' if many else ''} {'do' if many else 'does'}n't touch the model, so "
                     f"{'they print' if many else 'it prints'} loose. Push {'them' if many else 'it'} into the model a little, "
                     "or make it a separate part.")
    return {"model": model, "apart": apart, "notes": notes}


def _fit_pegs(model, apart, pegs):
    """Each loose peg cuts a hole (your push fit bigger all round) into the model and into the separate parts it
    reaches, and is saved as a little part of its own. A peg whose hole would break out through the outside is left
    out, with a note. Returns (model, apart parts, notes)."""
    from . import calibrate, repair
    gap = float(calibrate.current()["fit"])
    notes, loose = [], []
    for v, f in pegs:
        try:
            peg = repair.to_manifold(v, f)
            hole = repair.to_manifold(peg_hole(v, gap), f)
        except Exception:                                      # noqa: BLE001
            notes.append("A peg couldn't be made, so it was left out: glue that part on instead.")
            continue
        reach = [k for k, s in enumerate([model] + apart) if (hole ^ s).volume() > 0.01 * hole.volume()]
        if len(reach) < 2:
            notes.append("A peg doesn't reach across the cut, so it was left out: glue that part on instead.")
            continue
        whole = model
        for s in apart:
            whole = whole + s
        if (hole - whole).volume() > 0.03 * hole.volume():
            notes.append("A peg would break out through the side, so it was left out: glue that part on, or cut it "
                         "where the clay is thicker.")
            continue
        model = model - hole
        apart = [s - hole if k + 1 in reach else s for k, s in enumerate(apart)]
        loose.append(peg)
    if loose:
        notes.append(f"{len(loose)} loose peg{'s' if len(loose) != 1 else ''} saved as {'their' if len(loose) != 1 else 'its'} own "
                     f"part{'s' if len(loose) != 1 else ''}; the holes are {gap:g} mm bigger all round (your push fit), "
                     "whatever size you print it.")
    return model, apart + loose, notes
