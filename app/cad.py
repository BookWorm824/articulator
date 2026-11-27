"""Articulator - the bridge between exact CAD solids (build123d) and meshes (manifold3d).

The rule: build the CAD side first, convert late. A CAD solid is only turned into
triangles at the last moment, at a fine tolerance, when it has to be cut into a mesh.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import repair

FINE = 0.008         # mm - how far the triangles may stray from the true CAD surface (the brief allows 0.05)


def to_mesh(shape, tolerance=FINE, angular=0.1):
    """Turn a CAD solid into a sealed triangle mesh. Returns (points, triangles)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    BRepTools.Clean_s(shape.wrapped)                         # forget triangles left over from an earlier, different tolerance
    BRepMesh_IncrementalMesh(shape.wrapped, tolerance, False, angular, True)     # False = the tolerance is in real mm
    points, tris, start = [], [], 0
    for face in shape.faces():
        place = TopLoc_Location()
        skin = BRep_Tool.Triangulation_s(face.wrapped, place)
        if skin is None:                                     # leaves a hole, which the sealed-mesh check then catches
            continue
        move = place.Transformation()
        count = skin.NbNodes()
        for i in range(1, count + 1):
            p = skin.Node(i).Transformed(move)
            points.append((p.X(), p.Y(), p.Z()))
        inside_out = face.wrapped.Orientation() == TopAbs_REVERSED
        for i in range(1, skin.NbTriangles() + 1):
            a, b, c = skin.Triangle(i).Get()
            tris.append((a - 1 + start, c - 1 + start, b - 1 + start) if inside_out else (a - 1 + start, b - 1 + start, c - 1 + start))
        start += count
    verts = np.array(points, dtype=np.float64).reshape(-1, 3)
    faces = np.array(tris, dtype=np.int64).reshape(-1, 3)
    verts, faces = repair._merge_points(verts, faces)        # CAD faces each bring their own copy of shared edges
    faces, _, _ = repair._drop_bad_faces(verts, faces)
    return repair._compact(verts, faces)


def to_manifold(shape, placement=None, tolerance=FINE, angular=0.1):
    """A CAD solid as something the mesh cutting engine accepts.
    `placement` is an optional (3x3 rotation, position) that moves it from its own frame into the model."""
    solid = None
    for attempt in dict.fromkeys(((tolerance, angular), (FINE / 2, 0.05), (FINE / 4, 0.03))):   # retry finer if it didn't seal
        verts, faces = to_mesh(shape, *attempt)
        if placement is not None:
            rot, pos = placement
            verts = verts @ np.asarray(rot).T + np.asarray(pos)
        solid = repair.to_manifold(verts, faces)
        if repair.manifold_ok(solid):
            return solid
        # where two rounded surfaces meet, the meshing can leave a hairline crack a few edges long: close it
        closed, closed_faces, loops = repair._fill_holes(verts, faces)
        if loops:
            solid = repair.to_manifold(closed, closed_faces)
            if repair.manifold_ok(solid) and abs(solid.volume() - shape.volume) <= 0.002 * abs(shape.volume) + 0.01:
                return solid
    raise ValueError("A CAD part could not be converted to a sealed mesh.")


def save(shape, path_without_ending: str | Path, tolerance=FINE, angular=0.1):
    """Save a CAD solid as both STEP (exact, opens in Fusion 360) and STL (for the slicer).
    The STL is written from the same checked, sealed mesh the tool works with - one sealed shell per solid.
    Returns (step file, stl file, the sealed pieces that were written)."""
    import trimesh
    from build123d import export_step
    base = Path(path_without_ending)
    base.parent.mkdir(parents=True, exist_ok=True)
    step, stl = base.with_name(base.name + ".step"), base.with_name(base.name + ".stl")
    export_step(shape, str(step))
    pieces = [to_manifold(solid, tolerance=tolerance, angular=angular) for solid in shape.solids()]
    vs, fs, start = [], [], 0
    for piece in pieces:
        v, f = repair.from_manifold(piece)
        vs.append(v)
        fs.append(f + start)
        start += len(v)
    trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=False).export(stl)
    return step, stl, pieces


def save_step(shape, path):
    """Save a CAD solid as STEP only (exact, opens in Fusion 360)."""
    from build123d import export_step
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    export_step(shape, str(path))
    return path


def join(*shapes):
    """Several CAD solids as one object, for saving together in a single file."""
    from build123d import Compound
    return Compound(children=list(shapes))
