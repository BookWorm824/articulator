"""Split a model into its own colours in a separate process.

Cutting each colour's skin out of a big, detailed sculpted model can crash the geometry library outright (a skin folds
through itself where the model is thin), and a crash there would close Articulator. So the split runs here, in its own
process: if it fails, only this helper stops, and the caller prints that piece in one colour instead.

The model is made lighter first (fewer, smoother triangles): a small game piece doesn't need a sculpt's full detail, and the
skins fold far less.

Run:  python -m app.colour_worker <model value> <project folder> <out .npz> [colours] [skin depth]
Writes: for each colour, its solid's points and triangles, and the colours as hex.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MOST_TRIANGLES = 60_000


def lighter(model):
    """The model with fewer triangles (at most MOST_TRIANGLES), its shape kept to a fraction of a millimetre."""
    tol = 0.05
    out = model
    while out.num_tri() > MOST_TRIANGLES and tol < 2.0:
        out = model.simplify(tol)
        tol *= 1.8
    return out


def _work(value, folder, out_path, count=6, depth=1.6):
    from . import models, scenes
    model = lighter(models.load(value, folder))
    parts, hexes = scenes.own_colours(value, folder, model, int(count), float(depth))
    arrays = {"hexes": np.array(hexes), "count": np.array(len(parts))}
    for n, (c, body) in enumerate(parts):
        mesh = body.to_mesh()
        arrays[f"c{n}"] = np.array(c)
        arrays[f"v{n}"] = np.asarray(mesh.vert_properties)[:, :3].astype(np.float64)
        arrays[f"t{n}"] = np.asarray(mesh.tri_verts).astype(np.int64)
    whole = model.to_mesh()
    arrays["mv"] = np.asarray(whole.vert_properties)[:, :3].astype(np.float64)
    arrays["mt"] = np.asarray(whole.tri_verts).astype(np.int64)
    np.savez(out_path, **arrays)


def own_colours(value, folder, count=6, depth=1.6, timeout=900):
    """The model's own colours, split in a separate process: (the lighter model, [(colour number, solid)], hexes).
    Plain-English ValueError if it can't be done (no colours, or the split failed)."""
    import manifold3d
    out = Path(tempfile.mkdtemp(prefix="articulator_colours_")) / "colours.npz"
    root = Path(__file__).resolve().parent.parent
    try:
        proc = subprocess.run([sys.executable, "-m", "app.colour_worker", str(value), str(folder), str(out), str(count), str(depth)],
                              cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise ValueError("Splitting this model into its colours took too long.") from None
    if proc.returncode != 0 or not out.exists():
        said = [ln for ln in (proc.stdout + proc.stderr).splitlines() if ln.startswith("NOTE: ")]
        raise ValueError(said[-1][6:] if said else "This model couldn't be split into its colours (it has very thin, detailed parts).")
    with np.load(out, allow_pickle=False) as z:
        def solid(v, t):
            return manifold3d.Manifold(manifold3d.Mesh64(vert_properties=v, tri_verts=t.astype(np.uint64)))
        parts = [(int(z[f"c{n}"]), solid(z[f"v{n}"], z[f"t{n}"])) for n in range(int(z["count"]))]
        model = solid(z["mv"], z["mt"])
        hexes = [str(h) for h in z["hexes"]]
    out.unlink(missing_ok=True)
    return model, parts, hexes


if __name__ == "__main__":
    try:
        _work(*sys.argv[1:4], *[float(a) for a in sys.argv[4:6]])
    except ValueError as e:
        print("NOTE: " + str(e))
        sys.exit(2)
