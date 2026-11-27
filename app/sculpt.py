"""Sculpting by hand: brush strokes made in the 3D view, kept beside the recipe.

What is kept is how far each point of the model was moved, in a small file next to the recipe ("<part>_sculpt.npz").
The original model file is never touched. Distances are kept as fractions of the model's height, so the sculpting
grows and shrinks with it if the height is changed. When the model is rebuilt, each point finds where it was
before sculpting and moves the same amount again.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EXACT = 1e-4          # a point counts as the same point if it is within this fraction of the height of where it was


def file_for(folder: Path, part_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in part_id)
    return Path(folder) / f"{safe}_sculpt.npz"


def save(file: Path, base, moved, height: float) -> int:
    """Keep the sculpting: `base` is the model as it was before any sculpting, `moved` the same points after it.
    Returns how many points were moved (0 means nothing was sculpted and no file is kept)."""
    base = np.asarray(base, dtype=np.float64)
    moved = np.asarray(moved, dtype=np.float64).reshape(base.shape)
    offset = moved - base
    changed = int((np.linalg.norm(offset, axis=1) > 1e-5).sum())
    if not changed:
        if Path(file).exists():
            Path(file).unlink()
        return 0
    np.savez_compressed(file, rest=(base / height).astype(np.float32), offset=(offset / height).astype(np.float32),
                        height=np.float32(height))
    return changed


def apply(verts, file: Path, height: float):
    """Move the model's points the way they were sculpted. Returns (verts, how many points matched where they were).
    Points that don't match exactly (the model was repaired with other settings) take the moves of the points nearby."""
    from scipy.spatial import cKDTree
    data = np.load(file)
    rest = data["rest"].astype(np.float64) * height
    offset = data["offset"].astype(np.float64) * height
    verts = np.asarray(verts, dtype=np.float64)
    tree = cKDTree(rest)
    dist, idx = tree.query(verts, k=1, workers=-1)
    exact = dist < EXACT * height
    out = verts.copy()
    out[exact] += offset[idx[exact]]
    loose = ~exact
    if loose.any():                                      # blend the four nearest moves, closer ones counting more
        reach = 0.02 * height
        d4, i4 = tree.query(verts[loose], k=4, workers=-1)
        w = np.where(d4 < reach, 1.0 / (d4 + 1e-6), 0.0)
        total = w.sum(axis=1, keepdims=True)
        blended = np.where(total > 0, (w[:, :, None] * offset[i4]).sum(axis=1) / np.maximum(total, 1e-12), 0.0)
        out[loose] += blended
    return out, int(exact.sum())
