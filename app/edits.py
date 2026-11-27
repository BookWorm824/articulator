"""Slices and simple shapes: exact, hard-edged changes to a model, done by the computer rather than by brush.

  slice  cut everything off on one side of a flat plane (a flat base, a clean flat back)
  add    join on a box, cylinder or ball (a stand, a peg, a nose)
  cut    cut a box, cylinder or ball out of it (a hole for a magnet or a peg)
  trim   cut a drawn shape straight through the model, the way it was looked at (a window, a flat-sided base)
  keep   keep only what is inside a drawn shape (cut a model into a shape)

Each one is a line in the recipe. Where it goes is in percent of the model's size, like a joint, so it follows the
model if the height changes; how big a shape is stays in real millimetres, so a 6 mm magnet hole stays 6 mm.
"""
from __future__ import annotations

import manifold3d
import numpy as np

KINDS = ("slice", "add", "cut", "trim", "keep")
DRAWN = ("trim", "keep")      # made from a shape drawn on the view: an outline in mm, cut straight through
MOST_POINTS = 400
SHAPES = ("box", "cylinder", "ball")
SMALLEST_MM, LARGEST_MM = 0.5, 300.0
SINK = 0.3            # an added shape is sunk this much of its thickness into the model, so it holds on
POKE_MM = 0.5         # a cut-out starts this far outside the skin, so the hole opens cleanly


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("a direction of all zeros")
    return v / n


def frame(axis):
    """The shape's own directions: x across, y along, z = the axis (out of the skin). The page uses the same rule."""
    z = _unit(axis)
    ref = np.array([0.0, 1.0, 0.0]) if abs(z[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    x = _unit(np.cross(ref, z))
    y = np.cross(z, x)
    return x, y, z


def centre_of(item):
    """Where the middle of a shape sits: an added shape stands out of the skin, a cut-out goes into it."""
    p = np.asarray(item["at_mm"], dtype=float)
    z = frame(item["axis"])[2]
    h = float(item["size"][2])
    if item["do"] == "add":
        return p + z * (h / 2 - h * SINK)
    return p - z * (h / 2 - POKE_MM)


def shape_solid(item):
    """The box, cylinder or ball of one item, in place."""
    w, d, h = (float(s) for s in item["size"])
    if item["shape"] == "box":
        solid = manifold3d.Manifold.cube((w, d, h), True)
    elif item["shape"] == "cylinder":
        solid = manifold3d.Manifold.cylinder(h, w / 2, w / 2, 64, True)
    else:
        solid = manifold3d.Manifold.sphere(w / 2, 64)
    x, y, z = frame(item["axis"])
    c = centre_of(item)
    return solid.transform(np.column_stack([x, y, z, c]))


def describe(item) -> str:
    """One line for the list on the page."""
    if item["do"] == "slice":
        return "Slice"
    if item["do"] == "trim":
        return "Trim: a drawn shape cut away"
    if item["do"] == "keep":
        return "Trim: only a drawn shape kept"
    w, d, h = item["size"]
    if item["shape"] == "ball":
        size = f"{w:g} mm across"
    elif item["shape"] == "cylinder":
        size = f"{w:g} mm across, {h:g} mm {'long' if item['do'] == 'add' else 'deep'}"
    else:
        size = f"{w:g} × {d:g} × {h:g} mm"
    what = {"box": "Box", "cylinder": "Cylinder", "ball": "Ball"}[item["shape"]]
    return f"{what} {'added' if item['do'] == 'add' else 'cut out'}, {size}"


def drawn_solid(item, reach):
    """The drawn outline (mm, on a flat sheet through `at`, square to `axis`) pushed straight through the model."""
    pts = [(float(x), float(y)) for x, y in item["outline"]]
    cs = manifold3d.CrossSection([pts], manifold3d.FillRule.EvenOdd)
    if cs.area() < 0.5:
        raise ValueError("the drawn shape is too small")
    prism = cs.extrude(2 * reach).translate((0.0, 0.0, -reach))
    x, y, z = frame(item["axis"])
    return prism.transform(np.column_stack([x, y, z, np.asarray(item["at_mm"], dtype=float)]))


def apply(verts, faces, flags, items):
    """Do every slice and shape in order. items: dicts with do, shape, at_mm, axis, size.
    Returns (verts, faces, flags, notes): notes say, in plain words, anything that didn't go as planned."""
    from scipy.spatial import cKDTree

    from . import repair
    solid = repair.to_manifold(verts, faces)
    start_volume = solid.volume()
    notes = []
    for n, item in enumerate(items, 1):
        name = f"{describe(item)} ({n})"
        try:
            if item["do"] == "slice":
                keep = _unit(item["axis"])
                result = solid.trim_by_plane(tuple(keep), float(np.dot(keep, item["at_mm"])))
            elif item["do"] in DRAWN:
                lo, hi = np.asarray(solid.bounding_box()[:3]), np.asarray(solid.bounding_box()[3:])
                prism = drawn_solid(item, float(np.linalg.norm(hi - lo)) + 10.0)
                result = solid - prism if item["do"] == "trim" else solid ^ prism
            else:
                shape = shape_solid(item)
                result = solid + shape if item["do"] == "add" else solid - shape
        except ValueError as e:
            notes.append(f"{name}: skipped, {e}.")
            continue
        if result.is_empty() or result.volume() < start_volume * 0.02:
            notes.append(f"{name}: skipped, because it would take away nearly the whole model.")
            continue
        bits = sorted(result.decompose(), key=lambda b: -b.volume())
        if len(bits) > 1:
            loose = [b for b in bits[1:] if b.volume() >= max(2.0, bits[0].volume() * 0.005)]
            if item["do"] == "add" and loose and any(abs(b.volume() - shape.volume()) < shape.volume() * 0.05 for b in loose):
                notes.append(f"Warning: {name} doesn't touch the model, so it would print as a loose piece. Remove it and click right on the model.")
            elif loose:
                notes.append(f"Warning: {name} leaves {len(loose)} separate piece{'s' if len(loose) != 1 else ''} that would fall off. "
                             "They were kept so you can see them; remove the change or move it if that isn't what you wanted.")
            result = bits[0]
            for b in loose:
                result = result + b
        solid = result
    v, f = repair.from_manifold(solid)
    dist, near = cKDTree(np.asarray(verts, dtype=float)).query(v, k=1)
    new_flags = np.where(dist < 1e-3, np.asarray(flags)[near], 0).astype(np.uint8)
    return v, f, new_flags, notes
