"""A keyring loop: a sturdy ring joined onto the model where it was clicked, so the toy can hang on a keychain.

The ring stands out from the skin with its hole facing sideways, sunk a little way into the body and held by a short
foot, so it doesn't snap off. Its sizes are real millimetres and never scale with the model: a split ring is the same
size whether the dog is 40 mm tall or 100 mm tall.
"""
from __future__ import annotations

import manifold3d
import numpy as np

HOLE_MM = 5.0        # the hole: a normal split ring's wire passes easily
THICK_MM = 3.0       # how thick the ring itself is (about seven 0.4 mm lines: strong in PLA)
CLEAR_MM = 1.5       # room between the skin and the bottom of the hole, for the ring's wire
FOOT_MM = 3.0        # how far the foot reaches into the body
SMALLEST = {"hole": 2.5, "thick": 1.6}
LARGEST = {"hole": 15.0, "thick": 8.0}


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("I couldn't tell which way the model's skin faces there. Click a slightly different spot.")
    return v / n


def frame(normal, front=(0.0, -1.0, 0.0)):
    """Three directions for the ring: out of the skin, across the hole (sideways), and the third one.
    On the top half of a model the loop leans towards straight up, the way a keychain hangs."""
    out = _unit(normal)
    if out[2] > -0.3:
        out = _unit(out + np.array([0.0, 0.0, 1.5]))
    side = np.cross(out, np.asarray(front, dtype=float))
    if np.linalg.norm(side) < 0.2:                       # clicked on the front or back: lay the hole the other way
        side = np.cross(out, [0.0, 0.0, 1.0])
    if np.linalg.norm(side) < 0.2:
        side = np.cross(out, [1.0, 0.0, 0.0])
    side = _unit(side)
    third = np.cross(side, out)
    return out, side, third


def loop_solid(point, normal, hole=HOLE_MM, thick=THICK_MM, front=(0.0, -1.0, 0.0)):
    """The ring and its foot as one solid, placed at `point` on the skin, standing out along `normal`."""
    hole = float(min(max(hole, SMALLEST["hole"]), LARGEST["hole"]))
    thick = float(min(max(thick, SMALLEST["thick"]), LARGEST["thick"]))
    p = np.asarray(point, dtype=float)
    out, side, third = frame(normal, front)
    tube = thick / 2
    middle = hole / 2 + tube                              # from the ring's centre to the middle of the tube
    centre = p + out * (hole / 2 + CLEAR_MM)
    ring = manifold3d.Manifold.revolve(manifold3d.CrossSection.circle(tube, 32).translate((middle, 0.0)), 64)
    # the ring is made lying flat round z: stand it up so its hole looks sideways
    turn = np.column_stack([out, third, side])
    ring = ring.transform(np.hstack([turn, centre.reshape(3, 1)]))
    # a short foot from inside the body up into the bottom of the ring, so it holds on a curved surface too
    reach = FOOT_MM + CLEAR_MM - 0.3                      # stops inside the bottom of the ring, clear of the hole
    foot = manifold3d.Manifold.cylinder(reach, thick * 0.75, thick * 0.6, 32)
    up = np.column_stack([side, third, out])
    foot = foot.transform(np.hstack([up, (p - out * FOOT_MM).reshape(3, 1)]))
    return ring + foot, centre


def add(verts, faces, flags, loop, front=(0.0, -1.0, 0.0)):
    """Join a keyring loop onto the model. loop: {"at": mm, "normal", "hole", "thick"}.
    Returns (verts, faces, flags, words). Each point keeps its problem colour; the ring's own points have none."""
    from scipy.spatial import cKDTree

    from . import repair
    body = repair.to_manifold(verts, faces)
    ring, centre = loop_solid(loop["at"], loop["normal"], loop.get("hole", HOLE_MM), loop.get("thick", THICK_MM), front)
    joined = body + ring
    bits = joined.decompose()
    words = None
    if len(bits) > 1:                                     # the ring didn't touch the model: it would print loose
        words = ("Warning: the keyring loop doesn't touch the model, so it would print as a loose ring. "
                 "Click Move the loop and click right on the model's skin.")
        joined = max(bits, key=lambda b: b.volume())
    v, f = repair.from_manifold(joined)
    old = np.asarray(verts, dtype=float)
    dist, near = cKDTree(old).query(v, k=1)
    new_flags = np.where(dist < 1e-3, np.asarray(flags)[near], 0).astype(np.uint8)
    return v, f, new_flags, words


def check_item(loop, pieces) -> dict:
    """The keyring loop as a line in the checks before printing."""
    from . import checks
    title = "Keyring loop"
    if loop.get("words"):
        return checks._item("warn", title, loop["words"])
    if on_moving_piece(pieces, loop):
        return checks._item("warn", title, "The loop is on a part that moves, so the keychain would pull on the joint and could pull it apart. "
                                           "Move the loop onto the body.")
    return checks._item("pass", title, f"A ring {loop['thick']:g} mm thick with a {loop['hole']:g} mm hole, sunk into the model with a foot "
                                       "so it holds. It stands out from the model and prints without supports.")


def on_moving_piece(pieces, loop) -> bool:
    """Is the loop on a piece that moves (a head, a tail) rather than on the biggest piece, the body?"""
    if len(pieces) < 2:
        return False
    foot = np.asarray(loop["at"], dtype=float) - _unit(loop["normal"]) * 1.0      # just inside the skin, in the foot
    probe = manifold3d.Manifold.sphere(0.3, 12).translate(tuple(float(x) for x in foot))
    holder = next((i for i, p in enumerate(pieces) if (p ^ probe).volume() > 1e-6), None)
    if holder is None:
        return False
    biggest = max(range(len(pieces)), key=lambda i: pieces[i].volume())
    return holder != biggest
