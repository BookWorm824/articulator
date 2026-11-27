"""Finding a figure's legs and neck, so joints can be put there without clicking.

A figure made in Tripo arrives as one sealed lump. A beginner shouldn't have to know where a hip is: this looks at
the model the way you would. Sliced level from the feet up, the legs are the separate columns that stand under
the body until they join it. Sliced from the head towards the body, the neck is the narrowest place before the
body widens.

Everything is in the model's own millimetres as Articulator shows it: Z up, the front towards -Y, feet on z = 0.
Nothing here cuts anything: it only says where the joints should go (see joints.py for the cutting).
"""
from __future__ import annotations

import math

import numpy as np

STEP = 1.0                  # the model is looked at in slices this far apart (mm)
LEG_LEAST = 0.10            # a leg is at least this much of the figure's height before it joins the body
LEAN_MOST = 25.0            # a joint leans at most this many degrees away from straight up its leg or neck
NECK_NARROWS = 0.82         # a neck is narrower than the head by at least this much (its slice area against the head's)


def _middle(cs):
    """A flat shape's middle by weight and its area."""
    area = cx = cy = 0.0
    for ring in cs.to_polygons():
        p = np.asarray(ring, dtype=float)
        q = np.roll(p, -1, axis=0)
        w = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        area += w.sum() / 2
        cx += ((p[:, 0] + q[:, 0]) * w).sum() / 6
        cy += ((p[:, 1] + q[:, 1]) * w).sum() / 6
    if abs(area) < 1e-9:
        b = cs.bounds()
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), 0.0
    return (cx / area, cy / area), abs(area)


def _islands(solid, z, least):
    """The separate pieces of the model in a level slice at height z: [(middle (x, y), area, the shape)], biggest first."""
    out = []
    for c in solid.slice(float(z)).decompose():
        mid, area = _middle(c)
        if area >= least:
            out.append((mid, area, c))
    return sorted(out, key=lambda t: -t[1])


def _holds(cs, at):
    b = cs.bounds()
    if not (b[0] <= at[0] <= b[2] and b[1] <= at[1] <= b[3]):
        return False
    from manifold3d import CrossSection
    return not (CrossSection.circle(0.05, 6).translate((float(at[0]), float(at[1]))) ^ cs).is_empty()


def _lean(direction, most=LEAN_MOST, towards=(0.0, 0.0, 1.0)):
    """A direction kept within `most` degrees of `towards`."""
    d = np.asarray(direction, dtype=float)
    t = np.asarray(towards, dtype=float)
    d, t = d / (np.linalg.norm(d) + 1e-12), t / (np.linalg.norm(t) + 1e-12)
    if d @ t < 0:
        d = -d
    angle = math.degrees(math.acos(float(np.clip(d @ t, -1, 1))))
    if angle <= most:
        return d
    side = d - (d @ t) * t
    side /= np.linalg.norm(side) + 1e-12
    a = math.radians(most)
    return math.cos(a) * t + math.sin(a) * side


def find_legs(solid):
    """The figure's legs: the separate columns it stands on, each followed up from the ground to where it joins the
    body. Returns a list of {"at": where the joint goes (x, y, z), "axis": the way the leg runs there (pointing up),
    "width": how thick the leg is there, "long": how much leg hangs below the joint, "top": where it joins the body},
    left to right, front first. A figure that stands on one lump (a sitting dog, a snake) has none."""
    b = solid.bounding_box()
    tall = b[5] - b[2]
    least = (0.035 * tall) ** 2
    zs = np.arange(b[2] + STEP, b[2] + 0.75 * tall, STEP)
    rows = [_islands(solid, z, least) for z in zs]
    # the feet: the lowest slice (after the first couple of mm) that has the most separate pieces
    low = [i for i, z in enumerate(zs) if z - b[2] <= max(0.25 * tall, 4.0)]
    if not low:
        return []
    counts = [len(rows[i]) for i in low if len(rows[i]) >= 2]
    if not counts:
        return []
    most = max(set(counts), key=lambda c: (counts.count(c), c))      # how many pieces it usually stands on, low down
    start = next(i for i in low if len(rows[i]) == most)
    legs = []
    for mid, area, _ in rows[start]:
        track, areas = [(mid[0], mid[1], float(zs[start]))], [area]
        joined = None
        for i in range(start + 1, len(zs)):
            here = [t for t in rows[i] if _holds(t[2], track[-1][:2])]
            if not here:
                near = sorted(rows[i], key=lambda t: math.hypot(t[0][0] - track[-1][0], t[0][1] - track[-1][1]))
                here = near[:1] if near and math.hypot(near[0][0][0] - track[-1][0], near[0][0][1] - track[-1][1]) < 0.08 * tall else []
            if not here:
                break                                         # the column ends in the air: not a leg that joins a body
            m, a, _ = here[0]
            if a > 2.2 * float(np.median(areas)) or a > 1.6 * areas[-1]:
                joined = float(zs[i])                         # it has run into the body (or another leg)
                break
            track.append((m[0], m[1], float(zs[i])))
            areas.append(a)
        if joined is None or len(track) < 4:
            continue
        long = track[-1][2] - b[2]
        if long < LEG_LEAST * tall:
            continue
        # the joint goes a little below where the leg meets the body, where the leg is still its own shape
        width = math.sqrt(4 * float(np.median(areas[-6:])) / math.pi)
        drop = max(2.0, 0.2 * width)
        k = max(1, min(len(track) - 1, int(round(len(track) - 1 - drop / STEP))))
        lower = track[max(0, k - 6)]
        run = np.array(track[k]) - np.array(lower)
        axis = _lean(run if np.linalg.norm(run) > 1e-6 else (0, 0, 1))
        legs.append({"at": tuple(float(v) for v in track[k]), "axis": tuple(float(v) for v in axis),
                     "width": math.sqrt(4 * areas[k] / math.pi), "long": track[k][2] - b[2], "top": joined})
    return sorted(legs, key=lambda g: (round(g["at"][1] / (0.1 * tall)), g["at"][0]))


def find_neck(solid):
    """The figure's neck: going from the head towards the body, the narrowest place before the body widens.
    Returns {"at", "axis" (pointing from the body to the head), "width", "narrows": the neck's slice area against the
    head's} or None if there is no clear neck (a head that runs straight into the body)."""
    from . import repair
    verts, _ = repair.from_manifold(solid)
    b = solid.bounding_box()
    tall = b[5] - b[2]
    centre = verts.mean(axis=0)
    score = verts[:, 2] - verts[:, 1]                         # up and to the front: where a head is
    head = verts[score >= np.percentile(score, 90)].mean(axis=0)
    d = head - centre
    if np.linalg.norm(d) < 0.08 * tall:
        return None
    d /= np.linalg.norm(d)
    # turn the model so that "towards the head" is up, and look at it in level slices from the head down
    side = np.cross(d, (1.0, 0.0, 0.0))
    side = side / (np.linalg.norm(side) + 1e-12)
    turn = np.array([np.cross(side, d), side, d])             # rows: the new x, y and z
    turned = solid.transform(np.hstack([turn, np.zeros((3, 1))]))
    tb = turned.bounding_box()
    least = (0.03 * tall) ** 2
    zs = np.arange(tb[5] - STEP, tb[2] + STEP, -STEP)
    track, areas = [], []
    for z in zs:
        here = _islands(turned, z, least)
        if not here:
            if track:
                break
            continue
        if track:
            holding = [t for t in here if _holds(t[2], track[-1][:2])]
            pick = holding[0] if holding else min(here, key=lambda t: math.hypot(t[0][0] - track[-1][0], t[0][1] - track[-1][1]))
        else:
            pick = here[0]
        track.append((pick[0][0], pick[0][1], float(z)))
        areas.append(pick[1])
    if len(areas) < 12:
        return None
    areas = np.array(areas)
    smooth = np.convolve(np.pad(areas, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    top = int(np.argmax(smooth[:max(3, int(0.45 * len(smooth)))]))      # the head's widest place: within the first part of the way
    # the neck: going on from there, the first place it stops narrowing and widens again (into the body)
    k = None
    for i in range(top + 2, int(0.8 * len(smooth))):
        ahead = smooth[i + 1:i + 1 + max(4, int(0.12 * len(smooth)))]
        if len(ahead) and smooth[i] <= smooth[i - 1] and smooth[i] <= ahead.min() and ahead.max() >= 1.12 * smooth[i]:
            k = i
            break
    if k is None or smooth[k] > NECK_NARROWS * smooth[top]:
        return None
    lo, hi = track[min(len(track) - 1, k + 4)], track[max(0, k - 4)]
    run = turn.T @ (np.array(hi) - np.array(lo))              # from the body side to the head side, back in the model's own directions
    at = turn.T @ np.array(track[k])
    axis = _lean(run, towards=d)
    return {"at": tuple(float(v) for v in at), "axis": tuple(float(v) for v in axis), "width": math.sqrt(4 * float(areas[k]) / math.pi),
            "narrows": float(smooth[k] / smooth[top])}


def find(solid):
    """Where a figure's joints should go: {"legs": [...], "neck": {...} or None} (see find_legs and find_neck)."""
    return {"legs": find_legs(solid), "neck": find_neck(solid)}
