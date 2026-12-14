"""Articulator - finding the spine and placing joints along it by itself.

The body is sliced like a loaf of bread along its long direction. The middle of each
slice gives the centreline (the spine). N joints are spread evenly along it, and each
one then slides a little way to where the body is thickest nearby, because thin necks
are where joints break. Spots too thin to hold a ball are skipped, and any joint you
placed yourself wins over an automatic one in the same place.
"""
from __future__ import annotations

import numpy as np

ALONG = {"front-to-back": (0.0, 1.0, 0.0), "side-to-side": (1.0, 0.0, 0.0), "up-and-down": (0.0, 0.0, 1.0)}
STEP_MM = 1.0            # distance between slices
RASTER_MM = 0.5          # each slice is measured on a grid this fine
WINDOW = 0.30            # a joint may slide this fraction of the spacing either way to find a thicker spot
WIDER = 0.48             # ...and this far to get clear of a leg, if there is no clean spot closer
MAX_LEAN = 25.0          # the cut follows the spine's curve, but never leans more than this many degrees
LUMPY = 0.85             # a slice filling less than this share of its own outline (dents filled in) has a leg or wing in it...
ROUND = 0.95             # ...unless it fills this much, or
REACH = 2.0              # ...its skin is never further than this many times its thickness from the middle
MARGIN_MM = 2.0          # a cut stays this far clear of the nearest leg, so its sloped faces don't shave it
PULL = 0.03              # how strongly a joint is held to its even position: only enough to settle a tie
TRIES = 8                # how many nearby spots are test-cut before settling for an untidy one
CRUMB_MM3 = 2.0          # pieces smaller than this are crumbs, not parts of the toy
APART = 0.6              # neighbouring joints stay at least this fraction of the even spacing apart...
APART_MM = 8.5           # ...and never closer than this: the smallest ball (4 mm) plus its walls, neck root and gap
TALL = 1.5               # a model this many times taller than it is long gets an up-and-down spine
# a mini flexi figure lies face up with its head towards the back of the bed: where its neck and waist are, as shares of
# its length from the top of the head (a chibi figure's head is big, so the neck is a third of the way down or more)
FIGURE_SPOTS = (("Neck", 0.22, 0.48), ("Waist", 0.52, 0.70))
FIGURE_APART = 0.25      # the neck and waist joints stay at least this share of the figure's length apart (each needs its own body)


def choose_direction(size, along="auto"):
    """Which way the spine runs. Returns (name, unit vector)."""
    if along in ALONG:
        return along, np.array(ALONG[along])
    x, y, z = (float(s) for s in size)
    if z > TALL * max(x, y):                      # a tall thin thing: a standing snake, a tower
        name = "up-and-down"
    else:                                         # flexi toys lie flat, so the spine is the longest way along the bed
        name = "front-to-back" if y >= x else "side-to-side"
    return name, np.array(ALONG[name])


def _frame_rows(d):
    helper = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, d)
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(d, x), d])       # rows: two directions across the slice, then the spine direction


def _outline_facts(polys):
    """For one blob of a slice: its area, the middle of its fattest part (the centre of the biggest
    circle that fits inside it), that circle's radius, and how far the skin reaches from there.
    Using the fattest part rather than the plain middle keeps the spine in the trunk where a leg joins."""
    from scipy.ndimage import distance_transform_edt
    from skimage.draw import polygon as fill
    area = 0.0
    signed = []
    for p in polys:
        x, y = p[:, 0], p[:, 1]
        a = float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)
        signed.append(a)
        area += a
    if area < 0.05:
        return None
    every = np.vstack(polys)
    lo = every.min(axis=0) - 2 * RASTER_MM
    shape = np.ceil((every.max(axis=0) - lo) / RASTER_MM).astype(int) + 3
    grid = np.zeros(shape, dtype=bool)
    for p, a in sorted(zip(polys, signed), key=lambda pa: -pa[1]):       # outlines first, then holes punched out
        rr, cc = fill((p[:, 0] - lo[0]) / RASTER_MM, (p[:, 1] - lo[1]) / RASTER_MM, shape)
        grid[rr, cc] = a > 0
    if not grid.any():
        return None
    depth = distance_transform_edt(grid)
    top = float(depth.max())
    core = np.argwhere(depth >= 0.95 * top)                              # the fattest region, not one jittery cell
    mid = core.mean(axis=0)
    cell = core[np.argmin(np.linalg.norm(core - mid, axis=1))]
    c = lo + cell * RASTER_MM
    r_in = max(0.0, float(depth[cell[0], cell[1]]) * RASTER_MM - RASTER_MM / 2)
    r_out = float(np.linalg.norm(every - c, axis=1).max())
    try:
        from scipy.spatial import ConvexHull
        solid = min(1.0, area / ConvexHull(every).volume)                # 1 = a plain rounded shape; lower = lobes sticking out
    except Exception:
        solid = 1.0
    return {"area": area, "c": c, "r_in": r_in, "r_out": r_out, "solid": solid, "polys": polys}


def measure(solid, direction):
    """Slice the body along `direction` and follow its main trunk from end to end.
    Returns a list of stations: s (mm along), centre (3D point), r_in, r_out, area, crowded (other parts close by)."""
    d = np.asarray(direction, dtype=float)
    rows = _frame_rows(d)
    local = solid.transform(np.hstack([rows, np.zeros((3, 1))]))
    box = local.bounding_box()
    heights = np.arange(box[2] + STEP_MM / 2, box[5], STEP_MM)
    slices = []
    for z in heights:
        blobs = [f for f in (_outline_facts(c.to_polygons()) for c in local.slice(float(z)).decompose()) if f]
        slices.append(blobs)
    if not any(slices):
        return []
    # start at the fattest slice anywhere and follow the trunk both ways
    start = max(range(len(slices)), key=lambda i: max((b["area"] for b in slices[i]), default=0.0))
    chosen = {start: max(slices[start], key=lambda b: b["area"])}
    for step in (1, -1):
        i, last = start + step, chosen[start]
        while 0 <= i < len(slices) and slices[i]:
            reach = last["r_out"] * 1.5 + 2.0
            close = [b for b in slices[i] if np.linalg.norm(b["c"] - last["c"]) <= reach]
            if not close:
                break                                           # what is left here is a different part, not more of this one
            nearest = min(close, key=lambda b: np.linalg.norm(b["c"] - last["c"]))
            biggest = max(close, key=lambda b: b["area"])
            chosen[i] = last = biggest if nearest["area"] < 0.25 * biggest["area"] else nearest   # don't follow a crumb
            i += step
    flat_side = np.cross([0.0, 0.0, 1.0], d)                    # across the body, level with the bed
    flat_side = flat_side / np.linalg.norm(flat_side) if np.linalg.norm(flat_side) > 0.3 else None
    stations = []
    for i in sorted(chosen):
        b = chosen[i]
        every = np.vstack(b["polys"])
        across = (float(np.ptp(every @ np.array([rows[0] @ flat_side, rows[1] @ flat_side]))) if flat_side is not None
                  else 2 * b["r_out"])
        reach = b["r_out"] * 1.15 + 1.5                         # roughly how far the cut would reach
        crowded = any(float(np.linalg.norm(p - b["c"], axis=1).min()) < reach
                      for other in slices[i] if other is not b for p in other["polys"])
        centre = b["c"][0] * rows[0] + b["c"][1] * rows[1] + heights[i] * rows[2]
        stations.append({"s": float(heights[i]), "centre": centre, "r_in": b["r_in"], "r_out": b["r_out"],
                         "area": b["area"], "crowded": crowded, "solid": b["solid"], "across": across})
    return stations


def _tangents(stations, d, length):
    """The direction the spine is heading at each station: smoothed, and never leaning far from straight."""
    pts = np.array([st["centre"] for st in stations])
    n = len(pts)
    half = max(2, int(0.06 * length / STEP_MM))
    # where the centre jumps (a head sitting above a chest), the spine has a step in it, not a slope:
    # work out the heading on each side of the step separately
    sideways = pts - np.outer(pts @ d, d)
    jump = np.linalg.norm(np.diff(sideways, axis=0), axis=1) > 2.5 * STEP_MM
    run = np.concatenate([[0], np.cumsum(jump)])
    first = {r: int(np.argmax(run == r)) for r in set(run.tolist())}
    last = {r: int(n - 1 - np.argmax(run[::-1] == r)) for r in set(run.tolist())}
    smooth = np.array([pts[max(first[run[i]], i - half):min(last[run[i]], i + half) + 1].mean(axis=0) for i in range(n)])
    out = []
    limit = np.tan(np.radians(MAX_LEAN))
    for i in range(n):
        a, b = smooth[max(first[run[i]], i - half)], smooth[min(last[run[i]], i + half)]
        t = b - a
        along = float(t @ d)
        if along < 1e-6:
            out.append(d.copy())
            continue
        side = t - along * d
        lean = np.linalg.norm(side) / along
        if lean > limit:
            side *= limit / lean
        t = d * along + side
        out.append(t / np.linalg.norm(t))
    return out


def test_cut(solid, body, at, axis, thickness=0.8, swing=20.0):
    """Slice the model at one spot, the way a joint would, and count the pieces it falls into.
    Two is a clean cut. More means the cut also went through a leg, an ear or another part."""
    import manifold3d
    from . import joints as J
    dist, _ = J.slice_radii(body, at, axis)
    if not np.isfinite(dist).all():
        return 0
    radius = float(dist.max()) * 1.15 + 1.5
    turn = np.hstack([J.frame(axis), np.asarray(at, dtype=float).reshape(3, 1)])
    # the same shape a ball joint cuts: flat in the middle, opening out towards the rim so the joint can bend
    flat = max(J.MIN_BALL_MM, float(dist.min())) / 2 + 0.25
    lean = np.tan(np.radians(swing / 2))
    half = thickness / 2
    pieces = []
    for _ in range(4):
        rim = max(radius, flat + 0.5)
        rise = (rim - flat) * lean
        outline = [(0, -half), (flat, -half), (rim, -half - rise), (rim, half + rise), (flat, half), (0, half)]
        slab = manifold3d.CrossSection([np.array(outline)]).revolve(64).transform(turn)
        pieces = [p for p in (solid - slab).decompose() if p.volume() >= CRUMB_MM3]
        if len(pieces) >= 2:
            break
        radius *= 1.4                                           # the cut didn't go all the way through: widen it
    return len(pieces)


def _figure_spots(solid, body, stations, s, tangents, min_width, min_wide, taken, report):
    """The neck and the waist of a figure lying face up with its head at the far end: the narrowest spot (side to side)
    in each stretch, preferring one that a test cut splits cleanly."""
    from . import joints as J
    s0, s1 = float(s[0]), float(s[-1])
    length = s1 - s0
    report["asked"] = len(FIGURE_SPOTS)
    out = []
    for k, (label, f0, f1) in enumerate(FIGURE_SPOTS, 1):
        lo, hi = s1 - f1 * length, s1 - f0 * length          # measured down from the head
        apart = max(APART_MM, FIGURE_APART * length)
        window = [i for i in range(len(stations)) if lo <= s[i] <= hi and all(abs(s[i] - t) >= apart for t in taken)]
        if any(lo <= t <= hi for t in taken):
            report["notes"].append(f"The {label.lower()} joint was left out because one of your own joints is already there.")
            continue
        ok = [i for i in window if 2 * stations[i]["r_in"] >= min_width and stations[i]["across"] >= min_wide]
        if not ok:
            report["notes"].append(f"The {label.lower()} joint was skipped: the body is too thin or too narrow there for a "
                                   f"{'flexi' if min_wide else 'ball'} joint.")
            continue
        ok.sort(key=lambda i: stations[i]["across"])
        best = next((i for i in ok[:TRIES] if test_cut(solid, body, np.array(stations[i]["centre"]), tangents[i]) == 2), ok[0])
        at, axis = np.array(stations[best]["centre"]), tangents[best]
        dist, _ = J.slice_radii(body, at, axis)
        if not np.isfinite(dist).all():
            report["notes"].append(f"The {label.lower()} joint was skipped: I couldn't measure the body there.")
            continue
        taken.append(float(s[best]))
        out.append({"id": f"auto{k}", "number": k, "type": "ball", "at": [float(x) for x in at],
                    "axis": [float(x) for x in axis], "auto": True, "label": label})
    report["placed"] = len(out)
    return out, report


def place(solid, body, size, n, min_width, along="auto", manual=(), kind="ball", min_wide=0.0, figure=False):
    """Choose where N automatic joints go.

    solid      the repaired model (manifold3d)
    body       joints.Body of the same model, for exact measuring
    size       the model's box in mm
    min_width  the thinnest body that can hold the smallest ball joint with proper walls
    manual     positions (mm) of the joints placed by hand: they win over automatic ones nearby
    kind       the joints' type, for the notes ("flexi" joints need much less thickness than balls)
    min_wide   how wide the body must be across, too (a flexi joint lies flat and needs room side to side)
    figure     a figure lying face up, head towards the back: one joint at the neck and one at the waist (n is ignored)
    Returns (joints, report). Each joint is {"id", "number", "at", "axis", "auto": True}.
    """
    from . import joints as J
    name, d = choose_direction(size, along)
    report = {"along": name, "asked": int(n), "placed": 0, "length": 0.0, "notes": []}
    if n <= 0:
        return [], report
    stations = measure(solid, d)
    if len(stations) < 10:
        report["notes"].append("I couldn't find a body to follow in that direction.")
        return [], report
    s = np.array([st["s"] for st in stations])
    s0, s1 = float(s[0]), float(s[-1])
    length = s1 - s0
    report["length"] = round(length, 1)
    spacing = length / (n + 1)
    tangents = _tangents(stations, d, length)
    thickest = max(st["r_in"] for st in stations)
    apart = round(max(APART * spacing, APART_MM), 1)
    # your own joints that sit on the spine: they win, and automatic joints keep their distance from them
    taken = []
    for m in manual:
        m = np.asarray(m, dtype=float)
        i = int(np.argmin(np.abs(s - float(m @ d))))
        off = (m - stations[i]["centre"]) - ((m - stations[i]["centre"]) @ d) * d
        if s0 - 1 <= float(m @ d) <= s1 + 1 and np.linalg.norm(off) < stations[i]["r_out"]:
            taken.append(float(m @ d))
    own = list(taken)
    if figure:
        return _figure_spots(solid, body, stations, s, tangents, min_width, min_wide, taken, report)
    plain = [not st["crowded"] and (st["solid"] >= ROUND or (st["solid"] >= LUMPY and st["r_out"] <= REACH * max(st["r_in"], 1e-6)))
             for st in stations]                                # True where the slice is just trunk: no leg, ear or wing in it
    out = []
    for k in range(1, n + 1):
        label = f"Automatic joint {k}"
        target = s0 + k * spacing
        if any(abs(m - target) < 0.5 * spacing for m in own):
            report["notes"].append(f"{label} was left out because one of your own joints is already there.")
            continue

        def free(i):
            return all(abs(s[i] - t) >= apart for t in taken)

        window = [i for i in range(len(stations)) if abs(s[i] - target) <= WINDOW * spacing and free(i)]
        if not window:
            report["notes"].append(f"{label} was skipped: it would be less than {apart:g} mm from the joint next to it, "
                                   "too close for both to have proper walls. Use fewer joints.")
            continue
        def across(i):                                          # how wide the body is there, side to side along the bed
            return stations[i]["across"]

        fat = [i for i in window if 2 * stations[i]["r_in"] >= min_width and across(i) >= min_wide]
        if not fat and any(2 * stations[i]["r_in"] >= min_width for i in window):
            widest = max(across(i) for i in window)
            report["notes"].append(f"{label} was skipped: the body is only about {widest:.1f} mm wide there, "
                                   f"and a flexi joint needs {min_wide:g} mm.")
            continue
        if not fat:
            widest = max(2 * stations[i]["r_in"] for i in window)
            report["notes"].append(f"{label} was skipped: the body is only {widest:.1f} mm thick there, "
                                   f"and a {'flexi' if kind == 'flexi' else 'ball'} joint needs {min_width:g} mm.")
            continue
        def is_clean(i):
            return all(plain[k] for k in range(len(stations)) if abs(s[k] - s[i]) <= MARGIN_MM)

        clean = [i for i in fat if is_clean(i)]
        if not clean:                                           # look a little further for a spot clear of legs
            clean = [i for i in range(len(stations)) if abs(s[i] - target) <= WIDER * spacing and free(i)
                     and 2 * stations[i]["r_in"] >= min_width and across(i) >= min_wide and is_clean(i)]
        # the thickest spot in reach, with a slight pull back towards the even spacing...
        def score(i):
            return stations[i]["r_in"] - PULL * thickest * abs(s[i] - target) / (WINDOW * spacing)

        # ...that a test cut splits into exactly two pieces
        # (only spots clear of legs are worth testing: a cut along a leg also gives two pieces, but ruins the leg)
        best, tidy, tried = None, False, []
        for i in sorted(clean, key=score, reverse=True):
            if any(abs(s[i] - s[k]) < 2.0 for k in tried):      # too close to a spot already tried to be any different
                continue
            tried.append(i)
            if test_cut(solid, body, np.array(stations[i]["centre"]), tangents[i]) == 2:
                best, tidy = i, True
                break
            if len(tried) >= TRIES:
                break
        if not tidy:
            report["notes"].append(f"{label} was skipped: every spot near there would also cut through a leg or another part. "
                                   "If you want a joint there, add it yourself with 'Add a joint'.")
            continue
        at, axis = np.array(stations[best]["centre"]), tangents[best]

        # exact measurement, the same way a hand-placed joint is measured
        dist, _ = J.slice_radii(body, at, axis)
        if not np.isfinite(dist).all():
            report["notes"].append(f"{label} was skipped: I couldn't measure the body there.")
            continue
        if 2 * float(dist.min()) < min_width:
            report["notes"].append(f"{label} was skipped: the body is only {2 * float(dist.min()):.1f} mm thick there, "
                                   f"and a {'flexi' if kind == 'flexi' else 'ball'} joint needs {min_width:g} mm.")
            continue
        taken.append(float(s[best]))
        out.append({"id": f"auto{k}", "number": k, "type": "ball", "at": [float(x) for x in at],
                    "axis": [float(x) for x in axis], "auto": True})
    report["placed"] = len(out)
    return out, report
