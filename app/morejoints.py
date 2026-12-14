"""Articulator - more joints from the owner's training videos (November 2026).

spring  A springy middle: slots cut across the body from alternate sides leave a zig-zag strip that bends side to side
        and springs back (the "spring minis" idea). The slots stand upright, so it prints with no supports wherever the
        body lies along the bed. It stays one piece.
bobble  A wobbly head: the neck is cut through on a 45-degree cone (so the head's underside never overhangs more than 45
        degrees) and the head stands on one thin post rising from a well in the body. Flick it and it wobbles.
belt    The "floating belt" waist (Azrach's ninja figure): the belt or sash becomes its own short piece, with a ball joint
        at its top edge into the chest and one at its bottom edge into the hips, so the two bends add up and the belt's
        edges hide the cuts. Here we only find the band; joints.apply builds the two ball joints.
dome    (in joints.apply) the "dome flexi" from video 1: a printed-in-place ball joint whose ball is as big as the body
        allows, with just the minimum wall round its socket. See dome_ball().

Every gap is the printer's calibrated number in mm: it never grows or shrinks with the model.
"""
import math

import manifold3d
import numpy as np

M = manifold3d.Manifold
SEG = 64

SPRING_BEAM_MM = 1.4         # the strip left between two slots: springy in PLA, 3-4 nozzle lines
SPRING_MIN_BEAM_MM = 1.0
SPRING_SLOT_MM = 0.6         # the slot must print open: about 1.5 nozzle widths
SPRING_BRIDGE = 0.22         # the body left joined at the end of each slot, as a share of the body's width...
SPRING_MIN_BRIDGE_MM = 1.6   # ...but never under this
SPRING_TEST_BEAMS = (1.0, 1.4, 1.8)

BOBBLE_GAP_MM = 1.0          # the gap round the head (measured square to the cone): room to wobble
BOBBLE_MIN_POST_MM = 1.6     # the post the head stands on
BOBBLE_MAX_POST_MM = 3.0
BOBBLE_WALL_MM = 1.6         # the body's wall round the post's well
BOBBLE_SLOPES = (45.0, 35.0, 25.0, 15.0)   # the cone under the head: as steep as the neck allows

BELT_RIDGE_MM = 0.4          # a belt sticks out at least this much from the body just above and below it
BELT_MIN_MM, BELT_MAX_MM = 6.0, 16.0


def _mat(at, axis, side=None):
    """A 3x4 placement matrix: local z along `axis`, local y along `side` (or any direction square to it)."""
    from .joints import frame
    f = frame(axis)
    if side is not None:
        z = f[:, 2]
        y = np.asarray(side, dtype=float) - (np.asarray(side, dtype=float) @ z) * z
        if np.linalg.norm(y) > 1e-6:
            y /= np.linalg.norm(y)
            f = np.column_stack([np.cross(y, z), y, z])
    return np.column_stack([f, np.asarray(at, dtype=float)])


def _place(solid, mat):
    return solid.transform(mat.tolist() if hasattr(mat, "tolist") else mat)


def _width(body, at, side):
    o = np.repeat(np.asarray(at, dtype=float)[None], 2, axis=0)
    d = body.reach(o, np.array([side, -side]))
    return float(d.sum()) if np.isfinite(d).all() else float("nan")


# ---------------------------------------------------------------------------------------------------------------- spring
def spring_sizes(width, clearance, beam=None, slots=None):
    """How the springy middle is laid out for a body `width` mm across."""
    slot = max(SPRING_SLOT_MM, round(2 * float(clearance) + 0.1, 2))
    beam = SPRING_BEAM_MM if beam is None else max(SPRING_MIN_BEAM_MM, float(beam))
    if slots is None:
        slots = int(round(0.55 * width / (slot + beam)))
        slots = max(3, min(9, slots | 1))                   # an odd number: the strip starts and ends on the same side
    bridge = max(SPRING_MIN_BRIDGE_MM, SPRING_BRIDGE * width)
    span = slots * slot + (slots - 1) * beam
    # how far it bends: each slot closes up at its open end when bent fully
    bend = math.degrees(slots * slot / max(width - bridge, 1.0)) * 0.8
    return {"slot": slot, "beam": beam, "slots": int(slots), "bridge": bridge, "span": span, "width": width, "bend": bend}


def spring_cutter(d, height, reach):
    """The slots in the joint's own frame: x along the body, y across, z up. `reach` = how far out the slots run."""
    cut = None
    x = -d["span"] / 2
    for k in range(d["slots"]):
        sign = 1.0 if k % 2 == 0 else -1.0
        inner = d["width"] / 2 - d["bridge"]                # each slot stops this far past the middle, leaving the bridge
        y0, y1 = (-inner, reach) if sign > 0 else (-reach, inner)
        box = M.cube((d["slot"], y1 - y0, height + 4.0)).translate((x, y0, -2.0))
        cut = box if cut is None else cut + box
        x += d["slot"] + d["beam"]
    return cut


def spring(piece, body, at, axis, clearance, beam=None, bed=0.0):
    """Cut the springy middle into `piece` at `at`. Returns (piece, facts, notes) or raises ValueError in plain words."""
    a = np.asarray(axis, dtype=float).copy()
    a[2] = 0.0
    if np.linalg.norm(a) < 0.7 * np.linalg.norm(axis):
        raise ValueError("A spring joint's slots stand upright, so it goes where the body lies along the bed "
                         "(this spot runs up and down). Use a ball joint here.")
    a /= np.linalg.norm(a)
    side = np.cross([0.0, 0.0, 1.0], a)
    width = _width(body, at, side)
    if not np.isfinite(width):
        raise ValueError("I couldn't measure the body here, so I skipped this joint.")
    d = spring_sizes(width, clearance, beam)
    if width < 2 * d["bridge"] + 2.0:
        raise ValueError(f"The body is only {width:.1f} mm wide here; a spring joint needs about {2 * d['bridge'] + 2:.0f} mm. Pick a wider spot.")
    box = piece.bounding_box()
    lo, hi = float(box[2]), float(box[5])
    widths = [_width(body, at + a * t, side) for t in np.linspace(-d["span"] / 2, d["span"] / 2, 5)]
    if not all(np.isfinite(w) for w in widths) or min(widths) < 2 * d["bridge"] + 1.0:
        raise ValueError("The body changes width too much here for a spring joint. Pick a plainer spot along the body.")
    mat = np.column_stack([a, side, [0.0, 0.0, 1.0], [at[0], at[1], lo]])
    cut = _place(spring_cutter(d, hi - lo, width / 2 + 3.0), mat)
    out = piece - cut
    bits = sorted(out.decompose(), key=lambda b: -b.volume())
    if len(bits) > 1 and bits[1].volume() >= 2.0:
        raise ValueError("The spring's slots would cut part of the model off here (a leg or fin beside the body). "
                         "Move it to plain body.")
    out = bits[0]
    notes = [f"A spring of {d['slots']} slots, {d['beam']:g} mm strips: it bends side to side and springs back. "
             "PLA springs a little; PETG or TPU bend further."]
    facts = dict(d, axis=a, side=side, height=hi - lo, centre=np.array([at[0], at[1], (lo + hi) / 2]))
    return out, facts, notes


def spring_sample(clearance, width=14.0, height=7.0):
    """A test strip: one bar with three springs (1.0, 1.4 and 1.8 mm strips), marked with 1, 2 and 3 dimples,
    to see which bends best on your printer and plastic before printing the toy."""
    ds = [spring_sizes(width, clearance, b) for b in SPRING_TEST_BEAMS]
    room = [d["span"] + 8.0 for d in ds]
    length = sum(room) + 8.0
    bar = M.cube((length, width, height)).translate((0.0, -width / 2, 0.0))
    x = 4.0
    for n, (d, r) in enumerate(zip(ds, room), 1):
        mid = x + r / 2
        mat = np.column_stack([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [mid, 0.0, 0.0]])
        bar = bar - _place(spring_cutter(d, height, width / 2 + 3.0), mat)
        for k in range(n):                                  # 1, 2 or 3 little dimples in the top: which strip is which
            bar = bar - M.sphere(0.9, 16).translate((mid - d["span"] / 2 - 2.0, (k - (n - 1) / 2) * 2.4, height))
        x += r
    return bar, ds


# ---------------------------------------------------------------------------------------------------------------- bobble
def bobble(piece, body, at, axis, clearance, gap=None, post_d=None, flip=False):
    """Make the head wobble on a thin post. `axis` is along the neck. Returns (piece, facts, notes) or raises ValueError."""
    from .joints import slice_radii
    at = np.asarray(at, dtype=float)
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    # the head is the smaller side of the neck
    up_vol = piece.trim_by_plane(tuple(float(v) for v in a), float(a @ at)).volume()
    down_vol = piece.volume() - up_vol
    if (up_vol > down_vol) != bool(flip):
        a = -a
    if a[2] < 0.7:
        raise ValueError("A bobble head needs the head on top of the neck, standing up (this neck points "
                         f"{'sideways' if abs(a[2]) < 0.7 else 'down'}). Stand the model up, or use a ball joint here.")
    dist, _ = slice_radii(body, at, a)
    if not np.isfinite(dist).all():
        raise ValueError("I couldn't measure the neck here, so I skipped this joint.")
    r_min, r_max = float(dist.min()), float(dist.max())
    g = BOBBLE_GAP_MM if gap is None else max(0.6, float(gap))
    g = max(g, 2 * float(clearance))
    pd = float(post_d) if post_d else min(BOBBLE_MAX_POST_MM, max(BOBBLE_MIN_POST_MM, round(0.22 * 2 * r_min, 1)))
    pr = pd / 2
    rw = pr + max(1.2, g)                                   # the well round the post: room for it to bend
    if rw + BOBBLE_WALL_MM > r_min:
        raise ValueError(f"The neck is only {2 * r_min:.1f} mm across here; a bobble neck needs about "
                         f"{2 * (rw + BOBBLE_WALL_MM):.0f} mm (a post, room round it and a wall). Pick a thicker spot.")
    below = float(body.reach(at[None], -a[None])[0])
    free = min(max(4.0, 1.4 * r_min), 12.0)                 # how far down the post goes before it's rooted
    if not np.isfinite(below) or below < free * 0.6 + 2.0:
        raise ValueError("There isn't enough body below the neck for the bobble's post. Pick a spot higher up.")
    free = min(free, below - 2.0)
    R = r_max * 1.1 + 1.0
    well = M.cylinder(free + 0.01, rw, rw, SEG).translate((0.0, 0.0, -free))
    mat = _mat(at, a)
    # the gap is a cone, so the head's underside slopes up and out: 45 degrees prints with nothing under it. A short neck
    # whose chin hangs low would meet a steep cone, so it gets a flatter one (the head's underside then bridges a little).
    for slope in BOBBLE_SLOPES:
        k = math.tan(math.radians(slope))
        s = g / math.cos(math.radians(slope))               # the gap measured upright
        H = R * k + 2 * s + 2.0
        cyl = M.cylinder(H + 2.0, R, R, SEG).translate((0.0, 0.0, -1.0))
        cone_a = M.cylinder(H, 0.0, H / k, SEG)
        shell = (cone_a - cone_a.translate((0.0, 0.0, s))) ^ cyl
        cut = piece - _place(shell, mat) - _place(well, mat)
        parts = cut.decompose()
        head = next((p for p in parts if _inside(p, at + a * (s + 1.0))), None)
        rest = next((p for p in parts if _inside(p, at - a * (free + 1.0))), None)
        if head is not None and rest is not None and head is not rest:
            break
    else:
        raise ValueError("The cut here doesn't separate the head. Pick the narrowest spot of the neck.")
    post = M.cylinder(free + s + 2.0, pr, pr, SEG).translate((0.0, 0.0, -free - 0.01))
    loose = [p for p in parts if p is not head and p is not rest and p.volume() >= 2.0]
    out = cut + _place(post, mat)
    bits = sorted(out.decompose(), key=lambda b: -b.volume())
    out = bits[0]
    notes = []
    if slope < 40:
        notes.append(f"The neck is short, so the gap under the head is a flatter cone ({slope:g} degrees): the middle of the head's "
                     "underside prints as a short bridge over the gap, held up by the post.")
    if loose or (len(bits) > 1 and bits[1].volume() >= 2.0):
        notes.append("Warning: the bobble's cut also sliced off a bit of the model nearby (a hand or hair?). Check the picture.")
    wobble = math.degrees(math.atan(g / max(R * 0.7, 1.0)))
    notes.append(f"The head stands on a {pd:g} mm post, {free + s:.0f} mm long, in a {g:g} mm gap: flick it and it wobbles "
                 f"about {wobble:.0f} degrees each way. PLA gives a short wobble; PETG wobbles longer.")
    facts = {"post_d": pd, "post_len": free + s, "gap": g, "wobble": wobble, "axis": a, "width": 2 * r_min,
             "centre": at - a * (free / 2), "cut_r": R, "slope": slope}
    return out, facts, notes


def _inside(piece, point):
    probe = M.sphere(0.12, 12).translate(tuple(float(x) for x in point))
    return (piece ^ probe).volume() > 1e-7


# ---------------------------------------------------------------------------------------------------------------- belt
def belt_band(body, at, axis, width):
    """Find the belt round the body near `at`: a band that sticks out from the body just above and below it.
    Returns (bottom, top, found) as distances along `axis` from `at`."""
    from .joints import slice_radii
    at, a = np.asarray(at, dtype=float), np.asarray(axis, dtype=float)
    reach = max(10.0, 0.6 * width)
    ts = np.arange(-reach, reach + 1e-9, 0.5)
    m = []
    for t in ts:
        dist, _ = slice_radii(body, at + a * t, a)
        m.append(float(np.median(dist)) if np.isfinite(dist).all() else np.nan)
    m = np.array(m)
    ridge = np.zeros(len(ts), dtype=bool)
    for i, t in enumerate(ts):
        if not np.isfinite(m[i]):
            continue
        lo = m[(ts > t - 7.0) & (ts < t - 2.5)]
        hi = m[(ts > t + 2.5) & (ts < t + 7.0)]
        if len(lo) and len(hi) and np.isfinite(lo).any() and np.isfinite(hi).any():
            ridge[i] = m[i] - max(np.nanmin(lo), np.nanmin(hi)) >= BELT_RIDGE_MM
    runs, start = [], None
    for i, r in enumerate(list(ridge) + [False]):
        if r and start is None:
            start = i
        elif not r and start is not None:
            runs.append((ts[start], ts[i - 1]))
            start = None
    runs = [(b, t) for b, t in runs if 1.5 <= t - b <= BELT_MAX_MM and min(abs(b), abs(t), abs((b + t) / 2)) <= reach / 2]
    if runs:
        b, t = min(runs, key=lambda r: abs((r[0] + r[1]) / 2))
        inside = (ts >= b) & (ts <= t)
        base = np.nanmin(m[(ts < b - 2.5) | (ts > t + 2.5)]) if np.isfinite(m[~inside]).any() else np.nanmin(m)
        edge = base + BELT_RIDGE_MM / 2                    # the band runs on while it still sticks out half as much
        while b - 0.5 >= ts[0] and m[int(round((b - 0.5 - ts[0]) / 0.5))] >= edge:
            b -= 0.5
        while t + 0.5 <= ts[-1] and m[int(round((t + 0.5 - ts[0]) / 0.5))] >= edge:
            t += 0.5
        if t - b < BELT_MIN_MM:
            mid = (b + t) / 2
            b, t = mid - BELT_MIN_MM / 2, mid + BELT_MIN_MM / 2
        return float(b), float(t), True
    h = min(max(0.22 * width, 8.0), 14.0)
    return -h / 2, h / 2, False


def dome_ball(narrowest, clearance, wall):
    """The dome flexi's ball: as big as the body allows with just `wall` round the socket (video 1's 'inner ring just
    peeks out at the top and bottom', worked out instead of eyeballed)."""
    return round(max(0.0, narrowest - 2 * wall - 2 * clearance - 0.2), 1)
