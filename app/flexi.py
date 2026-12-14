"""Articulator - the flexi joint for flat critters (the "pin in a hood" of the flexi dragons and fish).

Seen from above, the two segments are split by a curve round an upright pin, so the front one can swing
left and right without rubbing. The back segment keeps the pin and a low hollow over it (its hood); the
front segment gets a flat tongue lying on the bed inside the hood, with an eye round the pin.

With a closed belly (the "lifted eye" from the owner's training videos): the hood keeps a floor, so the belly is closed
underneath except a small slot where the tongue's neck swings; the pin stands on that floor and reaches up into the roof,
held at both ends; the tongue's round end is lifted off the floor on an underside that rises at 45 degrees away from the
pin (a funnel), so nothing hangs flat over the floor and fuses to it. It needs a thicker body (about 7 mm).

Everything prints flat, already moving, with no supports:
  * the tongue sits on the bed, so nothing under it hangs in the air;
  * the pin flares out at the bottom like a cone (45 degrees) and the eye is the same cone shape with air
    round it, so the tongue can't slide down off the pin - and the hood's roof stops it lifting off;
  * the hood's roof is a short flat bridge over the tongue, held up in the middle by the pin.
The walls of the hood stop the tongue, which sets how far the joint bends.
"""
from __future__ import annotations

import math

import numpy as np
import manifold3d

M, CS = manifold3d.Manifold, manifold3d.CrossSection
UP = np.array([0.0, 0.0, 1.0])
ROOF_MM = 1.2            # the thinnest roof over the hood that still holds the pin
EYE_WALL_MM = 1.2        # the ring of tongue round the pin
MIN_THICK_MM = 3.4       # the thinnest body a flexi joint fits in: tongue 1.6, air, roof 1.2
MIN_WIDE_MM = 9.9        # and the narrowest: a 3 mm pin, the eye round it, air and the hood's two walls
FLAT_MM = 1.0            # how far above the bed the belly may be at a flexi joint (it has to lie on the bed)
FLOOR_MM = 1.0           # a closed belly: the hood's floor under the tongue's lifted eye
DEFAULT_SWING = 25.0     # flexi critters bend about this far each way
MIN_SWING = 12.0         # if the walls only leave less than this, let the hood open at the sides instead
SEG = 48


def _local(origin, a):
    """The 3x4 matrix taking the joint's own directions (x forward, y to the side, z up, origin on the bed under
    the pin) to the model's."""
    s = np.cross(UP, a)
    return np.column_stack([a, s, UP, origin])


def _place(solid, mat):
    return solid.transform(mat)


def _neck(w, length):
    """The tongue's neck seen from above: a strip `w` either side of the middle, running forward `length` from the pin."""
    return CS.square((length, 2 * w)).translate((0.0, -w))


def _cone(r0, r1, z0, z1):
    return M.cylinder(z1 - z0, r0, r1, SEG).translate((0.0, 0.0, z0))


def sizes(width, height, clearance, gap=0.8, swing=DEFAULT_SWING, pin_d=None, narrow=None, floor=0.0):
    """Every size of a flexi joint, from how wide and tall the body is where it goes (mm).
    width: the widest the body gets over the joint (the split curve must clear it); narrow: the narrowest (the hood's
    walls must fit there), if different."""
    split_width, width = float(width), float(narrow if narrow is not None else width)
    g = max(0.3, float(clearance))
    g2 = g * math.sqrt(2.0)                                 # air measured square to a 45-degree cone is g
    roof_gap = g + 0.2                                      # a flat bridge sags a little: give it more air
    tongue = float(np.clip(0.3 * height, 1.6, 4.0))
    tongue = max(1.2, min(tongue, height - roof_gap - ROOF_MM))
    pin_r = float(pin_d) / 2 if pin_d else float(np.clip(0.09 * width, 1.5, 3.0))
    flare = 0.6 * tongue                                    # the cone at the pin's foot, 45 degrees
    wall = EYE_WALL_MM
    eye = pin_r + flare + g2 + wall                         # the tongue's round end
    fit = width / 2 - g - ROOF_MM                           # the biggest eye that leaves the hood its side walls
    if eye > fit:                                           # a slim body: a thinner ring and a smaller flare (never under 1 and 0.5 mm)
        over = eye - fit
        less = min(over, wall - 1.0)
        wall, over = wall - less, over - less
        flare -= min(over, flare - 0.5)
        eye = pin_r + flare + g2 + wall
    hood_r = max(split_width / 2 + 1.0, eye + g + 1.6)      # the curve the two segments are split along
    neck = max(1.5, 0.6 * eye)                              # half the width of the tongue between the eye and the front segment
    # the hood's side walls stop the tongue; where the body is narrow, bend less so the walls stay whole
    room = width / 2 - ROOF_MM
    def wall_at(t):
        t = math.radians(t)
        return room - (hood_r * math.sin(t) + (neck + g) * math.cos(t))
    most = float(swing)
    if wall_at(most) < 0:
        lo, hi = 0.0, most
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if wall_at(mid) >= 0 else (lo, mid)
        most = lo
    floor = max(0.0, float(floor))
    top = tongue
    if floor:                                               # the lifted eye: its underside rises 45 degrees from the pin
        top = floor + g + max(tongue, eye - (pin_r + g) + 1.0)
    return {"floor": floor, "tongue_top": top, "neck": neck, "asked_swing": float(swing), "open_sides": most < MIN_SWING, "clearance": g, "eye_gap": g2, "roof_gap": roof_gap, "tongue": tongue, "pin_r": pin_r, "flare": flare,
            "eye_r": eye, "hood_r": hood_r, "gap": float(gap), "swing": max(most, MIN_SWING) if most < MIN_SWING else most, "width": width, "split_width": split_width,
            "height": float(height), "reach_in": 2.0 + float(gap)}


def cutters(d):
    """The joint's solids in its own frame (origin on the bed under the pin, x forward, z up):
    split - the curved slice of air between the segments
    hood  - the hollow cut into the back segment: room for the tongue at every angle it can swing to
    tongue - added to the front segment: the flat tongue with its eye
    pin   - added to the back segment: the upright pin, flared at the foot, joined to the hood's roof"""
    big = d["height"] + 4.0
    r, gap = d["hood_r"], d["gap"]
    ring = (CS.circle(r + gap, 4 * SEG) - CS.circle(r, 4 * SEG)) ^ CS.square((r + gap + 1, 2 * (r + gap + 1))).translate((0.0, -(r + gap + 1)))
    split = ring.extrude(big + 2).translate((0.0, 0.0, -2.0))
    out = r + gap + d["reach_in"] + 1.0
    g = d["clearance"]
    neck = _neck(d["neck"] + g, out)
    turns = np.linspace(-d["swing"], d["swing"], max(3, int(math.ceil(d["swing"] / 2.5)) * 2 + 1))
    room = CS.circle(d["eye_r"] + g, SEG)
    for t0, t1 in zip(turns[:-1], turns[1:]):               # the neck swept from one side to the other
        room = room + CS.batch_hull([neck.rotate(float(t0)), neck.rotate(float(t1))])
    if d.get("floor"):
        out_d = _floored(d, r, gap, g, out, turns)
        out_d["split"] = split
        return out_d
    hood = room.extrude(d["tongue"] + d["roof_gap"] + 1.0).translate((0.0, 0.0, -1.0))
    t, pr, fl, g2 = d["tongue"], d["pin_r"], d["flare"], d["eye_gap"]
    tongue = (CS.circle(d["eye_r"], SEG) + _neck(d["neck"], r + gap + d["reach_in"])).extrude(t)
    eye = _cone(pr + fl + 1.0 + g2, pr + g2, -1.0, fl) + M.cylinder(t + 1.0 - fl + 0.01, pr + g2, pr + g2, SEG).translate((0.0, 0.0, fl - 0.01))
    tongue = tongue - eye
    top = t + d["roof_gap"] + 0.8
    pin = _cone(pr + fl, pr, 0.0, fl) + M.cylinder(top - fl + 0.01, pr, pr, SEG).translate((0.0, 0.0, fl - 0.01))
    return {"split": split, "hood": hood, "tongue": tongue, "pin": pin}


def _floored(d, r, gap, g, out, turns):
    """The closed-belly version of cutters(): the hood keeps a floor under the eye; the neck stays on the bed."""
    F, top, pr = d["floor"], d["tongue_top"], d["pin_r"]
    rh = pr + g                                              # the eye's hole round the pin
    x0 = rh + 1.2                                            # the neck sits on the bed from here on (the pin's floor stays whole inside)
    neck_room = None
    grown = CS.square((out - x0 + g, 2 * (d["neck"] + g))).translate((x0 - g, -(d["neck"] + g)))
    for t0, t1 in zip(turns[:-1], turns[1:]):
        part = CS.batch_hull([grown.rotate(float(t0)), grown.rotate(float(t1))])
        neck_room = part if neck_room is None else neck_room + part
    roof_z = top + d["roof_gap"]
    hood = neck_room.extrude(roof_z + 1.0).translate((0.0, 0.0, -1.0)) + \
        CS.circle(d["eye_r"] + g, SEG).extrude(roof_z - F).translate((0.0, 0.0, F))
    z0 = F + g                                               # the eye's underside at the hole
    funnel = M.cylinder(top - z0 + 0.01, rh, rh + (top - z0 + 0.01), SEG).translate((0.0, 0.0, z0))
    eye = M.cylinder(top - z0, d["eye_r"], d["eye_r"], SEG).translate((0.0, 0.0, z0)) ^ funnel
    neck = CS.square((r + gap + d["reach_in"] - x0, 2 * d["neck"])).translate((x0, -d["neck"])).extrude(top)
    tongue = (eye + neck) - M.cylinder(top + 2.0, rh, rh, SEG).translate((0.0, 0.0, -1.0))
    pin = M.cylinder(roof_z + 0.8 - F + 0.01, pr, pr, SEG).translate((0.0, 0.0, F - 0.01))
    return {"hood": hood, "tongue": tongue, "pin": pin}


def _holds(piece, point):
    probe = M.sphere(0.12, 12).translate(tuple(float(x) for x in point))
    return (piece ^ probe).volume() > 1e-7


def build(piece, body, at, axis, clearance, gap=0.8, swing=DEFAULT_SWING, pin_d=None, bed=None, flip=False, floor=0.0):
    """Cut `piece` (a manifold) with a flexi joint whose split curve crosses the body at `at`.
    body: joints.Body of the whole model (for measuring). axis: roughly along the body (it is laid flat).
    Returns (back segment, front segment, facts, notes) or raises ValueError with a plain-English reason."""
    from .joints import Body  # noqa: F401  (for the type)
    at = np.asarray(at, dtype=float)
    a = np.asarray(axis, dtype=float).copy()
    a[2] = 0.0
    if np.linalg.norm(a) < 0.5 * np.linalg.norm(axis):
        raise ValueError("A flexi joint bends side to side on the printer bed, so it only works where the body lies flat "
                         "(this cut stands too upright). Use a ball joint here.")
    a /= np.linalg.norm(a)
    s = np.cross(UP, a)
    box = piece.bounding_box()
    floor_z = float(box[2]) if bed is None else float(bed)
    # how wide and how tall the body is here: feel out sideways and up from just behind the cut
    def width_at(p):
        o = np.repeat(p[None], 2, axis=0)
        d = body.reach(o, np.array([s, -s]))
        return float(d.sum()) if np.isfinite(d).all() else np.nan
    # the hood goes towards the wider end of the body (a tail's tongues reach up into the body), the same way at every
    # joint along it, unless the recipe says flip. Only the body that is there counts, so a nearby end doesn't sway it.
    def side(sign):
        ws = [width_at(at + sign * a * k) for k in np.arange(4.0, 44.0, 4.0)]
        ws = [w for w in ws if np.isfinite(w) and w > 0.5]
        return float(np.mean(ws)) if ws else 0.0
    ahead, behind = side(1.0), side(-1.0)
    if (ahead > behind * 1.05 + 0.2) != bool(flip):
        a, s = -a, -s
    up = float(body.reach(at[None], UP[None])[0])
    down = float(body.reach(at[None], -UP[None])[0])
    if not (np.isfinite(up) and np.isfinite(down)):
        raise ValueError("I couldn't measure the body here, so I skipped this joint.")
    belly = at[2] - down
    if belly - floor_z > FLAT_MM:
        if belly - floor_z <= 3.0:
            raise ValueError(f"A flexi joint lies on the printer bed, but the body is {belly - floor_z:.1f} mm above the bed here. "
                             "Set 'Flatten bottom' in Repair to auto (Make every foot touch) so the belly comes down to the bed.")
        raise ValueError(f"A flexi joint lies on the printer bed, but the body is {belly - floor_z:.1f} mm above the bed here. "
                         "Flexi joints are for flat critters lying on their belly - use a ball joint here.")
    height = at[2] + up - floor_z
    width = width_at(at)
    if not np.isfinite(width):
        raise ValueError("I couldn't measure the body here, so I skipped this joint.")
    d = sizes(width, height, clearance, gap, swing, pin_d, floor=floor)
    if height < d["tongue_top"] + d["roof_gap"] + ROOF_MM - 1e-6:
        need = d["tongue_top"] + d["roof_gap"] + ROOF_MM
        if floor:
            raise ValueError(f"The body is only {height:.1f} mm thick here. A flexi joint with a closed belly needs about {need:.1f} mm "
                             "(a floor, the lifted tongue, air over it and a roof). Pick a thicker spot, or turn off 'Closed belly'.")
        raise ValueError(f"The body is only {height:.1f} mm thick here. A flexi joint needs about {need:.1f} mm "
                         "(a tongue, air over it and a roof). Pick a thicker spot.")
    # the widest the body gets between the cut and the pin decides the split curve's size; the narrowest, the hood's walls
    ws = [w for w in (width_at(at - a * k) for k in np.linspace(0.0, d["hood_r"] + d["eye_r"], 7)) if np.isfinite(w)] + [width]
    narrow = min(ws)
    d = sizes(max(ws), height, clearance, gap, swing, pin_d, narrow, floor=floor)
    if max(ws) / 2 + 1.0 > d["hood_r"] + 1e-9:
        d = sizes(max(ws), height, clearance, gap, swing, pin_d, narrow, floor=floor)
    # the tongue lies on the bed: the body has to be flat underneath, about as wide as the tongue's round end
    pin_spot = np.array([at[0], at[1], floor_z + 0.3]) - a * d["hood_r"]
    bottom = min(width_at(np.array([at[0], at[1], floor_z + 0.3])), width_at(pin_spot))
    need = 2 * (d["eye_r"] + d["clearance"] + ROOF_MM)
    if narrow < need - 0.05:
        raise ValueError(f"The body is only {narrow:.1f} mm wide here, and a flexi joint needs about {need:.0f} mm "
                         "(a pin, the tongue's eye round it, and the hood's walls). Pick a wider spot.")
    if not (np.isfinite(bottom) and bottom >= 2 * d["eye_r"] - 0.05):
        touch = f"only {bottom:.0f} mm of it touches" if np.isfinite(bottom) and bottom > 0.5 else "hardly any of it touches"
        raise ValueError(f"A flexi joint's tongue lies flat on the printer bed, but the body is round underneath here ({touch} the bed; "
                         f"the tongue needs {2 * d['eye_r']:.0f} mm). Flexi joints are for flat critters: set 'Flatten bottom' in Repair "
                         "to auto (Make every foot touch), or use a ball joint here.")
    notes = []
    for _ in range(4):
        origin = np.array([at[0], at[1], floor_z]) - a * d["hood_r"]
        mat = _local(origin, a)
        cut = cutters(d)
        parts = (piece - _place(cut["split"], mat)).decompose()
        back = next((p for p in parts if _holds(p, at - a * 0.5)), None)
        front = next((p for p in parts if _holds(p, at + a * (d["gap"] + 0.5))), None)
        if back is not None and front is not None and back is not front:
            break
        d = sizes(d["split_width"] * 1.3 + 2.0, height, clearance, gap, swing, pin_d, narrow, floor=floor)
    else:
        raise ValueError("A cut here doesn't split the model into two separate pieces. Pick a narrower spot along the body.")
    extra = [p for p in parts if p is not back and p is not front]
    if any(p.volume() >= 2.0 for p in extra):
        # the split curve also slices off an arm, leg or tail beside the body: keep it within the body's own width
        reach = d["split_width"] / 2 + 0.6
        clipped = cut["split"] ^ M.cube((2 * (d["hood_r"] + d["gap"] + 2.0), 2 * reach, d["height"] + 8.0)).translate(
            (-(d["hood_r"] + d["gap"] + 2.0), -reach, -3.0))
        more = (piece - _place(clipped, mat)).decompose()
        b2 = next((p for p in more if _holds(p, at - a * 0.5)), None)
        f2 = next((p for p in more if _holds(p, at + a * (d["gap"] + 0.5))), None)
        left = [p for p in more if p is not b2 and p is not f2]
        if b2 is not None and f2 is not None and b2 is not f2 and \
                sum(p.volume() >= 2.0 for p in left) < sum(p.volume() >= 2.0 for p in extra):
            back, front, extra = b2, f2, left
            notes.append("The cut was kept within the body's width here, so it doesn't slice off a leg, arm or tail beside it.")

    # the front segment swings round the pin: wherever it can reach, the back segment has to make way
    near = front ^ _place(M.cylinder(height + 4.0, d["hood_r"] + d["gap"] + d["width"], d["hood_r"] + d["gap"] + d["width"], SEG)
                          .translate((0.0, 0.0, -2.0)), mat)
    most = d["swing"] + math.degrees(d["gap"] / d["hood_r"]) + 1.0
    sweep = None
    pivot = np.array([origin[0], origin[1], 0.0])
    for t in np.linspace(-most, most, max(3, int(math.ceil(2 * most / 3.0)) + 1)):
        turned = near.translate(tuple(-pivot)).rotate((0.0, 0.0, float(t))).translate(tuple(pivot))
        sweep = turned if sweep is None else sweep + turned
    if sweep is not None and (back ^ sweep).volume() > 0.01:
        back = back - sweep
        notes.append("The back segment's sides were trimmed where the front one swings into them.")

    shadow = piece.project().extrude(d["tongue_top"] + 2.0).translate((0.0, 0.0, floor_z - 1.0))     # the body seen from above
    back = back - _place(cut["hood"], mat)
    back = back + _place(cut["pin"], mat)
    tongue = _place(cut["tongue"], mat) ^ shadow
    front = front + tongue
    bits = sorted(back.decompose(), key=lambda b: -b.volume())
    back, loose = bits[0], [b for b in bits[1:] if b.volume() >= 2.0]
    if loose:
        notes.append("Warning: the hood cut a piece of the body loose here. Try a fatter spot.")
    if not _holds(back, _place_point((0.0, 0.0, d["tongue_top"] + d["roof_gap"] / 2), mat)):
        raise ValueError("The pin came loose from the hood's roof here. Pick a thicker spot.")
    turn = math.radians(d["swing"])
    reach = d["hood_r"] * math.sin(turn) + (d["neck"] + d["clearance"]) * math.cos(turn)
    side_wall = min(d["width"] / 2 - reach, d["width"] / 2 - d["eye_r"] - d["clearance"])
    facts = dict(d, origin=origin, axis=a, mat=mat, roof=height - d["tongue_top"] - d["roof_gap"],
                 side_wall=side_wall, extra=extra + loose,
                 roof_span=2 * max(reach, d["eye_r"] + d["clearance"]),
                 tongue_point=_place_point((d["eye_r"] + 0.4, 0.0, d["tongue_top"] - 0.5), mat),
                 pin_point=_place_point((0.0, 0.0, d["tongue_top"] + d["roof_gap"] / 2), mat),
                 centre=_place_point((0.0, 0.0, d["tongue_top"] / 2), mat))
    return back, front, facts, notes


def _place_point(p, mat):
    return mat[:, :3] @ np.asarray(p, dtype=float) + mat[:, 3]


def sample(clearance, width=14.0, height=7.0, gap=0.8, swing=DEFAULT_SWING, pin_d=None, floor=0.0):
    """A small test print: two short flat bars joined by one flexi joint, to try the fit before the whole toy."""
    from . import repair
    from .joints import Body
    length = 2 * (width / 2 + 1.0) + 2 * width
    bar = M.cube((length, width, height)).translate((-length / 2, -width / 2, 0.0))
    v, f = repair.from_manifold(bar)
    at = np.array([width * 0.6, 0.0, height / 2])
    back, front, facts, _ = build(bar, Body(v, f), at, np.array([1.0, 0.0, 0.0]), clearance, gap, swing, pin_d, bed=0.0, floor=floor)
    return back, front, facts
