"""Ball-and-socket joint."""
from __future__ import annotations

import math
from dataclasses import dataclass

KEYWORD = "ball"          # the word used in a recipe:  type: ball

NOTE = """\
BALL-AND-SOCKET JOINT. A ball on a short neck sits inside a hollow that is slightly bigger
than the ball, with an opening (the mouth) slightly smaller than the ball, so the ball cannot
fall out. Printed in place it comes off the bed already captive and moving. Use it wherever a
toy should bend in any direction: necks, tails, the segments of a flexi animal, shoulders and
hips, and later the trailer hitch. A small gap (about 0.25 mm per side) makes it stiff enough
to hold a pose; a bigger gap (about 0.4 mm) makes it swing freely. The gap is always a fixed
number of millimetres - it never shrinks or grows when the toy is resized.
"""

# Every number the joint is built from. Nothing else is hidden in the code below.
DEFAULTS = {
    "ball_d": 8.0,          # ball diameter, mm
    "clearance": 0.25,      # air gap between ball and socket, mm per side
    "mouth_offset": 0.10,   # the socket mouth is this fraction of the ball diameter narrower than the ball
    "neck_ratio": 0.60,     # neck diameter as a fraction of the ball diameter
    "gap": 0.8,             # air gap between the two body segments at the centre, mm
    "swing": 20.0,          # how far the joint can bend each way, degrees (the cut faces are sloped to allow it)
    "cut_radius": 12.0,     # radius of the cut that separates the two segments, mm (set from the body's size)
    "anchor": 2.0,          # how far the neck is buried in the ball-side segment, mm
}
MIN_NECK_D = 1.6            # a neck thinner than this snaps
LEAN_EXTRA = 2.0            # degrees: each cut face leans back this much more than half the bend, to spare
LAND_MM = 0.3               # a flat ring this wide is kept round the mouth, so the lip that holds the ball is never thinned
MIN_MOUTH_SLACK = 0.3       # air between neck and mouth edge, mm per side


@dataclass
class BallJoint:
    """The three CAD solids that make one joint, all in the joint's own position:
    the centre of the cut is at the origin and +Z points from the socket side to the ball side."""
    stud: object             # ball + neck: added to the ball-side segment
    socket_cutter: object    # the hollow: removed from the socket-side segment
    gap_cutter: object       # the slice removed from the body to separate the two segments
    dims: dict               # every derived size, for reports and checks


def sizes(ball_d, clearance, mouth_offset, neck_ratio, gap, swing, cut_radius, anchor):
    """Work out every derived size and check the numbers make a joint that can exist.
    Raises ValueError with a plain-English reason if they don't."""
    if ball_d < 2:
        raise ValueError("The ball is too small to print (under 2 mm).")
    if clearance <= 0:
        raise ValueError("The clearance must be more than 0, or the ball fuses to the socket.")
    if not 0.02 <= mouth_offset <= 0.4:
        raise ValueError("The mouth offset should be between 2% and 40% of the ball diameter.")
    if gap < 0.3:
        raise ValueError("The gap between segments must be at least 0.3 mm, or they fuse together.")
    ball_r = ball_d / 2
    socket_r = ball_r + clearance                       # socket inner diameter = ball diameter + 2 x clearance
    mouth_r = ball_r * (1 - mouth_offset)               # narrower than the ball, so the ball is captive
    depth = math.sqrt(socket_r ** 2 - mouth_r ** 2)     # how far behind the socket face the ball centre sits
    centre_z = -gap / 2 - depth
    neck_r = min(ball_r * neck_ratio, mouth_r - max(clearance, MIN_MOUTH_SLACK))
    if neck_r * 2 < MIN_NECK_D:
        raise ValueError(f"A {ball_d:g} mm ball leaves a neck only {neck_r * 2:.1f} mm thick, which would snap. Use a bigger ball.")
    # the neck meets the mouth edge at this angle: the joint cannot bend further than that
    swing_limit = math.degrees(math.atan2(mouth_r, depth) - math.asin(min(1.0, neck_r / socket_r)))
    swing_used = max(0.0, min(swing, swing_limit))
    flat_r = socket_r
    cut_radius = max(cut_radius, flat_r + 0.5)
    # So the joint can really bend as far as it says, both cut faces lean back from the joint's middle. The ball side leans
    # from the neck outwards, like a shallow cone; the socket side stays flat over the mouth and leans beyond it. A face that
    # stayed flat further out would close the gap after only a few degrees of bend.
    lean = math.tan(math.radians(swing_used / 2 + LEAN_EXTRA)) if swing_used > 0 else 0.0
    lip_r = mouth_r + LAND_MM
    return {
        "ball_d": ball_d, "clearance": clearance, "socket_d": socket_r * 2, "mouth_d": mouth_r * 2,
        "neck_d": neck_r * 2, "captive_overlap": ball_r - mouth_r, "depth": depth, "centre_z": centre_z,
        "gap": gap, "swing": swing_used, "swing_limit": swing_limit, "flat_r": flat_r,
        "cut_radius": cut_radius, "rim_rise": cut_radius * lean, "anchor": anchor, "lean": lean, "lip_r": lip_r,
    }


def ball_joint(ball_d=DEFAULTS["ball_d"], clearance=DEFAULTS["clearance"], mouth_offset=DEFAULTS["mouth_offset"],
               neck_ratio=DEFAULTS["neck_ratio"], gap=DEFAULTS["gap"], swing=DEFAULTS["swing"],
               cut_radius=DEFAULTS["cut_radius"], anchor=DEFAULTS["anchor"]) -> BallJoint:
    """Build the joint as exact CAD solids."""
    from build123d import Axis, Cylinder, Plane, Polygon, Pos, Sphere, revolve
    d = sizes(ball_d, clearance, mouth_offset, neck_ratio, gap, swing, cut_radius, anchor)
    cz, half = d["centre_z"], gap / 2

    neck_top = half + anchor
    neck = Pos(0, 0, (cz + neck_top) / 2) * Cylinder(d["neck_d"] / 2, neck_top - cz)
    stud = Pos(0, 0, cz) * Sphere(ball_d / 2) + neck

    socket_cutter = Pos(0, 0, cz) * Sphere(d["socket_d"] / 2)

    rl, rc, k = d["lip_r"], d["cut_radius"], d["lean"]
    outline = [(0, -half), (rl, -half), (rc, -half - (rc - rl) * k), (rc, half + rc * k), (0, half)]
    gap_cutter = revolve(Plane.XZ * Polygon(*outline, align=None), Axis.Z, 360)
    return BallJoint(stud, socket_cutter, gap_cutter, d)


build = ball_joint


def sample(ball_d=DEFAULTS["ball_d"], clearance=DEFAULTS["clearance"], wall=2.0, **more):
    """A small stand-alone pair of blocks joined by this joint, lying flat ready to print.
    Returns (socket_block, ball_block, dims). Print it to feel a joint without printing a whole toy."""
    from build123d import Align, Box, Pos, Rot
    probe = sizes(**{**DEFAULTS, **more, "ball_d": ball_d, "clearance": clearance})
    side = probe["socket_d"] + 2 * wall
    j = ball_joint(**{**DEFAULTS, **more, "ball_d": ball_d, "clearance": clearance, "cut_radius": side})
    d = j.dims
    back = -d["centre_z"] + d["socket_d"] / 2 + wall            # socket block: room for the hollow plus a wall
    front = d["gap"] / 2 + d["anchor"] + max(6.0, ball_d * 0.75)
    bar = Pos(0, 0, -back) * Box(side, side, back + front, align=(Align.CENTER, Align.CENTER, Align.MIN))
    halves = (bar - j.gap_cutter).solids()
    if len(halves) != 2:
        raise ValueError("The sample did not separate into two blocks.")
    halves = sorted(halves, key=lambda s: s.center().Z)
    socket_block = halves[0] - j.socket_cutter
    ball_block = halves[1] + j.stud
    lay = Pos(0, 0, side / 2) * Rot(0, 90, 0)                   # lie it down: joint axis along X, underside on the bed
    return lay * socket_block, lay * ball_block, d


def self_test():
    """Build the joint once and check it is a real, working joint."""
    j = ball_joint()
    for name in ("stud", "socket_cutter", "gap_cutter"):
        shape = getattr(j, name)
        assert shape.is_valid and shape.volume > 0, f"{name} is not a valid solid"
    d = j.dims
    assert abs(d["socket_d"] - (d["ball_d"] + 2 * d["clearance"])) < 1e-9
    assert d["mouth_d"] < d["ball_d"], "the mouth must be narrower than the ball or it falls out"
    assert d["neck_d"] + 2 * MIN_MOUTH_SLACK <= d["mouth_d"] + 1e-9, "the neck must pass through the mouth with room to spare"
    socket_block, ball_block, _ = sample()
    assert socket_block.is_valid and ball_block.is_valid
    assert len(socket_block.solids()) == 1 and len(ball_block.solids()) == 1
    shared = socket_block & ball_block                     # None or empty when they don't touch
    assert shared is None or shared.volume < 1e-6, "the two halves must not overlap"
    air = socket_block.distance_to(ball_block)
    assert abs(air - d["clearance"]) < 0.02, f"air gap is {air:.3f} mm, expected {d['clearance']}"
    try:
        ball_joint(ball_d=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("an impossible joint should be refused")
    return f"ball {d['ball_d']:g} mm, socket {d['socket_d']:g} mm, mouth {d['mouth_d']:g} mm, air gap {air:.2f} mm, bends {d['swing']:g} degrees"
