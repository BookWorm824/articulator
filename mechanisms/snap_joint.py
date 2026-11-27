"""Snap-together ball joint."""
from __future__ import annotations

import math

from .ball_joint import LAND_MM, LEAN_EXTRA, MIN_MOUTH_SLACK, MIN_NECK_D, BallJoint

KEYWORD = "snap"          # the word used in a recipe:  type: snap

NOTE = """\
SNAP-TOGETHER BALL JOINT. The two halves are printed as separate parts and pushed together by
hand, like a ball-jointed doll. One part carries a ball on a short neck. The other carries a
socket whose mouth is a little narrower than the ball, so the ball has to squeeze past a lip
and then clicks into place and stays. So that hard plastic can do this, the socket is a thin
cup cut into springy fingers by slits, standing in a narrow groove that gives the fingers room
to open. Where the body is too thin for the groove, the slits run through to the outside of the
body instead and the body's own wall does the springing. Use it for dolls and figures that are
assembled after printing, and for any joint that would be awkward to print in place.
"""

# Every number the joint is built from. Nothing else is hidden in the code below.
DEFAULTS = {
    "ball_d": 8.0,          # ball diameter, mm
    "clearance": 0.25,      # air gap between ball and socket once snapped in, mm per side
    "mouth_offset": 0.10,   # the socket mouth is this fraction of the ball diameter narrower than the ball
    "neck_ratio": 0.60,     # neck diameter as a fraction of the ball diameter
    "gap": 0.8,             # air gap between the two body parts at the centre, mm
    "swing": 20.0,          # how far the joint can bend each way, degrees
    "cut_radius": 12.0,     # radius of the cut that separates the two parts, mm (set from the body's size)
    "anchor": 2.0,          # how far the neck is buried in the ball-side part, mm
    "lead": 0.6,            # sloped lead-in at the mouth that guides the ball in, mm
    "cup_wall": 1.6,        # thickness of the springy cup around the ball, mm
    "moat": True,           # True: a groove around the cup lets it open. False: slits run through the body wall instead
    "moat_w": 1.0,          # width of that groove, mm
    "slits": 4,             # how many slits divide the cup into fingers
    "slit_w": 1.0,          # width of each slit, mm
    "finger": 1.0,          # how far below the ball's middle the slits reach, as a fraction of the socket radius (1 = to the bottom)
    "outer_wall": 1.2,      # body wall that must be left outside the groove, mm
}
SAFE_STRETCH = 2.5          # percent - PLA fingers asked to bend further than about this tend to crack


def room_needed(clearance=DEFAULTS["clearance"], cup_wall=DEFAULTS["cup_wall"], moat_w=DEFAULTS["moat_w"],
                outer_wall=DEFAULTS["outer_wall"]):
    """How much wider than its ball a body must be to hold a socket with a groove around it, mm."""
    return 2 * (clearance + cup_wall + moat_w + outer_wall)


def sizes(ball_d, clearance, mouth_offset, neck_ratio, gap, swing, cut_radius, anchor,
          lead, cup_wall, moat, moat_w, slits, slit_w, finger, outer_wall):
    """Work out every derived size and check the numbers make a joint that can exist.
    Raises ValueError with a plain-English reason if they don't."""
    if ball_d < 2:
        raise ValueError("The ball is too small to print (under 2 mm).")
    if clearance < 0:
        raise ValueError("The air gap can't be less than 0.")
    if not 0.02 <= mouth_offset <= 0.4:
        raise ValueError("The mouth offset should be between 2% and 40% of the ball diameter.")
    if gap < 0.3:
        raise ValueError("The gap between the two parts must be at least 0.3 mm so the joint can turn.")
    if not 2 <= int(slits) <= 12:
        raise ValueError("A snap socket needs between 2 and 12 slits.")
    if slit_w < 0.4 or cup_wall < 0.8:
        raise ValueError("The slits must be at least 0.4 mm wide and the cup wall at least 0.8 mm, or they won't print.")
    ball_r = ball_d / 2
    socket_r = ball_r + clearance
    mouth_r = ball_r * (1 - mouth_offset)               # the narrowest point the ball must squeeze through
    depth = math.sqrt(socket_r ** 2 - mouth_r ** 2)     # from that narrowest point down to the ball's centre
    face_z = -gap / 2                                   # the socket part's flat face
    centre_z = face_z - lead - depth
    neck_r = min(ball_r * neck_ratio, mouth_r - max(clearance, MIN_MOUTH_SLACK))
    if neck_r * 2 < MIN_NECK_D:
        raise ValueError(f"A {ball_d:g} mm ball leaves a neck only {neck_r * 2:.1f} mm thick, which would snap. Use a bigger ball.")
    # the joint stops bending when the neck meets the edge of the mouth
    def stop(edge_r, edge_depth):
        reach = math.hypot(edge_r, edge_depth)
        return math.degrees(math.atan2(edge_r, edge_depth) - math.asin(min(1.0, neck_r / reach)))
    swing_limit = min(stop(mouth_r, depth), stop(mouth_r + lead, depth + lead))
    swing_used = max(0.0, min(swing, swing_limit))
    cup_r = socket_r + cup_wall
    finger_len = lead + depth + finger * socket_r       # how long each springy finger is
    flat_r = cup_r + moat_w + 0.4 if moat else cup_r    # the socket's cup and groove reach out to here
    cut_radius = max(cut_radius, flat_r + 0.5)
    # both cut faces lean back from the joint's middle, so the joint can really bend as far as it says (see ball_joint.py)
    lean = math.tan(math.radians(swing_used / 2 + LEAN_EXTRA)) if swing_used > 0 else 0.0
    lip_r = mouth_r + lead + LAND_MM
    squeeze = ball_r - mouth_r                          # how far each finger must spring open to let the ball in
    stretch = 150.0 * cup_wall * squeeze / finger_len ** 2      # rough bending strain at the finger's root, percent
    return {
        "ball_d": ball_d, "clearance": clearance, "socket_d": socket_r * 2, "mouth_d": mouth_r * 2,
        "neck_d": neck_r * 2, "captive_overlap": squeeze, "squeeze": squeeze, "depth": depth, "centre_z": centre_z,
        "gap": gap, "swing": swing_used, "swing_limit": swing_limit, "flat_r": flat_r, "cut_radius": cut_radius,
        "rim_rise": cut_radius * lean, "lean": lean, "lip_r": lip_r, "anchor": anchor, "lead": lead, "cup_wall": cup_wall,
        "cup_d": cup_r * 2, "moat": bool(moat), "moat_w": moat_w, "slits": int(slits), "slit_w": slit_w,
        "finger_len": finger_len, "stretch": stretch, "socket_depth": lead + depth + socket_r,
    }


def snap_joint(ball_d=DEFAULTS["ball_d"], clearance=DEFAULTS["clearance"], mouth_offset=DEFAULTS["mouth_offset"],
               neck_ratio=DEFAULTS["neck_ratio"], gap=DEFAULTS["gap"], swing=DEFAULTS["swing"],
               cut_radius=DEFAULTS["cut_radius"], anchor=DEFAULTS["anchor"], lead=DEFAULTS["lead"],
               cup_wall=DEFAULTS["cup_wall"], moat=DEFAULTS["moat"], moat_w=DEFAULTS["moat_w"], slits=DEFAULTS["slits"],
               slit_w=DEFAULTS["slit_w"], finger=DEFAULTS["finger"], outer_wall=DEFAULTS["outer_wall"]) -> BallJoint:
    """Build the joint as exact CAD solids, in the joint's own position:
    the centre of the cut is at the origin and +Z points from the socket part to the ball part."""
    from build123d import Align, Axis, Box, Cylinder, Plane, Polygon, Pos, Rot, Sphere, revolve
    d = sizes(ball_d, clearance, mouth_offset, neck_ratio, gap, swing, cut_radius, anchor,
              lead, cup_wall, moat, moat_w, slits, slit_w, finger, outer_wall)
    cz, half, face = d["centre_z"], gap / 2, -gap / 2
    socket_r, mouth_r, cup_r = d["socket_d"] / 2, d["mouth_d"] / 2, d["cup_d"] / 2
    above = face + 1.0 + d["rim_rise"]                  # safely above the socket part's face, in the air of the gap

    def spun(outline):
        return revolve(Plane.XZ * Polygon(*outline, align=None), Axis.Z, 360)

    # the ball and its neck
    neck_top = half + anchor
    stud = Pos(0, 0, cz) * Sphere(ball_d / 2) + Pos(0, 0, (cz + neck_top) / 2) * Cylinder(d["neck_d"] / 2, neck_top - cz)

    # the hollow: a sloped lead-in, the narrow mouth, then the round socket
    throat = spun([(0, above), (mouth_r + lead, above), (mouth_r + lead, face), (mouth_r, face - lead), (mouth_r, cz), (0, cz)])
    cutter = Pos(0, 0, cz) * Sphere(socket_r) + throat
    # the slits that turn the cup into springy fingers
    bottom = face - d["finger_len"]
    reach = cup_r + moat_w / 2 if moat else d["cut_radius"] + 1.0
    for k in range(d["slits"]):
        slab = Pos(0, 0, bottom) * Box(reach, slit_w, above - bottom, align=(Align.MIN, Align.CENTER, Align.MIN))
        cutter += Rot(0, 0, (k + 0.5) * 360 / d["slits"]) * slab
    # the groove that gives the fingers room to open
    if moat:
        cutter += spun([(cup_r, above), (cup_r + moat_w, above), (cup_r + moat_w, bottom), (cup_r, bottom)])

    # the slice that separates the two parts: the socket side flat over the mouth, both sides leaning back beyond it
    rl, rc, k = d["lip_r"], d["cut_radius"], d["lean"]
    gap_cutter = spun([(0, -half), (rl, -half), (rc, -half - (rc - rl) * k), (rc, half + rc * k), (0, half)])
    return BallJoint(stud, cutter, gap_cutter, d)


build = snap_joint


def sample(ball_d=DEFAULTS["ball_d"], clearance=DEFAULTS["clearance"], **more):
    """Two small blocks to print and snap together, to feel a joint without printing a whole toy.
    They sit side by side on the bed: the socket block with its mouth facing up, the ball block with its ball up.
    Returns (socket_block, ball_block, dims)."""
    from build123d import Align, Box, Pos, Rot
    params = {**DEFAULTS, **more, "ball_d": ball_d, "clearance": clearance}
    probe = sizes(**params)
    wall = params["outer_wall"] + 0.8
    side = (probe["cup_d"] + 2 * params["moat_w"] if params["moat"] else probe["cup_d"]) + 2 * wall
    j = snap_joint(**{**params, "swing": 0.0, "cut_radius": side})        # flat faces: these are test blocks, not a toy
    d = j.dims
    face = -d["gap"] / 2
    deep = d["socket_depth"] + 2.0                                         # room for the socket plus a floor
    socket_block = Pos(0, 0, face - deep) * Box(side, side, deep, align=(Align.CENTER, Align.CENTER, Align.MIN)) - j.socket_cutter
    grip = max(6.0, ball_d * 0.75)
    ball_block = Pos(0, 0, -face) * Box(side, side, d["anchor"] + grip, align=(Align.CENTER, Align.CENTER, Align.MIN)) + j.stud
    top = -face + d["anchor"] + grip
    socket_block = Pos(0, 0, deep - face) * socket_block                  # stand it on the bed, mouth up
    ball_block = Pos(side + 6.0, 0, top) * Rot(180, 0, 0) * ball_block    # turn it over: block on the bed, ball on top
    return socket_block, ball_block, d


def self_test():
    """Build the joint once and check it is a real joint that can be snapped together."""
    from build123d import Align, Box, Pos
    j = snap_joint()
    d = j.dims
    for name in ("stud", "socket_cutter", "gap_cutter"):
        shape = getattr(j, name)
        assert shape.is_valid and shape.volume > 0, f"{name} is not a valid solid"
    assert abs(d["socket_d"] - (d["ball_d"] + 2 * d["clearance"])) < 1e-9
    assert d["mouth_d"] < d["ball_d"], "the mouth must be narrower than the ball or it won't stay in"
    assert abs(d["squeeze"] - 0.05 * d["ball_d"]) < 1e-9, "the lip should hold the ball by 10% of its diameter in all"
    assert d["neck_d"] + 2 * MIN_MOUTH_SLACK <= d["mouth_d"] + 1e-9, "the neck must pass through the mouth with room to spare"
    # a block with the socket cut into it must stay in one piece: fingers joined at their roots
    side = d["cup_d"] + 2 * d["moat_w"] + 6
    face = -d["gap"] / 2
    block = Pos(0, 0, face - d["socket_depth"] - 2) * Box(side, side, d["socket_depth"] + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))
    socket_block = block - j.socket_cutter
    assert socket_block.is_valid and len(socket_block.solids()) == 1, "the socket block fell apart"
    # snapped together, the ball sits in the socket without touching it
    shared = socket_block & j.stud
    assert shared is None or shared.volume < 1e-6, "the ball overlaps the socket"
    air = socket_block.distance_to(j.stud)
    assert abs(air - d["clearance"]) < 0.02, f"air gap is {air:.3f} mm, expected {d['clearance']}"
    # the same joint without the groove, for thin bodies
    thin = snap_joint(moat=False, cut_radius=6.0)
    thin_block = Pos(0, 0, face - 12) * Box(11.5, 11.5, 12, align=(Align.CENTER, Align.CENTER, Align.MIN)) - thin.socket_cutter
    assert thin_block.is_valid and len(thin_block.solids()) == 1, "the thin-body socket fell apart"
    a, b, _ = sample()
    assert a.is_valid and b.is_valid and len(a.solids()) == 1 and len(b.solids()) == 1
    assert abs(a.bounding_box().min.Z) < 1e-6 and abs(b.bounding_box().min.Z) < 1e-6, "the sample must sit on the bed"
    assert a.distance_to(b) > 3, "the two sample blocks must print apart"
    try:
        snap_joint(ball_d=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("an impossible joint should be refused")
    return (f"ball {d['ball_d']:g} mm snaps through a {d['mouth_d']:g} mm mouth into a {d['socket_d']:g} mm socket; "
            f"{d['slits']} fingers each spring open {d['squeeze']:.2f} mm (about {d['stretch']:.1f}% stretch)")
