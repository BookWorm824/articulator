"""Trailer hitch: a ball on the truck, a snap socket on the trailer's drawbar."""
from __future__ import annotations

from dataclasses import dataclass

KEYWORD = "hitch"         # the word used in a recipe

NOTE = """\
TRAILER HITCH. A small ball stands up behind the truck, and a socket on the end of the
trailer's drawbar pushes down over it. It is the snap-together ball joint again: the socket
is a springy cup whose mouth is a little narrower than the ball, so it clicks on, lets the
trailer swing from side to side and rock over bumps, and pulls off again when the two are
pulled apart hard. The socket is part of the trailer's floor and prints with it. The ball
cannot be, because the floor prints upside down, so it is a separate small piece - the tow
bar - with the ball at one end and a keyed peg at the other. The peg pushes into a block
under the back of the truck until its split tip springs open on the far side and holds it.
Use it to couple any two rolling toys.
"""

# Every number the hitch is built from.
DEFAULTS = {
    "ball_d": 8.0,          # ball diameter, mm (8 at 1:24)
    "clearance": 0.25,      # air gap between ball and socket once it is on, mm per side
    "gap": 2.0,             # air between the socket's mouth and the tow bar under it, so the trailer can rock, mm
    "roof": 1.2,            # plastic left above the socket, mm
    "wall": 1.2,            # plastic left round the groove the socket's fingers stand in, mm
    "rod_d": 5.0,           # the tow bar's peg: diameter, mm
    "rod_flat": 0.5,        # depth of the flat along the peg (it prints lying on it, and it stops the bar turning), mm
    "fit": 0.15,            # air gap round the peg in its block, mm per side
    "block_len": 10.0,      # length of the block under the truck that the peg goes through, mm
    "block_wall": 1.5,      # plastic left round the peg in that block, mm
    "arm_len": 11.0,        # from the back of the truck to the middle of the ball, mm
    "arm_w": 7.0,           # width of the tow bar behind the truck, mm
    "bar_len": 32.0,        # from the front of the trailer to the middle of its socket, mm
    "bar_w": 14.0,          # width of the trailer's drawbar, mm
    "barb": 0.35,           # how far each side of the peg's split tip stands out, mm
    "barb_len": 1.6,        # length of the tip's sloped nose, mm
    "slot_w": 1.3,          # width of the split in the tip, mm
}
SAFE_STRETCH = 2.5          # percent - PLA asked to bend further than about this tends to crack


@dataclass
class Hitch:
    """The hitch as CAD solids. `housing` and `block` are in a floor's printing position (the floor lies upside down,
    from Z = 0 up to its thickness, with what hangs under it built upwards); `tow_bar` lies the way it prints."""
    housing: object          # add to the end of the trailer's drawbar: the socket, mouth upwards as it prints, centred on the origin
    block: object            # add under the back of the truck: its back face is at X = 0 and it runs forwards along +X
    tow_bar: object          # the separate piece: the peg runs forwards along +X from X = 0, the ball stands up behind
    dims: dict               # every derived size; heights are measured up from the floor's underside as the vehicle stands
    blank: object = None     # the socket's housing before the socket is cut into it...
    cutter: object = None    # ...and the socket to cut, for building the housing into a drawbar


def sizes(thickness=4.0, ball_d=DEFAULTS["ball_d"], clearance=DEFAULTS["clearance"], gap=DEFAULTS["gap"], roof=DEFAULTS["roof"],
          wall=DEFAULTS["wall"], rod_d=DEFAULTS["rod_d"], rod_flat=DEFAULTS["rod_flat"], fit=DEFAULTS["fit"],
          block_len=DEFAULTS["block_len"], block_wall=DEFAULTS["block_wall"], arm_len=DEFAULTS["arm_len"], arm_w=DEFAULTS["arm_w"],
          bar_len=DEFAULTS["bar_len"], bar_w=DEFAULTS["bar_w"], barb=DEFAULTS["barb"], barb_len=DEFAULTS["barb_len"],
          slot_w=DEFAULTS["slot_w"]):
    """Work out every derived size. Raises ValueError with a plain reason if the numbers can't make a hitch."""
    from . import snap_joint as sj
    if not 5 <= ball_d <= 20:
        raise ValueError("The hitch ball should be between 5 and 20 mm.")
    j = sj.sizes(**{**sj.DEFAULTS, "ball_d": ball_d, "clearance": clearance, "gap": gap, "swing": 0.0})
    cup_h = j["socket_depth"] + roof                         # height of the socket's housing
    housing_r = j["flat_r"] + wall
    r = rod_d / 2
    face = thickness - cup_h                                 # the socket's mouth, facing down
    arm_top = face - gap
    rod_z = arm_top - r                                      # the middle of the tow bar's peg
    prong = block_len - 1.0 + barb_len                       # length of the split in the peg's tip
    if arm_len < housing_r + 1.5:
        raise ValueError("The tow bar is too short: the trailer's socket would rub on the back of the truck when it turns.")
    if j["neck_d"] > arm_w:
        raise ValueError("The tow bar is too narrow for a ball this size.")
    return {
        **j, "thickness": thickness, "cup_h": cup_h, "housing_r": housing_r, "roof": roof, "face_z": face, "ball_z": face + j["lead"] + j["depth"],
        "arm_top": arm_top, "rod_z": rod_z, "rod_d": rod_d, "rod_flat": rod_flat, "fit": fit, "block_len": block_len,
        "block_w": rod_d + 2 * fit + 2 * block_wall + 1.0, "block_low": rod_z - r - fit - block_wall, "arm_len": arm_len, "arm_w": arm_w,
        "arm_h": rod_d - rod_flat, "bar_len": bar_len, "bar_w": bar_w, "barb": barb, "barb_len": barb_len, "slot_w": slot_w, "prong": prong,
        "peg_len": block_len + 0.2 + barb_len, "peg_stretch": 150.0 * ((rod_d - slot_w) / 2) * barb / prong ** 2,
        "rock": 57.3 * gap / housing_r,                      # roughly how far the trailer can rock on the ball, degrees
    }


def hitch(thickness=4.0, **numbers) -> Hitch:
    """Build both halves of the hitch as exact CAD solids."""
    from build123d import Align, Box, Cylinder, Pos, Rot
    from . import axle as ax
    from . import snap_joint as sj
    d = sizes(thickness, **numbers)
    low = (Align.MIN, Align.CENTER, Align.MIN)
    j = sj.snap_joint(ball_d=d["ball_d"], clearance=d["clearance"], gap=d["gap"], swing=0.0, cut_radius=d["housing_r"] + 1.0)
    # the socket: a round housing standing on the bed with the springy cup inside it, mouth upwards
    blank = Cylinder(d["housing_r"], d["cup_h"], align=(Align.CENTER, Align.CENTER, Align.MIN))
    cutter = Pos(0, 0, d["cup_h"] + d["gap"] / 2) * j.socket_cutter
    housing = blank - cutter
    # the block under the truck: a keyed hole right through it, the flat side of the hole uppermost as it prints
    r, t = d["rod_d"] / 2, thickness
    top = t - d["block_low"]                                 # how high the block stands above the bed, floor included
    axis = t - d["rod_z"]
    bore = Pos(-1, 0, axis) * (Rot(0, 90, 0) * Cylinder(r + d["fit"], d["block_len"] + 2, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    bore = bore & (Pos(-2, 0, 0) * Box(d["block_len"] + 4, 4 * r, axis + r - d["rod_flat"] + d["fit"], align=low))
    block = Box(d["block_len"], d["block_w"], top, align=low) - bore
    # the tow bar: a peg with a split, barbed tip (the snap-on axle's tip), a flat arm, and the ball standing on the arm
    peg = ax.snap_axle({"axle_d": d["rod_d"], "axle_flat": d["rod_flat"], "length": 2 * d["peg_len"], "prong": d["prong"],
                        "slot_w": d["slot_w"], "barb": d["barb"], "barb_len": d["barb_len"]})
    peg = peg & (Pos(0, 0, -1) * Box(d["peg_len"] + 2, 4 * r, 4 * r, align=low))      # one end of it
    back = d["arm_len"] + d["neck_d"] / 2 + 1.5
    arm = Pos(-back, 0, 0) * Box(back, d["arm_w"], d["arm_h"], align=low)
    stud = Pos(-d["arm_len"], 0, d["arm_h"] + d["gap"] / 2) * (Rot(180, 0, 0) * j.stud)
    tow_bar = peg + arm + stud
    d["tow_bar_size"] = [round(back + d["peg_len"], 1), round(d["arm_w"], 1), round(d["arm_h"] + d["gap"] / 2 - d["centre_z"] + d["ball_d"] / 2, 1)]
    return Hitch(housing, block, tow_bar, d, blank, cutter)


build = hitch


def bar_in_block(tow_bar, d):
    """The tow bar moved from the way it prints to where it sits in the truck's block (the floor lying upside down as it prints)."""
    from build123d import Pos, Rot
    return Pos(0, 0, d["thickness"] - d["rod_z"] + (d["rod_d"] / 2 - d["rod_flat"])) * (Rot(180, 0, 0) * tow_bar)


def bar_under_socket(tow_bar, d):
    """The tow bar moved to where it sits when the trailer's socket (as it prints, mouth up, centred on the origin) is on its ball."""
    from build123d import Pos, Rot
    return Pos(-d["arm_len"], 0, d["cup_h"] + d["gap"] + d["arm_h"]) * (Rot(0, 180, 0) * tow_bar)


def self_test():
    """Build the hitch and check it couples, holds, and that the tow bar locks into the truck."""
    from build123d import Pos
    h = hitch()
    d = h.dims
    for name in ("housing", "block", "tow_bar"):
        shape = getattr(h, name)
        assert shape.is_valid and len(shape.solids()) == 1, f"the {name} is not one valid solid"
    assert abs(h.housing.bounding_box().min.Z) < 1e-6 and abs(h.tow_bar.bounding_box().min.Z) < 1e-6, "both must sit on the bed"
    assert d["ball_d"] == 8.0 and d["mouth_d"] < d["ball_d"] and abs(d["socket_d"] - (d["ball_d"] + 2 * d["clearance"])) < 1e-9
    # coupled: the ball sits in the socket without touching it, and is held
    on = bar_under_socket(h.tow_bar, d)
    hit = h.housing & on
    assert hit is None or hit.volume < 1e-6, "the ball overlaps the socket"
    air = h.housing.distance_to(on)
    assert abs(air - d["clearance"]) < 0.02, f"air gap is {air:.3f} mm, expected {d['clearance']}"
    off = Pos(0, 0, 1.5) * on                                # pulled apart a little: the socket's lip is in the way
    hit = h.housing & off
    assert hit is not None and hit.volume > 0.01, "nothing holds the socket on the ball"
    # the tow bar in the truck's block: a snug fit, stopped by its shoulder, held by its split tip, unable to turn
    seated = bar_in_block(h.tow_bar, d)
    hit = h.block & seated
    assert hit is None or hit.volume < 1e-4, "the tow bar does not fit its block"
    assert abs(h.block.distance_to(seated)) < 0.01, "the tow bar's shoulder should rest against the block"
    for move, what in (((-1.2, 0, 0), "nothing holds the tow bar in its block"), ((1.0, 0, 0), "nothing stops the tow bar being pushed in too far")):
        hit = h.block & (Pos(*move) * seated)
        assert hit is not None and hit.volume > 0.005, what
    from build123d import Axis
    turned = seated.rotate(Axis((0, 0, d["thickness"] - d["rod_z"]), (1, 0, 0)), 90)
    hit = h.block & turned
    assert hit is not None and hit.volume > 0.01, "the tow bar can turn in its block"
    assert d["peg_stretch"] < SAFE_STRETCH and d["stretch"] < SAFE_STRETCH
    try:
        hitch(ball_d=3.0)
    except ValueError:
        pass
    else:
        raise AssertionError("an impossible hitch should be refused")
    return (f"{d['ball_d']:g} mm ball in a {d['socket_d']:g} mm snap socket ({air:.2f} mm of air), on a tow bar "
            f"{d['tow_bar_size'][0]:g} mm long with a {d['rod_d']:g} mm keyed peg; the trailer can rock about {d['rock']:.0f} degrees")
