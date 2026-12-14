"""Take-apart vehicle kit (Reels 30 and 38, Build list 49, 5 December 2026): a chunky toy vehicle that a child takes apart
and builds again with a printed screwdriver.

One parts language for every vehicle: flat side frames, a body block between them, wheels, swing arms, and ONE size of
big screw for every join. The screw has a wide head with a deep cross, a smooth neck that wheels and arms turn on, and a
coarse rounded thread. It is the axle and the pivot as well as the fixing:

  frame to body    the screw goes through the frame (the neck is as long as the frame is thick) into a threaded hole in
                   the body, and clamps the frame on
  wheel or arm     the wheel or arm turns on the neck (1 mm thinner than it), and the screw goes into a threaded hole in
                   the frame; the shoulder where the neck meets the thread stops it, so nothing is squeezed
  arm to bucket    the same, into a threaded hole in the bucket's side

Every part prints flat in one colour with no supports; the screws print standing on their heads. The brief and ChatGPT's
target picture: research/take-apart-vehicle-art-direction.md, look/take-apart-loader-target.png.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, CS, F, Made, extrude

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
GROUP = "Dollhouses and toys"

# the one screw (mm): never scaled; the play in the threads comes from your printer's calibration
HEAD_D, HEAD_H = 26.0, 7.0
HEAD_BIG = 34.0            # the big head: wider than the small-parts size check (31.7 mm), whichever way it is turned
NECK_D, NECK_L = 14.0, 9.0
THREAD_D, PITCH, DEPTH, THREAD_L = 12.0, 3.0, 1.0, 9.0
CROSS_L, CROSS_W, CROSS_DEEP = 16.0, 5.0, 4.5
TURN_GAP = 0.35            # round the neck, for a wheel or arm that turns on it
T_FRAME = NECK_L           # frames are clamped: as thick as the neck is long
T_TURN = NECK_L - 1.0      # wheels' hubs and arms turn: 1 mm thinner
W_BODY = 50.0              # the body's width between the frames
SLOTS = {"body": 1, "frames": 2, "arms": 3, "hubs": 4, "handle": 5, "screws": 6}
HEADS = {"round": "Round", "hex": "Soft hexagon", "flower": "Flower"}
SIZES = {"standard": "Standard (26 mm: they fit the small-parts size check)",
         "big": "Big (about 34 mm: wider than the small-parts size check)"}


def head_size(s):
    """How wide the screws' heads are for these settings (only the head changes: the neck, thread and cross never do)."""
    return HEAD_BIG if s.get("head_size", "standard") == "big" else HEAD_D


# ----------------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------------
def soft_hex(d, r=None):
    """A hexagon `d` mm across its points with deeply rounded corners (the kit's signature shape)."""
    r = d * 0.16 if r is None else r
    return CS.circle(d / 2 - r * 1.15, 6).offset(r, ROUND, circular_segments=48).rotate(30)


def flower(d, petals=6):
    a = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    rr = d / 2 * (0.86 + 0.14 * np.cos(petals * a))
    return CS([[(float(x), float(y)) for x, y in zip(rr * np.cos(a), rr * np.sin(a))]])


def plate(cs, t, soft=1.2):
    """A flat part lying on the bed: a small 45-ish degree foot at the bottom edge and a rounded top edge."""
    foot = 0.6
    return extrude(cs.offset(-foot, ROUND), foot + 0.01) + makers.soft_extrude(cs, t - foot, foot, soft)


def thread_section(d_major, inside=False, gap=0.3, n=120):
    """The screw thread's cross-section: going once round is going up one pitch. A flat crest and root, and flanks that
    lean no more than 45 degrees, so it prints standing up and turns easily even when a little rough."""
    r_maj = d_major / 2 + (gap if inside else 0.0)
    r_min = r_maj - DEPTH
    pts = []
    for k in range(n):
        f = k / n
        if f < 0.15:
            r = r_maj
        elif f < 0.5:
            r = r_maj - DEPTH * (f - 0.15) / 0.35
        elif f < 0.65:
            r = r_min
        else:
            r = r_min + DEPTH * (f - 0.65) / 0.35
        th = 2 * math.pi * f
        pts.append((r * math.cos(th), r * math.sin(th)))
    return makers.poly(pts)


def threaded(length, inside=False, gap=0.3):
    turns = length / PITCH
    return thread_section(THREAD_D, inside, gap).extrude(length, n_divisions=max(8, int(turns * 24)), twist_degrees=360.0 * turns)


def thread_hole(depth, gap, through=False):
    """The shape to cut a threaded hole `depth` deep from z = 0 upwards, with an easy start at its mouth (and at the far
    end too when it goes right through)."""
    cut = threaded(depth + PITCH, True, gap).translate((0, 0, -PITCH / 2))
    r = THREAD_D / 2 + gap
    mouth = M.cylinder(1.2, r + 0.6, r - DEPTH, 64).translate((0, 0, -0.01))
    cut = cut + mouth
    if through:
        cut = cut + mouth.mirror((0, 0, 1)).translate((0, 0, depth))
    else:                                                       # (a blind hole ends in a 45 degree point, not a flat roof)
        cut = cut + M.cylinder(r + 0.01, r, 0.0, 64).translate((0, 0, depth))
    return cut


def roof_45(gap):
    """A little 45 degree peak above a threaded hole that lies on its side, so its top prints without sagging."""
    r = THREAD_D / 2 + gap
    k = r / math.sqrt(2)
    return makers.poly([(-k, k), (0.0, r * math.sqrt(2)), (k, k), (0.0, 0.0)])


def head_outline(head="round", d=HEAD_D):
    """The head's outline, `d` mm across for a round one. The shaped ones reach a little further out at their points
    (the big flower less so, to stay clear of the wheels)."""
    if head == "hex":
        return soft_hex(d * 1.06)
    if head == "flower":
        return flower(d * (1.06 if d <= HEAD_D else 1.012))
    return CS.circle(d / 2, 96)


def head_reach(head="round", d=HEAD_D):
    """How far the head reaches from the screw's middle at its widest (it sweeps this circle as it turns)."""
    b = head_outline(head, d).bounds()
    return max(abs(v) for v in b)


def screw(head="round", gap=0.3, d=HEAD_D):
    """The screw standing on its head (the cross is on the bed): head, smooth neck, thread, blunt tip. `d` is how wide
    the head is; everything else is the same on every screw."""
    outline = head_outline(head, d)
    hd = plate(outline, HEAD_H, soft=2.2)
    cross = makers.union(makers.rounded_rect(CROSS_L, CROSS_W, CROSS_W / 2), makers.rounded_rect(CROSS_W, CROSS_L, CROSS_W / 2))
    hd = hd - extrude(cross, CROSS_DEEP + 0.01, -0.01) - extrude(cross.offset(0.5, ROUND), 0.5, -0.01)
    neck = M.cylinder(NECK_L + 0.01, NECK_D / 2, NECK_D / 2, 96).translate((0, 0, HEAD_H - 0.01))
    th = threaded(THREAD_L).translate((0, 0, HEAD_H + NECK_L - 0.01))
    tip_z = HEAD_H + NECK_L + THREAD_L
    keep = M.cylinder(THREAD_L + 0.02, THREAD_D / 2 + 1, THREAD_D / 2 + 1, 64).translate((0, 0, HEAD_H + NECK_L - 0.02)) - \
        (M.cylinder(1.6, THREAD_D / 2 + 1, THREAD_D / 2 - DEPTH - 0.6, 64).mirror((0, 0, 1)).translate((0, 0, tip_z))
         ^ M.cylinder(1.6, 99, 99, 8).translate((0, 0, tip_z - 1.6)))
    tip = M.cylinder(1.6, THREAD_D / 2 - DEPTH, THREAD_D / 2 - DEPTH - 1.4, 64).translate((0, 0, tip_z - 1.6))
    return hd + neck + ((th ^ keep) + tip)


def screwdriver(gap=0.3):
    """A chunky screwdriver standing on the end of its handle: a fat soft-hexagon grip, a short thick shaft and a deep
    cross blade that seats in the screws' heads (its arms a little narrower than the cross)."""
    grip_l, grip_d = 62.0, 34.0
    handle = plate(soft_hex(grip_d), grip_l, soft=6.0)
    for k in range(6):                                      # long shallow flutes for small fingers
        a = math.radians(60 * k)
        handle = handle - M.cylinder(grip_l - 22, 3.0, 3.0, 24).translate((math.cos(a) * (grip_d / 2 - 0.6), math.sin(a) * (grip_d / 2 - 0.6), 9))
    collar = M.cylinder(6.0, 9.0, 6.5, 64).translate((0, 0, grip_l - 2.0))          # (45 degrees in to the shaft)
    shaft_l = 40.0
    shaft = M.cylinder(shaft_l, 6.5, 6.5, 64).translate((0, 0, grip_l))
    w = CROSS_W - 2 * gap - 0.2
    blade = makers.union(makers.rounded_rect(CROSS_L - 1.2, w, w / 2), makers.rounded_rect(w, CROSS_L - 1.2, w / 2))
    tip_h = CROSS_DEEP + 1.5
    z0 = grip_l + shaft_l
    tip = extrude(blade, tip_h - 1.0, z0 - 0.01) + extrude(blade.offset(-0.5, ROUND), 1.01, z0 + tip_h - 1.0 - 0.01)
    neck = M.cylinder(3.0, 6.5, CROSS_L / 2 - 0.5, 64).translate((0, 0, z0 - 3.0))     # (flares out under the blade's arms)
    return handle + collar, shaft + neck + tip


# ----------------------------------------------------------------------------
# The loader
# ----------------------------------------------------------------------------
# side view, x forward-back (the bucket at -x), z up; every flat part is drawn in this view
AXLES = [(-30.0, 27.0), (62.0, 27.0)]
WHEEL_D, WHEEL_W = 54.0, 22.0
BODY_SCREWS = [(16.0, 38.0), (76.0, 70.0)]
PIVOT = (-37.0, 72.0)          # (high enough that a big screw head here clears the front wheel)
BUCKET_PIVOT = (-98.0, 36.0)


def loader_body():
    low = makers.rounded_rect(128, 42, 8).translate((20, 35))
    cab = makers.poly([(-12, 45), (42, 45), (42, 90), (-6, 92)])          # (leaning forward a little)
    engine = makers.rounded_rect(36, 34, 8).translate((66, 62))
    body = makers.union(low, cab, engine).offset(-9, ROUND).offset(9, ROUND)
    window = soft_hex(30).translate((16, 72))
    return body - window


def loader_frame():
    low = makers.rounded_rect(132, 44, 10).translate((18, 34))
    tower = makers.rounded_rect(30, 52, 10).translate((-37, 59))
    back = makers.rounded_rect(36, 44, 10).translate((66, 56))
    frame = makers.union(low, tower, back).offset(6, ROUND).offset(-6, ROUND)
    return frame - soft_hex(16).translate((54, 62))                   # (a window of the signature shape)


def arm_shape(a, b, w=20.0):
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0)
    bar = makers.rounded_rect(L + w, w, w / 2).translate((L / 2, 0))
    slot = makers.rounded_rect(L - w * 1.4, 5.0, 2.5).translate((L / 2, 0))   # (a long oval dent's place; cut later)
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return bar.rotate(ang).translate((x0, y0)), slot.rotate(ang).translate((x0, y0))


def bucket(gap):
    """The bucket standing on its floor, in the side view's x and z, its width across y: a floor, a sloping back, two side
    plates, and a thick rib inside each side under the pivot for the threaded hole (straight down to the floor, so it
    prints with no overhang)."""
    width = W_BODY + 2 * T_FRAME - 1.0                          # (1 mm inside the arms, so they turn freely)
    side = makers.poly([(-86, 6), (-86, 50), (-96, 54), (-132, 42), (-136, 34), (-136, 6)]).offset(-4, ROUND).offset(4, ROUND)
    wall = 4.0
    sx, sz = BUCKET_PIVOT
    body = extrude(side, width).rotate((90, 0, 0)).translate((0, width / 2, 0))
    # hollow between the sides, above the floor and in front of the back: open along the sloping top and the front
    room_cs = makers.rounded_rect(80, 100, 6).translate((-86 - wall - 40, 6 + 5.0 + 50))     # (a 5 mm floor)
    room = extrude(room_cs, width - 2 * wall).rotate((90, 0, 0)).translate((0, width / 2 - wall, 0))
    b = body - room
    rib_cs = makers.union(CS.circle(11, 64).translate((sx, sz)), makers.rounded_rect(22, sz - 6, 3).translate((sx, (sz + 6) / 2)))
    for side_y in (1, -1):
        rib = extrude(rib_cs, 12.0).rotate((90, 0, 0)).translate((0, side_y * width / 2 + (0 if side_y > 0 else 12.0), 0))
        b = b + (rib ^ body)
    hole = thread_hole(12.0, gap, through=True)
    peak = extrude(roof_45(gap), 12.0).rotate((90, 0, 0))       # (the peak's up is z; it runs 12 mm in from the face)
    for side_y in (1, -1):
        h = hole.rotate((90 if side_y > 0 else -90, 0, 0)).translate((sx, side_y * width / 2, sz))
        b = b - h - peak.translate((sx, width / 2 if side_y > 0 else -width / 2 + 12.0, sz))
    return b.translate((0, 0, -6.0)), width


def loader(s, gap, made):
    """Every loader part in its place on the vehicle (for the picture) and as it prints. Returns (assembled, items)."""
    head, hd = s["head"], head_size(s)
    body_cs = loader_body()
    body = plate(body_cs, W_BODY, soft=3.0)
    th = thread_hole(11.0, gap)
    for x, z in BODY_SCREWS:
        body = body - th.translate((x, z, 0)) - th.rotate((180, 0, 0)).translate((x, z, W_BODY))   # (turned, not mirrored: a mirror makes a left-hand thread)
    def side_parts(flip):
        """A side frame and an arm for one side. The right side's are drawn mirrored, so both print with their rounded
        face up and stand with it facing out; the threads are cut afterwards, so both sides keep ordinary threads."""
        fl = (lambda cs: cs.scale((-1.0, 1.0))) if flip else (lambda cs: cs)        # noqa: E731
        at = (lambda x, z: (-x, z)) if flip else (lambda x, z: (x, z))              # noqa: E731
        frame_cs = fl(loader_frame())
        clear = CS.circle(NECK_D / 2 + 0.4, 64)
        for x, z in BODY_SCREWS:
            frame_cs = frame_cs - clear.translate(at(x, z))
        frame = plate(frame_cs, T_FRAME, soft=1.6)
        for x, z in AXLES + [PIVOT]:
            frame = frame - thread_hole(T_FRAME, gap, through=True).translate((*at(x, z), 0))
        arm_cs, dent = arm_shape(PIVOT, BUCKET_PIVOT)
        turn = CS.circle(NECK_D / 2 + TURN_GAP, 64)
        arm_cs = fl(arm_cs - turn.translate(PIVOT) - turn.translate(BUCKET_PIVOT))
        arm = plate(arm_cs, T_TURN, soft=1.6) - extrude(fl(dent), 1.2, T_TURN - 1.2 + 0.01)
        return frame, arm

    frames, arms = {}, {}
    for side in (1, -1):
        frames[side], arms[side] = side_parts(side > 0)
    wheel, hub = wheel_parts(gap, head_d=hd)
    bk, bw = bucket(gap)
    sc = screw(head, gap, hd)

    def stand(solid, inner, side):
        """A part printed lying (side view in x, y; thickness up z) stood up on the vehicle, its inner face `inner` mm
        out from the middle and its rounded top face looking out. Only turned, never mirrored (a mirror would turn the
        threads the wrong way)."""
        up = solid.rotate((90, 0, 0))                              # (the side view's y becomes z; the thickness runs to -y)
        if side > 0:
            return up.rotate((0, 0, 180)).translate((0, inner, 0))  # (the right side's parts are drawn mirrored for this)
        return up.translate((0, -inner, 0))

    fo = W_BODY / 2 + T_FRAME
    bo = bw / 2                                                    # the bucket's sides
    shown = [(SLOTS["body"], body.rotate((90, 0, 0)).translate((0, W_BODY / 2, 0)), "Body")]
    for side in (1, -1):
        shown.append((SLOTS["frames"], stand(frames[side], W_BODY / 2, side), "Side frame"))
        shown.append((SLOTS["arms"], stand(arms[side], fo, side), "Arm"))
        for x, z in AXLES:
            w = wheel.rotate((-90, 0, 0)) if side > 0 else wheel.rotate((90, 0, 0))
            shown.append((SLOTS["screws"], w.translate((x, side * (fo + 0.5), z)), "Wheel"))
            hb = hub.rotate((-90, 0, 0)) if side > 0 else hub.rotate((90, 0, 0))
            shown.append((SLOTS["hubs"], hb.translate((x, side * (fo + 0.5), z)), "Hub"))
        joints = [(x, z, fo) for x, z in BODY_SCREWS] + [(x, z, fo + NECK_L) for x, z in AXLES + [PIVOT]] +             [(*BUCKET_PIVOT, bo + NECK_L)]
        for x, z, yf in joints:
            p = sc.rotate((90, 0, 0)) if side > 0 else sc.rotate((-90, 0, 0))
            shown.append((SLOTS["screws"], p.translate((x, side * (yf + HEAD_H), z)), "Screw"))
    shown.append((SLOTS["body"], bk.translate((0, 0, 6.0)), "Bucket"))
    n_screws = 2 * (len(BODY_SCREWS) + len(AXLES) + 2)
    items = [{"id": "Body", "solids": [body], "qty": 1, "colored": [(SLOTS["body"], body)]},
             {"id": "Side frame (left)", "solids": [frames[-1]], "qty": 1, "colored": [(SLOTS["frames"], frames[-1])]},
             {"id": "Side frame (right)", "solids": [frames[1]], "qty": 1, "colored": [(SLOTS["frames"], frames[1])]},
             {"id": "Arm (left)", "solids": [arms[-1]], "qty": 1, "colored": [(SLOTS["arms"], arms[-1])]},
             {"id": "Arm (right)", "solids": [arms[1]], "qty": 1, "colored": [(SLOTS["arms"], arms[1])]},
             {"id": "Wheel", "solids": [wheel + hub], "qty": 4, "colored": [(SLOTS["screws"], wheel), (SLOTS["hubs"], hub)]},
             {"id": "Bucket", "solids": [bk], "qty": 1, "colored": [(SLOTS["body"], bk)]},
             {"id": "Screw", "solids": [sc], "qty": n_screws + int(s["spares"]), "colored": [(SLOTS["screws"], sc)]}]
    return shown, items, n_screws


def wheel_parts(gap, d=WHEEL_D, w=WHEEL_W, head_d=HEAD_D):
    """A chunky wheel lying on its inside face: a thin web that turns on the screw's neck, a deep socket in the outside
    face that the screw head sits down in, chunky tread blocks round the tyre, and a soft-hexagon hub (second colour) round
    the socket. `d` and `w` are the wheel's size across and its width (the loader's by default); a big wheel gets more
    tread blocks and a small one a smaller hub. `head_d` is the screw head the socket is for: a big head gets a wider socket
    and a hub that reaches nearer the tread."""
    R = d / 2
    tyre = makers.soft_extrude(CS.circle(R - 2.5, 128), w, 0.0, 2.5)
    lug = makers.rounded_rect(5.0, 7.0, 1.8).translate((R - 2.8, 0))
    n_lugs = 14 if d == WHEEL_D else max(12, int(round(14 * d / WHEEL_D)))
    lugs = makers.union(*[lug.rotate(360 * k / n_lugs) for k in range(n_lugs)])
    tyre = tyre + plate(lugs, w - 1.5, soft=1.2)
    sock = M.cylinder(w, head_d / 2 + 1.0, head_d / 2 + 1.0, 96).translate((0, 0, T_TURN))
    bore = M.cylinder(w + 2, NECK_D / 2 + TURN_GAP, NECK_D / 2 + TURN_GAP, 64).translate((0, 0, -1))
    hub_cs = soft_hex(min(head_d + 14, d - (12 if head_d <= HEAD_D else 8))) - CS.circle(head_d / 2 + 1.0, 96)
    hub = makers.soft_extrude(hub_cs, 1.2, w - 0.01, 0.6)
    face = extrude(hub_cs, 1.0, w - 1.0)                             # (the hub sits in a shallow pocket of the tyre's face)
    return tyre - sock - bore - face, hub + extrude(hub_cs, 1.0, w - 1.0)


# ----------------------------------------------------------------------------
# The steamroller and the tractor: the same parts language, built from a plan
# ----------------------------------------------------------------------------
# Each plan is drawn in the same side view as the loader (x forward-back with the front at -x, z up). It lists:
#   blocks   the parts between the frames (W_BODY wide, printed lying on their side): their outline and the points where
#            a screw comes through each frame into them
#   frame    the side frames' outline, and where its soft-hexagon window goes (None: no window)
#   wheels   (x, z, size across, width) for each axle: the wheel turns on the screw's neck, screwed into the frame
#   arm      a straight flat arm from `fixed` points on the frame (two screws, so it holds still: a raised ring round
#            each hole takes up the neck's last millimetre so the screw clamps it) or a `pivot` (it swings), to the
#            front part's pivot
#   front    the drum or the scoop between the arms' front ends: a screw through each arm into a threaded hole in it,
#            so the drum rolls (it turns with its screws, in the arms)
BOSS_H = 0.8                     # the raised ring round a fixed arm's hole: the arm plus ring is 0.2 mm short of the neck


def steamroller_plan():
    low = makers.rounded_rect(124, 48, 9).translate((34, 34))
    cab = makers.rounded_rect(60, 90, 22).translate((10, 83))           # (a tall rounded cab with a big window)
    hump = makers.rounded_rect(70, 64, 12).translate((65, 62))          # (the engine behind it)
    body = makers.union(low, cab, hump).offset(-8, ROUND).offset(8, ROUND) - soft_hex(28).translate((10, 102))
    frame = makers.union(makers.rounded_rect(131, 50, 10).translate((34.5, 33)),     # (low at the front, stepping up
                         makers.rounded_rect(102, 64, 12).translate((49, 40)),        #  behind the drum's arm)
                         makers.rounded_rect(72, 56, 14).translate((66, 68))).offset(8, ROUND).offset(-8, ROUND)
    return {"name": "steamroller",
            "blocks": [("Body", body, [(48.0, 78.0), (84.0, 82.0)])],
            "frame": frame, "window": (-20.0, 22.0),
            "wheels": [(62.0, 30.0, 60.0, 22.0)],                        # (60 mm: a big screw head beside it has room)
            "arm": {"fixed": [(-14.0, 46.0), (22.0, 59.0)], "pivot": None, "front": (-64.0, 28.0), "w": 24.0},
            "front": ("drum", 56.0)}


def bed_chamfered(cs, t, c=2.5, soft=2.5):
    """A rounded (convex) outline lying on the bed, `t` thick: a 45 degree chamfer `c` high round the bottom edge and a
    rounded top edge, so its end looks nearly round. Prints with no support."""
    low = M.batch_hull([extrude(cs.offset(-c, ROUND), 0.02), extrude(cs, 0.02, c - 0.02)])
    return low + makers.soft_extrude(cs, t - c + 0.01, c - 0.01, soft)


def exhaust(x, z0, top):
    """The tractor's exhaust stack, lying on the bed beside the bonnet (it is part of the body, on the side that prints
    face down): a chunky upright pipe with a wider rain cap. Side view x and z; `z0` is where it starts inside the bonnet
    and `top` the top of its cap. The cap flares out at 45 degrees and every edge leans 45 degrees or less."""
    pipe_w, cap_w, cap_h, flare = 15.0, 24.0, 7.0, 4.5
    pipe = makers.rounded_rect(pipe_w, top - 2.0 - z0, 3.0).translate((x, (top - 2.0 + z0) / 2))
    c0 = top - cap_h - flare
    cap = makers.poly([(x - pipe_w / 2 + 1.5, c0 - 1.5), (x - cap_w / 2, c0 + flare), (x - cap_w / 2, top),
                       (x + cap_w / 2, top), (x + cap_w / 2, c0 + flare), (x + pipe_w / 2 - 1.5, c0 - 1.5)])
    cap = cap.offset(-1.5, ROUND).offset(1.5, ROUND)
    return bed_chamfered(pipe, 15.0, 3.5, 3.5) + bed_chamfered(cap, 19.0, 3.5, 3.0)


def tractor_plan():
    hood = makers.rounded_rect(80, 72, 12).translate((-42, 50))       # (a tall bonnet that stands above the frames)
    low = makers.rounded_rect(126, 32, 8).translate((-19, 30))
    body = makers.union(hood, low).offset(-8, ROUND).offset(8, ROUND)
    cushion = makers.rounded_rect(40, 31.7, 6).translate((20, 62.15))
    back = makers.rounded_rect(15, 58, 7).translate((32.5, 75.3))
    seat = makers.union(cushion, back).offset(-5, ROUND).offset(5, ROUND)
    frame = makers.union(makers.rounded_rect(136, 46, 10).translate((12, 35)),
                         makers.rounded_rect(72, 44, 12).translate((-42, 59)),
                         makers.rounded_rect(60, 46, 12).translate((22, 59))).offset(6, ROUND).offset(-6, ROUND)
    # every screw is far enough from its neighbours and from the wheels for a big head (see the room test)
    return {"name": "tractor",
            "blocks": [("Body", body, [(-22.0, 72.0), (10.0, 30.0)]), ("Seat", seat, [(14.0, 66.0)])],
            "extras": {"Body": [exhaust(-56.0, 76.0, 116.0)]},
            "frame": frame, "window": None,
            "wheels": [(-36.0, 27.0, WHEEL_D, WHEEL_W), (66.0, 38.0, 76.0, 24.0)],
            "arm": {"fixed": [], "pivot": (-64.0, 64.0), "front": (-98.0, 26.0)},
            "front": ("scoop", None)}


def drum(gap, d):
    """The steamroller's drum standing on one end: as wide as the space between the arms, two 45 degree grooves round it,
    a rounded top edge and a small foot, and a threaded hole in the middle of each end for the screw that is its axle."""
    width = W_BODY + 2 * T_FRAME - 1.0
    R = d / 2
    body = plate(CS.circle(R, 128), width, soft=3.0)
    for zc in (width * 0.3, width * 0.7):                       # (V grooves: 45 degree flanks, so they print standing)
        ring = makers.poly([(R + 1.0, zc - 3.5), (R - 2.5, zc), (R + 1.0, zc + 3.5)]).revolve(128)
        body = body - ring
    hub = soft_hex(30)                                          # (a shallow soft-hexagon ring on the top end)
    body = body - extrude(hub - soft_hex(24), 1.0, width - 1.0 + 0.01)
    th = thread_hole(13.0, gap)
    body = body - th - th.rotate((180, 0, 0)).translate((0, 0, width))
    return body, width


def scoop(gap, pivot):
    """The tractor's shallow front scoop standing on its floor (side view x and z, width across y): a low lip all round,
    a taller back where the arms hold it, and a thick rib inside each side under the pivot for the threaded hole."""
    width = W_BODY + 2 * T_FRAME - 1.0
    px, pz = pivot
    floor_z = 4.0                                               # (it rides 4 mm above the floor)
    pz -= floor_z
    back = px + 12.0
    side = makers.poly([(back, 0), (back, pz + 12), (px - 10, pz + 14), (px - 24, 16), (back - 54, 13), (back - 56, 0)])
    side = side.offset(-4, ROUND).offset(4, ROUND)
    wall = 4.0
    body = extrude(side, width).rotate((90, 0, 0)).translate((0, width / 2, 0))
    room_cs = makers.rounded_rect(56 - 2 * wall - 2, 100, 6).translate((back - 28 - 1, 5.0 + 50))     # (a 5 mm floor)
    room = extrude(room_cs, width - 2 * wall).rotate((90, 0, 0)).translate((0, width / 2 - wall, 0))
    b = body - room
    rib_cs = makers.union(CS.circle(11, 64).translate((px, pz)), makers.rounded_rect(22, pz, 3).translate((px, pz / 2)))
    for side_y in (1, -1):
        rib = extrude(rib_cs, 12.0).rotate((90, 0, 0)).translate((0, side_y * width / 2 + (0 if side_y > 0 else 12.0), 0))
        b = b + (rib ^ body)
    hole = thread_hole(12.0, gap, through=True)
    peak = extrude(roof_45(gap), 12.0).rotate((90, 0, 0))
    for side_y in (1, -1):
        h = hole.rotate((90 if side_y > 0 else -90, 0, 0)).translate((px, side_y * width / 2, pz))
        b = b - h - peak.translate((px, width / 2 if side_y > 0 else -width / 2 + 12.0, pz))
    return b, width, floor_z


def _rot(deg):
    """The turn that Manifold's rotate((x, y, z)) makes, as a matrix (about x first, then y, then z)."""
    x, y, z = (math.radians(v) for v in deg)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


CREST = 0.075 * 360.0            # the middle of the thread's crest in its cross-section, degrees (the profile is even about it)


def screw_turn(hole_to_world, side, x, y, z):
    """How far to turn a screw round its own axis (degrees) so its thread runs in the hole's thread, like a real screw.
    `hole_to_world` takes a point in the hole's own frame (as thread_hole cuts it) to where it ends up on the vehicle; the
    screw stands at (x, y, z) pointing in across the vehicle from side `side`. Both threads twist the same way, so the
    middle of the hole's crest, seen from the screw, is the same helix shifted round: that shift is the turn."""
    r = THREAD_D / 2
    mark = np.array([r * math.cos(math.radians(CREST)), r * math.sin(math.radians(CREST)), -PITCH / 2])
    rs = _rot((90, 0, 0) if side > 0 else (-90, 0, 0))
    q = rs.T @ (np.asarray(hole_to_world(mark), float) - np.array([x, y, z]))
    hole_phase = math.degrees(math.atan2(q[1], q[0])) - 360.0 * q[2] / PITCH
    screw_phase = CREST - 360.0 * (HEAD_H + NECK_L - 0.01) / PITCH
    return (hole_phase - screw_phase) % 360.0


def built_vehicle(plan, s, gap):
    """Every part of the steamroller or the tractor in its place (for the picture) and as it prints.
    Returns (shown, items, number of screws)."""
    head, hd = s["head"], head_size(s)
    arm = plan["arm"]
    th = thread_hole(11.0, gap)
    blocks = []
    for name, cs, pts in plan["blocks"]:
        solid = plate(cs, W_BODY, soft=3.0)
        for extra in plan.get("extras", {}).get(name, []):      # (things that stand on the block, like the exhaust)
            solid = solid + extra
        for x, z in pts:                                        # (turned, not mirrored: a mirror makes a left-hand thread)
            solid = solid - th.translate((x, z, 0)) - th.rotate((180, 0, 0)).translate((x, z, W_BODY))
        blocks.append((name, solid, pts))
    clamp_pts = [p for _, _, pts in plan["blocks"] for p in pts]
    frame_holes = [(x, z) for x, z, _, _ in plan["wheels"]] + list(arm["fixed"]) + ([arm["pivot"]] if arm["pivot"] else [])

    def side_parts(flip):
        """A side frame and an arm for one side, as they print. The right side's outlines are mirrored, so both print
        with their rounded face up and stand with it facing out; the threads are cut afterwards, never mirrored."""
        fl = (lambda cs: cs.scale((-1.0, 1.0))) if flip else (lambda cs: cs)        # noqa: E731
        at = (lambda x, z: (-x, z)) if flip else (lambda x, z: (x, z))              # noqa: E731
        frame_cs = plan["frame"] - (soft_hex(16).translate(plan["window"]) if plan["window"] else CS())
        for x, z in clamp_pts:
            frame_cs = frame_cs - CS.circle(NECK_D / 2 + 0.4, 64).translate((x, z))
        frame = plate(fl(frame_cs), T_FRAME, soft=1.6)
        for x, z in frame_holes:
            frame = frame - thread_hole(T_FRAME, gap, through=True).translate((*at(x, z), 0))
        back = arm["pivot"] or arm["fixed"][-1]
        arm_cs, dent = arm_shape(back, arm["front"], arm.get("w", 20.0))
        turn = CS.circle(NECK_D / 2 + TURN_GAP, 64)
        arm_cs = arm_cs - turn.translate(arm["front"])
        if arm["pivot"]:
            arm_cs = arm_cs - turn.translate(arm["pivot"])
        clear = CS.circle(NECK_D / 2 + 0.4, 64)
        rings = CS()
        for x, z in arm["fixed"]:
            arm_cs = arm_cs - clear.translate((x, z))
            rings = makers.union(rings, (CS.circle(hd / 2 + 0.6, 96) - clear).translate((x, z)))
        part = plate(fl(arm_cs), T_TURN, soft=1.6)
        if arm["fixed"]:
            rings = rings ^ arm_cs.offset(-2.0, ROUND)          # (on the flat of the arm's top, inside its rounded edge)
            part = part + makers.soft_extrude(fl(rings), BOSS_H + 0.01, T_TURN - 0.01, 0.4)
            dent = dent - makers.union(*[CS.circle(hd / 2 + 2.0, 96).translate(p) for p in arm["fixed"]])
        part = part - extrude(fl(dent), 1.2, T_TURN - 1.2 + 0.01)
        return frame, part

    frames, arms = {}, {}
    for side in (1, -1):
        frames[side], arms[side] = side_parts(side > 0)
    kind, size = plan["front"]
    if kind == "drum":
        front, fw = drum(gap, size)
        fx, fz = arm["front"]
        front_shown = front.rotate((90, 0, 0)).translate((fx, fw / 2, fz))
        front_name, front_slot = "Drum", SLOTS["hubs"]
    else:
        front, fw, floor_z = scoop(gap, arm["front"])
        front_shown = front.translate((0, 0, floor_z))
        front_name, front_slot = "Scoop", SLOTS["body"]
    wheels = {}
    for x, z, d, w in plan["wheels"]:
        if (d, w) not in wheels:
            wheels[(d, w)] = wheel_parts(gap, d, w, hd)
    sc = screw(head, gap, hd)

    def stand(solid, inner, side):
        up = solid.rotate((90, 0, 0))
        if side > 0:
            return up.rotate((0, 0, 180)).translate((0, inner, 0))
        return up.translate((0, -inner, 0))

    fo = W_BODY / 2 + T_FRAME
    shown = []
    for name, solid, _ in blocks:
        slot = SLOTS["handle"] if name == "Seat" else SLOTS["body"]
        shown.append((slot, solid.rotate((90, 0, 0)).translate((0, W_BODY / 2, 0)), name))
    shown.append((front_slot, front_shown, front_name))
    joints = []
    for side in (1, -1):
        shown.append((SLOTS["frames"], stand(frames[side], W_BODY / 2, side), "Side frame"))
        shown.append((SLOTS["arms"], stand(arms[side], fo, side), "Arm"))
        for x, z, d, w in plan["wheels"]:
            wheel, hub = wheels[(d, w)]
            turn = (lambda p: p.rotate((-90, 0, 0))) if side > 0 else (lambda p: p.rotate((90, 0, 0)))  # noqa: E731
            shown.append((SLOTS["screws"], turn(wheel).translate((x, side * (fo + 0.5), z)), "Wheel"))
            shown.append((SLOTS["hubs"], turn(hub).translate((x, side * (fo + 0.5), z)), "Hub"))
        # where each threaded hole's own frame ends up on the vehicle, following the same turns as the parts above
        r90, r180x, r180z = _rot((90, 0, 0)), _rot((180, 0, 0)), _rot((0, 0, 180))
        for name, _, pts in blocks:
            for x, z in pts:
                if side > 0:                                   # (the face that printed on the bed, at +y)
                    h2w = (lambda q, x=x, z=z: r90 @ (q + [x, z, 0]) + [0, W_BODY / 2, 0])
                else:
                    h2w = (lambda q, x=x, z=z: r90 @ (r180x @ q + [x, z, W_BODY]) + [0, W_BODY / 2, 0])
                joints.append((x, z, fo, side, h2w))
        for x, z in frame_holes:
            if side > 0:
                h2w = (lambda q, x=x, z=z: r180z @ (r90 @ (q + [-x, z, 0])) + [0, W_BODY / 2, 0])
            else:
                h2w = (lambda q, x=x, z=z: r90 @ (q + [x, z, 0]) - [0, W_BODY / 2, 0])
            joints.append((x, z, fo + NECK_L, side, h2w))
        fx, fz = arm["front"]
        if kind == "drum":
            if side > 0:
                h2w = (lambda q: r90 @ q + [fx, fw / 2, fz])
            else:
                h2w = (lambda q: r90 @ (r180x @ q + [0, 0, fw]) + [fx, fw / 2, fz])
        else:
            turn_in = _rot((90 if side > 0 else -90, 0, 0))
            h2w = (lambda q, turn_in=turn_in, side=side: turn_in @ q + [fx, side * fw / 2, fz])
        joints.append((fx, fz, fw / 2 + NECK_L, side, h2w))
    for x, z, yf, side, h2w in joints:
        y = side * (yf + HEAD_H)
        a = screw_turn(h2w, side, x, y, z)
        p = sc.rotate((0, 0, a)).rotate((90, 0, 0) if side > 0 else (-90, 0, 0)).translate((x, y, z))
        shown.append((SLOTS["screws"], p, "Screw"))
    n_screws = len(joints)
    items = []
    for name, solid, _ in blocks:
        slot = SLOTS["handle"] if name == "Seat" else SLOTS["body"]
        items.append({"id": name, "solids": [solid], "qty": 1, "colored": [(slot, solid)]})
    items += [{"id": "Side frame (left)", "solids": [frames[-1]], "qty": 1, "colored": [(SLOTS["frames"], frames[-1])]},
              {"id": "Side frame (right)", "solids": [frames[1]], "qty": 1, "colored": [(SLOTS["frames"], frames[1])]},
              {"id": "Arm (left)", "solids": [arms[-1]], "qty": 1, "colored": [(SLOTS["arms"], arms[-1])]},
              {"id": "Arm (right)", "solids": [arms[1]], "qty": 1, "colored": [(SLOTS["arms"], arms[1])]}]
    for (d, w), (wheel, hub) in wheels.items():
        label = "Wheel" if len(wheels) == 1 else ("Big wheel" if d == max(k[0] for k in wheels) else "Small wheel")
        items.append({"id": label, "solids": [wheel + hub], "qty": 2, "colored": [(SLOTS["screws"], wheel), (SLOTS["hubs"], hub)]})
    items.append({"id": front_name, "solids": [front], "qty": 1, "colored": [(front_slot, front)]})
    items.append({"id": "Screw", "solids": [sc], "qty": n_screws + int(s["spares"]), "colored": [(SLOTS["screws"], sc)]})
    return shown, items, n_screws


PLANS = {"steamroller": steamroller_plan, "tractor": tractor_plan}
VEHICLES = {"loader": "Loader (a bucket that lifts)", "steamroller": "Steamroller (a big drum that rolls)",
            "tractor": "Farm tractor (big back wheels and a scoop)"}
WHAT = {   # what it is, what moves, and how to build it, for the notes
    "loader": ("loader", "The wheels turn and the arms lift the bucket, each on its screw.",
               "How to build it: screw both side frames to the body; put a wheel over each frame's axle hole and screw "
               "it on; screw the arms to the tops of the frames' front towers; then screw the bucket between the arms."),
    "steamroller": ("steamroller", "The back wheels turn on their screws and the big drum rolls between the arms.",
                    "How to build it: screw both side frames to the body; put a back wheel over each frame's axle hole and "
                    "screw it on; screw each arm to its frame with two screws (the raised rings face out); then hold the "
                    "drum between the arms' front ends and put a screw through each arm into the drum."),
    "tractor": ("farm tractor", "The wheels turn, and the arms swing to lift the scoop, each on its screw.",
                "How to build it: screw both side frames to the body; screw the seat between the frames behind the "
                "bonnet; put the small wheels on the front axle holes and the big wheels on the back ones; screw the "
                "arms to the frames' front towers; then screw the scoop between the arms."),
}


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def take_apart(s, output, folder=None, bed=None):
    from . import calibrate, checks, project
    made = Made()
    bed = tuple(bed) if bed else (256.0, 256.0, 256.0)
    fit = float(calibrate.current()["fit"])
    gap = max(0.25, fit + 0.15)                                    # thread play a side: your push fit plus a little
    vehicle = s.get("vehicle", "loader")
    if vehicle in PLANS:
        shown, items, n_screws = built_vehicle(PLANS[vehicle](), s, gap)
    else:
        vehicle = "loader"
        shown, items, n_screws = loader(s, gap, made)
    if s["screwdriver"]:
        handle, blade = screwdriver(gap)
        items.append({"id": "Screwdriver", "solids": [handle + blade], "qty": 1,
                      "colored": [(SLOTS["handle"], handle), (SLOTS["screws"], blade)]})
        lay = lambda p: p.rotate((0, 90, 0)).translate((0, -95, 17.0))   # noqa: E731  (shown lying in front)
        shown.append((SLOTS["handle"], lay(handle), "Screwdriver handle"))
        shown.append((SLOTS["screws"], lay(blade), "Screwdriver"))
    plates = project.pack(items, bed)
    made.plates = []
    for k, pl in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
    if len(made.plates) == 1:
        made.plates = None
    made.preview = shown
    made.view = 0.6
    if any(p.get("too_big") for p in plates):
        made.warnings.append(f"Something is bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed.")
    spare = (f", plus {int(s['spares'])} spare" + ("s" if int(s["spares"]) != 1 else "")) if int(s["spares"]) else ""
    made.notes.append(f"A {WHAT[vehicle][0]} that comes apart and builds again with the screwdriver: {n_screws} screws hold it "
                      f"together{spare}. {WHAT[vehicle][1]}")
    made.notes.append("Every part prints flat with no supports, each in one colour (the wheels' hubs are a second colour on "
                      "top). Print the screws standing on their heads with 4 walls and 40% infill or more, so they're strong; "
                      "PETG is tougher than PLA for screws.")
    made.notes.append(f"The threads have {gap:.2f} mm of play a side (from your printer's push fit). If a screw is stiff, run it "
                      "in and out a few times; if it is still stiff, add 0.05 mm on the Fits page and print the screws again.")
    made.notes.append(WHAT[vehicle][2])
    if head_size(s) > checks.SMALL_ACROSS:
        made.notes.append(f"Size check: the screws' big heads ({HEAD_BIG:g} mm) are wider than the small-parts size check "
                          f"({checks.SMALL_ACROSS:g} mm across), so no screw fits inside it. That is a size check only, not a "
                          "safety test. Build it with a grown-up, check the screws now and then, and print a new one if one "
                          "cracks.")
    else:
        made.notes.append("For children 3 and up, with a grown-up: the screws are small enough to fit in a mouth (they fit the "
                          "small-parts size check; the big heads don't). Check the screws now and then and print a new one if "
                          "one cracks.")
    return made


def _join():
    makers.TEMPLATES["take_apart"] = {
        "title": "Take-apart vehicle", "group": GROUP, "outputs": ["3d"], "build": take_apart,
        "about": "A chunky toy loader, steamroller or farm tractor that a child takes apart and builds again with a printed "
                 "screwdriver. One big screw for every join, and the screws are the wheels' axles and the arms' hinges too. "
                 "Every part prints flat, no supports.",
        "fields": [CHOICE("vehicle", "Vehicle", "loader", VEHICLES),
                   CHOICE("head_size", "Screw heads", "big", SIZES),
                   CHOICE("head", "Head shape", "round", HEADS),
                   CHECK("screwdriver", "A screwdriver", True),
                   F("spares", "Spare screws", "number", 2, min=0, max=6, step=1)]}


_join()
