"""The maker library: flexi creatures, trinket dishes and potion bottles.

- Flexi creature: a snake, fish, dragon or caterpillar whose body segments are joined by pins that print already in
  place, so it wiggles straight off the printer (the same joint as the flexi name).
- Trinket dish: a little dish in a shape, with a soft rounded inside and a name in the middle.
- Potion bottle: a bottle with a stopper that fits, and a name tag on a string. Shapes print without supports.

Every gap comes from your printer's calibrated gaps and never grows with the size.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, extrude, poly, rounded_rect, size_of, union, when

GAMES = "Games and puzzles"
GIFTS = "Ornaments, tags and gifts"
M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round


def hinge_gap():
    from . import calibrate
    return float(calibrate.current().get("hinge", 0.25)) + 0.1


def fit_gap(extra=0.0):
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15)) + extra


# ----------------------------------------------------------------------------
# Flexi creature
# ----------------------------------------------------------------------------
def pin_joined(shapes, T, g):
    """Flat shapes in a row along x (each centred on y = 0, with a little room between them), made into solids joined
    by print-in-place pins: each left piece has a tongue on the bed with a pin; each right piece has a tongue on top
    with a hole round the pin. Returns the solids and the joint circles (keep decorations clear of them)."""
    solids = [extrude(sh, T) for sh in shapes]
    joints = []
    for i in range(len(shapes) - 1):
        a, b = shapes[i], shapes[i + 1]
        ha = makers.size_of(a)[1]
        hb = makers.size_of(b)[1]
        la, lb = makers.size_of(a)[0], makers.size_of(b)[0]
        space = b.bounds()[0] - a.bounds()[2]
        # the joint is sized to its pieces, small enough that the joints at the two ends of a short piece stay apart
        rt = max(2.6, min(min(ha, hb) * 0.24, 6.0, (min(la, lb) + space) / 3.4))
        rp, rh, cap = rt * 0.42, rt * 0.62, max(1.0, T * 0.18)
        h1 = (T - cap) * 0.42
        cx = (a.bounds()[2] + b.bounds()[0]) / 2
        R = CS.circle(rt, 48).translate((cx, 0))
        Rg = R.offset(g, ROUND)
        reach = min(rt * 1.2, min(la, lb) * 0.25)              # how far the tongue's bar runs into its piece
        xa = a.bounds()[2] - reach
        xb = b.bounds()[0] + reach
        bar_a = CS.square((cx - xa, rt * 1.4)).translate((xa, -rt * 0.7))
        bar_b = CS.square((xb - cx, rt * 1.4)).translate((cx, -rt * 0.7))
        A = solids[i] - extrude(Rg, T - h1 + 1, h1)
        A = A + extrude(union(R, bar_a ^ a.offset(rt, ROUND)), h1) + M.cylinder(T, rp, rp, 32).translate((cx, 0, 0)) + \
            M.cylinder(cap, rh, rh, 32).translate((cx, 0, T - cap))
        B = solids[i + 1] - extrude(Rg, h1 + g, -0.01) - M.cylinder(T + 2, rp + g, rp + g, 32).translate((cx, 0, -1)) - \
            M.cylinder(cap + g + 1, rh + g, rh + g, 32).translate((cx, 0, T - cap - g))
        tongue = extrude(union(R, bar_b ^ b.offset(rt, ROUND)), (T - cap - g) - (h1 + g), h1 + g) - \
            M.cylinder(T + 2, rp + g, rp + g, 32).translate((cx, 0, -1))
        solids[i], solids[i + 1] = A, B + tongue
        joints.append(CS.circle(rh + g + 0.8, 48).translate((cx, 0)))
    return solids, joints


def _segment(kind, w, h):
    """One body segment, w long and h wide, centred on the origin."""
    if kind == "round":
        return makers.oval(w, h)
    if kind == "diamond":
        return poly([(-w / 2, 0), (0, h / 2), (w / 2, 0), (0, -h / 2)]).offset(-min(w, h) * 0.12, ROUND).offset(min(w, h) * 0.12, ROUND)
    return makers.rounded_rect(w, h, min(w, h) * 0.45)


CREATURES = {"snake": "Snake", "fish": "Fish", "dragon": "Dragon", "caterpillar": "Caterpillar"}


def creature_parts(kind, length, width, segs):
    """The creature's head, body segments and tail as flat shapes along x (head on the right), with the eyes, and any
    decorations fixed to a segment (legs, fins, spikes). Each body piece is centred on y = 0."""
    width = width * {"fish": 1.7, "dragon": 1.15, "caterpillar": 1.0, "snake": 1.0}[kind]      # each creature's own build
    space = max(3.5, width * 0.12)
    if kind == "caterpillar":
        sizes = [1.0] * segs
    elif kind == "fish":
        sizes = [max(0.35, 1.0 - 0.55 * (i / max(segs - 1, 1)) ** 1.2) for i in range(segs)][::-1]
    else:
        sizes = [max(0.32, 1.0 - 0.68 * (i / max(segs - 1, 1))) for i in range(segs)][::-1]
    # lengths: the head and body share the length
    head_len = width * (1.2 if kind != "fish" else 1.5)
    seg_len = max(width * 0.45, (length - head_len - (segs + 1) * space) / (segs + 0.6))
    pieces, extras, x = [], [], 0.0
    # the tail end first (left)
    tail_w = seg_len * 1.1
    if kind == "fish":
        tail = poly([(-tail_w, width * 0.55), (0, 0.0), (-tail_w, -width * 0.55)]).offset(-2, ROUND).offset(2, ROUND)
        tail = union(tail, makers.oval(tail_w * 0.7, width * 0.4).translate((-tail_w * 0.15, 0)))
    elif kind == "caterpillar":
        tail = makers.oval(seg_len, width * 0.9)
    else:
        tail = poly([(-tail_w, 0), (0, width * sizes[0] * 0.42), (0, -width * sizes[0] * 0.42)]).offset(-1.2, ROUND).offset(1.2, ROUND)
        tail = union(tail, makers.oval(seg_len * 0.7, width * sizes[0] * 0.8).translate((-seg_len * 0.1, 0)))
    tb = tail.bounds()
    pieces.append(tail.translate((x - tb[0], 0)))
    x = pieces[-1].bounds()[2] + space
    shape_kind = {"snake": "diamond", "fish": "round", "dragon": "rounded", "caterpillar": "round"}[kind]
    for i, k in enumerate(sizes):
        seg = _segment(shape_kind, seg_len, width * k)
        b = seg.bounds()
        seg = seg.translate((x - b[0], 0))
        mid = (seg.bounds()[0] + seg.bounds()[2]) / 2
        if kind == "dragon" and i in (1, len(sizes) - 2):
            for sy in (1, -1):                                   # legs with little feet
                leg = makers.rounded_rect(seg_len * 0.28, width * k * 0.5, 1.5).translate((mid, sy * width * k * 0.55))
                foot = makers.oval(seg_len * 0.5, width * 0.16).translate((mid + seg_len * 0.12, sy * width * k * 0.78))
                seg = union(seg, leg, foot)
        if kind == "caterpillar":
            for sy in (1, -1):
                seg = union(seg, makers.rounded_rect(seg_len * 0.22, width * 0.28, 1.2).translate((mid, sy * width * 0.5)))
        if kind == "fish" and i == len(sizes) // 2:
            for sy in (1, -1):
                seg = union(seg, poly([(mid - seg_len * 0.4, sy * width * k * 0.4), (mid + seg_len * 0.2, sy * width * k * 0.4),
                                       (mid - seg_len * 0.35, sy * width * k * 0.78)]).offset(-0.8, ROUND).offset(0.8, ROUND))
        if kind == "dragon":
            spike = poly([(mid - seg_len * 0.22, 0), (mid + seg_len * 0.22, 0), (mid, width * k * 0.32)])
            extras.append((len(pieces), spike.translate((0, -width * k * 0.16))))     # a ridge of spikes along the back
        pieces.append(seg)
        x = seg.bounds()[2] + space
    # the head (right)
    head = _head_shape(kind, width, head_len)
    hb = head.bounds()
    head = head.translate((x - hb[0], 0))
    pieces.append(head)
    return pieces, extras, _eyes(kind, head, width)


def _head_shape(kind, width, head_len):
    """Articulator's own simple head for each creature, seen from above, nose to the right (not yet placed)."""
    if kind == "fish":
        head = makers.oval(head_len, width * 1.05)
        head = union(head, makers.oval(head_len * 0.45, width * 0.62).translate((head_len * 0.33, 0)))
    elif kind == "snake":
        head = union(makers.oval(head_len, width * 0.95), makers.oval(head_len * 0.6, width * 0.62).translate((head_len * 0.3, 0)))
    elif kind == "dragon":
        head = union(makers.rounded_rect(head_len, width * 0.9, width * 0.35),
                     makers.rounded_rect(head_len * 0.65, width * 0.6, width * 0.25).translate((head_len * 0.4, 0)))
        for sy in (1, -1):                                       # two horns, swept back
            head = union(head, poly([(-head_len * 0.15, sy * width * 0.3), (head_len * 0.15, sy * width * 0.3),
                                     (-head_len * 0.45, sy * width * 0.62)]).offset(-0.8, ROUND).offset(0.8, ROUND))
    else:
        head = makers.circle(width * 1.1)
        for sy in (1, -1):                                       # antennae
            head = union(head, makers.rounded_rect(width * 0.12, width * 0.5, 1.0).rotate(-sy * 30).translate((width * 0.12, sy * width * 0.62)),
                         makers.circle(width * 0.2).translate((width * 0.25, sy * width * 0.85)))
    return head


def _eyes(kind, head, width):
    """The two eyes on a placed head."""
    hb = head.bounds()
    eye_x = hb[0] + (hb[2] - hb[0]) * (0.62 if kind != "caterpillar" else 0.6)
    eye_r = width * 0.09
    return union(*[makers.circle(2 * eye_r).translate((eye_x, sy * width * 0.22)) for sy in (1, -1)])


def _key_loop(head):
    """A keyring loop (a round tab with a 5.5 mm hole) at the very front of a head outline. Returns (tab, hole)."""
    hb = head.bounds()
    ro, ri = 5.5, 2.75
    c = (hb[2] + ro - 2.2, (hb[1] + hb[3]) / 2)
    tab = union(CS.circle(ro, 64).translate(c),
                CS.batch_hull([CS.circle(ro * 0.8, 48).translate(c), CS.circle(ro * 0.8, 48).translate((c[0] - ro, c[1]))]))
    return tab, CS.circle(ri, 48).translate(c)


# ----------------------------------------------------------------------------
# Flexi creature with themed links (Reel 43): every link is shaped like the theme (a leaf, a scale, a feather...) and
# nests in the one behind it. Each link's back end is a big round end centred on its pin, and it sits in a curved notch at
# the front of the link behind, so the two turn round the pin without rubbing and only a thin curved seam shows.
# The joint is the "pin in a hood" of app/flexi.py made longer: the round end keeps the pin under a roof, and the link
# behind slides a flat tongue in under it on the bed. The hood's ceiling rises at 45 degrees from its walls (an "attic"),
# so the flat part of the roof never spans more than about 10 mm and it all prints with no supports.
# ----------------------------------------------------------------------------
LINKS = {"plain": "Plain pieces", "scales": "Scales (a dragon)", "leaves": "Leaves (a caterpillar)",
         "bands": "Stripes (a snake)", "feathers": "Feathers (a bird or phoenix)", "bones": "Bones (a skeleton)"}
HEADS = {"shapes": "Articulator's simple head", "model": "Your own head model (from your library, Tripo or Meshy)"}
HEAD_POSES = {"face_up": "Standing up, facing the front (it is laid on its back, face up)",
              "flat_right": "Already lying flat, nose to the right", "flat_left": "Already lying flat, nose to the left"}
LINK_GAP = 0.6           # the curved seam between two links (straight up and down, so it prints clean)
LINK_SWING = 20.0        # how far each joint bends each way, degrees
RELIEF = 0.8             # how far a pattern stands up on top of a link
SWEEP_MORE = 3.0         # the links are kept clear a few degrees past where the joint stops


def link_joint(T, g):
    """The joint's sizes for links T mm thick with a g mm gap: the same at every link and never scaled with the toy."""
    from . import flexi
    d = flexi.sizes(11.0, T, g, LINK_GAP, LINK_SWING)
    return flexi.sizes(11.0, T, g, LINK_GAP, LINK_SWING, narrow=2 * d["hood_r"])


def link_cutters(d, rho, T):
    """The joint's solids in its own frame (origin on the bed under the pin, x towards the link behind, z up), for a round
    end `rho` mm across: hood (cut from the link in front, under its roof), tongue (added to the link behind), pin (added
    to the link in front, standing on the bed and joined to the roof)."""
    from . import flexi
    t, rg, g, gap, S = d["tongue"], d["roof_gap"], d["clearance"], d["gap"], d["swing"]
    pr, fl, g2, eye_r, neck = d["pin_r"], d["flare"], d["eye_gap"], d["eye_r"], d["neck"]
    reach = rho + gap + 2.0 + gap                            # the tongue reaches 2 mm into the link behind
    out = reach + 1.0
    z0 = t + rg
    c = max(0.0, T - flexi.ROOF_MM - z0)                     # how high the attic rises over the tongue
    strip = CS.square((out, 2 * (neck + g))).translate((0.0, -(neck + g)))
    turns = np.linspace(-S, S, max(3, int(math.ceil(S / 2.5)) * 2 + 1))
    room = CS.circle(eye_r + g, 48)
    for t0, t1 in zip(turns[:-1], turns[1:]):               # the tongue's neck swept from one side to the other
        room = room + CS.batch_hull([strip.rotate(float(t0)), strip.rotate(float(t1))])
    hood = room.extrude(z0 + 1.0).translate((0.0, 0.0, -1.0))
    if c > 0.3:
        lid = room.hull()
        hood = hood + M.batch_hull([extrude(lid, 0.01, z0 - 0.01), extrude(lid.offset(-0.9 * c, ROUND), 0.01, z0 + c - 0.01)])
    tongue = (CS.circle(eye_r, 48) + CS.square((reach, 2 * neck)).translate((0.0, -neck))).extrude(t)
    eye = M.cylinder(fl + 1.0, pr + fl + 1.0 + g2, pr + g2, 48).translate((0.0, 0.0, -1.0)) + \
        M.cylinder(t + 1.0 - fl + 0.01, pr + g2, pr + g2, 48).translate((0.0, 0.0, fl - 0.01))
    top = z0 + c + 0.8
    pin = M.cylinder(fl, pr + fl, pr, 48) + M.cylinder(top - fl + 0.01, pr, pr, 48).translate((0.0, 0.0, fl - 0.01))
    return {"hood": hood, "tongue": tongue - eye, "pin": pin, "attic": c, "reach": reach}


def _turn(cs, P, deg):
    return cs.translate((-P[0], -P[1])).rotate(deg).translate(P)


def _strip(pts, w):
    """A strip `w` wide along a line of points (rounded ends)."""
    return union(*[CS.batch_hull([CS.circle(w / 2, 16).translate(a), CS.circle(w / 2, 16).translate(b)])
                   for a, b in zip(pts[:-1], pts[1:])])


def _link_outline(theme, x0, x1, w, rho, tip=False):
    """A link's outline from x0 (the middle of its round back end, or the tail's tip) to x1 (its front), w wide, with a
    round back end `rho` across. tip: the tail's last link, which ends in a point instead of a round end."""
    L = x1 - x0
    back = CS.circle(1.8, 32).translate((x0 + 1.8, 0)) if tip else CS.circle(rho, 96).translate((x0, 0))
    if theme == "bands":                                     # a smooth pebble
        r = max(min(w / 2, L * 0.5), 2.0)
        return CS.batch_hull([back, CS.circle(r, 96).translate((max(x1 - r, x0), 0))])
    if theme == "bones":                                     # a vertebra: a round middle with a rib out to each side, a knob on each
        r = 5.0 if tip else rho * 0.85
        body = CS.batch_hull([back, CS.circle(r, 64).translate((max(x1 - r, x0 + 0.1), 0))])
        xm = x1 - r * 1.6 if tip else x0 + rho * 0.9         # the ribs stand in front of the round end, angled back
        span = max(w / 2 - 3.0, (r if tip else rho) + 4.5)
        for sy in (1, -1):
            end = (xm - 3.5, sy * span)
            body = union(body, _strip([(xm, 0.0), end], 4.4), CS.circle(3.2, 32).translate(end))
        return body
    a, b = {"leaves": (0.42, 0.5), "scales": (0.32, 0.5), "feathers": (0.5, 0.42)}.get(theme, (0.42, 0.5))
    if tip:                                                  # the tail's tip: a long taper to a point
        a, b = L * 0.3, 0.46
    a = max(L * a if not tip else a, 2.0)
    shape = CS.batch_hull([back, CS.circle(1.0, 96).scale((a, w * b)).translate((x1 - a, 0))])
    if theme == "feathers":                                  # two little splits in the vane, angled back like a real feather
        for sy, at in ((1, 0.3), (-1, 0.5)):
            xs = x0 + L * at
            shape = shape - poly([(xs, sy * w * 0.6), (xs + 2.2, sy * w * 0.6), (xs - w * 0.25, sy * w * 0.3)])
    return shape


def _link_pattern(theme, outline, x0, x1, w, rho):
    """The raised pattern on top of a link (from its back x0 to its front x1), kept inside its rounded top edge."""
    inside = outline.offset(-1.4, ROUND)
    b = outline.bounds()
    xa, xb = b[0], b[2]
    L = xb - xa
    if theme == "leaves":                                    # a midrib down the middle, and veins angled back to the tip
        lines = [_strip([(xa, 0.0), (xb, 0.0)], 2.0)]
        for k in range(4):
            xm = xa + L * (0.3 + 0.19 * k)
            for sy in (1, -1):
                lines.append(_strip([(xm, 0.0), (xm - w * 0.28, sy * w * 0.42)], 1.4))
        return union(*lines) ^ inside
    if theme == "feathers":                                  # the shaft, and fine barbs swept back
        lines = [_strip([(xa, 0.0), (xb, 0.0)], 1.8)]
        xm = xa + 2.0
        while xm < xb + w * 0.5:
            for sy in (1, -1):
                lines.append(_strip([(xm, 0.0), (xm - w * 0.45, sy * w * 0.6)], 1.0))
            xm += 2.6
        return union(*lines) ^ inside
    if theme == "scales":                                    # rows of little scales, each overlapping the one behind it
        rs = float(np.clip(w / 6.5, 2.6, 4.2))
        rows, x, k = [], xb + rs, 0
        while x > xa - rs:
            ys = np.arange(-w / 2 - 2 * rs, w / 2 + 2 * rs, 1.9 * rs) + (0.95 * rs if k % 2 else 0.0)
            rows.append(union(*[CS.circle(rs, 40).translate((x, float(y))) for y in ys]))
            x -= 1.15 * rs
            k += 1
        shown = [rows[0]] + [rows[i] - rows[i - 1] for i in range(1, len(rows))]          # the row in front sits on top
        bits = union(*[q.offset(-0.4, ROUND) for sh in shown for q in sh.decompose()])
        return bits ^ inside.offset(-0.2, ROUND)
    if theme == "bands":                                     # one band swept across the pebble at 25 degrees, in its own colour
        xm, k = (xa + xb) / 2 - L * 0.06, math.tan(math.radians(25))
        ys = np.linspace(-w, w, 33)
        wave = lambda y: k * y + 0.8 * math.sin(y / w * math.pi * 2.0)  # noqa: E731
        return poly([(xm + 1.8 + wave(y), y) for y in ys] + [(xm - 1.8 + wave(y), y) for y in ys[::-1]]) ^ inside
    if theme == "bones":                                     # a ridge down the middle (the spine's knobbly top)
        return makers.oval(max(rho * 1.3, 4.0), 3.4).translate((x0, 0)) ^ inside
    return CS()


def _model_head(s, folder, Wh):
    """Your own head model, laid flat and sized to the creature, its back shaved flat on the bed, nose to the right."""
    from . import finishing, models, repair
    solid = models.load(s["head_model"], folder)
    if s["head_pose"] == "face_up":                      # standing up facing the front: lay it on its back, the top of the head forward
        solid = solid.rotate((-90, 0, 0)).rotate((0, 0, -90))
    elif s["head_pose"] == "flat_left":
        solid = solid.rotate((0, 0, 180))
    b = solid.bounding_box()
    k = Wh / max(b[4] - b[1], 1e-6)
    solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    solid = solid.translate((-b[0], -(b[1] + b[4]) / 2, -b[2]))
    shave, _, _ = repair.feet_shave(solid, 0.0)
    return finishing.floored(solid, float(np.clip(shave, 0.6, (b[5] - b[2]) * 0.3)))


def themed_layout(s):
    """Where every link goes: the joint's sizes, the pins along x, each link's width and round end. A dict."""
    kind, T = s["creature"], float(s["thick"])
    g = hinge_gap()
    d = link_joint(T, g)
    R, gap = d["hood_r"], LINK_GAP
    eh = d["eye_r"] + g                                      # the hood's round room round the pin
    W = s["width"] * {"fish": 1.7, "dragon": 1.15, "caterpillar": 1.0, "snake": 1.0}[kind]
    segs = int(s["segments"])
    head_len = W * (1.5 if (kind == "fish" or s["head"] == "model") else 1.2)
    pitch = (float(s["length"]) - head_len - R) / (segs + 1.15)
    p_min = R + gap + eh + 1.2                               # a round end, the seam and the hood behind it, in every link
    longer = pitch < p_min
    pitch = max(pitch, p_min)
    if kind == "caterpillar":
        sizes = [1.0] * segs
    elif kind == "fish":
        sizes = [max(0.35, 1.0 - 0.55 * (i / max(segs - 1, 1)) ** 1.2) for i in range(segs)][::-1]
    else:
        sizes = [max(0.32, 1.0 - 0.68 * (i / max(segs - 1, 1))) for i in range(segs)][::-1]
    w_min = 2 * R + 5.0
    widths = [max(W * 0.8, w_min)] + [max(W * k, w_min) for k in sizes]       # the tail's tip, then each body link
    biggest = pitch - gap - eh - 1.2                         # the round end may not reach the hood of the link behind
    if s["links"] in ("leaves", "bands"):                    # round leaves and pebbles: no wider than their round end allows
        widths = [min(w, 2 * max(R, biggest) + 1.0) for w in widths]
    rhos = [0.0] + [float(np.clip(w / 2, R, max(R, biggest))) for w in widths[1:]]
    rho_head = float(np.clip(W * 0.45, R, max(R, biggest)))
    pins = [pitch * 1.15 + rhos[1] + j * pitch for j in range(segs + 1)]     # pin j joins link j to link j + 1
    return dict(d=d, g=g, R=R, gap=gap, W=W, segs=segs, head_len=head_len, pitch=pitch, longer=longer, widths=widths,
                rhos=rhos + [rho_head], pins=pins, w_min=w_min, T=T)


def themed_creature(s, folder=None):
    """The flexi creature built from themed links (see above). Returns a Made."""
    made = Made()
    kind, theme = s["creature"], s["links"]
    lay = themed_layout(s)
    d, g, gap, W, segs, T = lay["d"], lay["g"], lay["gap"], lay["W"], lay["segs"], lay["T"]
    pins, rhos, widths = lay["pins"], lay["rhos"], lay["widths"]
    fronts = [rhos[j + 1] * 0.55 for j in range(segs + 1)]   # how far a link's front reaches past its pin, round the next one
    outlines = [_link_outline(theme, 0.0, pins[0] + fronts[0], widths[0], 0.0, tip=True)]
    starts = [0.0]
    for i in range(1, segs + 1):
        outlines.append(_link_outline(theme, pins[i - 1], pins[i] + fronts[i], widths[i], rhos[i]))
        starts.append(pins[i - 1])
    # the head: its back is a round end on the last pin, like every link
    P, rh = (pins[-1], 0.0), rhos[-1]
    end = CS.circle(rh, 96).translate(P)
    neck = CS.batch_hull([end, CS.circle(rh * 0.9, 64).translate((P[0] + rh * 0.8, 0))])
    behind = CS.square((600.0, 600.0)).translate((P[0] - 600.0, -300.0)) - end      # where the link behind it lives
    head_solid, eyes, tab = None, None, None
    if s["head"] == "model":
        try:
            hm = _model_head(s, folder, max(W * 1.35, 2 * rh + 6)).translate((P[0] - rh * 0.3, 0, 0))
        except Exception as e:                               # noqa: BLE001 - a model that can't be used is said plainly
            made.warnings.append(str(e))
            return made
        head_solid = hm - extrude(behind, 500, -1)
        head_out = union(head_solid.project(), neck)
        made.notes.append("Your head model is laid flat on its back, sized to the body and joined on with the same joint. "
                          "Your model file isn't changed.")
    else:
        hs = _head_shape(kind, W, lay["head_len"])
        hb = hs.bounds()
        hs = hs.translate((P[0] - rh * 0.4 - hb[0], 0))
        head_out = union(hs - behind, neck)
        eyes = _eyes(kind, hs, W)
    if s["keyring"]:
        tab, hole = _key_loop(head_solid.slice(0.3) if head_solid is not None else head_out)
        tab = tab - hole
        if head_solid is None:
            head_out = union(head_out, tab) - hole
    outlines.append(head_out)
    # each link makes way for the one in front of it at every angle the joint turns to (its round end needs nothing)
    most = d["swing"] + SWEEP_MORE
    turns = np.linspace(-most, most, int(math.ceil(2 * most / 2.0)) + 1)
    for j in range(segs + 1):
        P = (pins[j], 0.0)
        sweep = union(*[_turn(outlines[j + 1], P, float(t)) for t in turns]).offset(gap, ROUND)
        o = (outlines[j] - sweep).offset(-0.5, ROUND).offset(0.5, ROUND)
        outlines[j] = max(o.decompose(), key=lambda q: q.area())
    # the solids: soft rounded tops and the pattern on top
    solids, extras = [], []
    for i, o in enumerate(outlines[:-1]):
        sol = makers.soft_extrude(o, T)
        pat = _link_pattern(theme, o, starts[i], pins[i], widths[i], rhos[i])
        if not pat.is_empty():
            if theme == "bands":
                pat = max(pat.decompose(), key=lambda q: q.area())
                extras.append((i, makers.soft_extrude(pat, RELIEF, T, soft=0.4)))
            else:
                sol = sol + makers.soft_extrude(pat, RELIEF + 0.01, T - 0.01, soft=0.4)
        solids.append(sol)
    if head_solid is not None:
        head = head_solid + makers.soft_extrude(neck, T)
        if tab is not None:
            head = head + extrude(tab, min(T, 5.0))
    else:
        head = makers.soft_extrude(head_out, T)
    solids.append(head)
    # the joints: every tongue first, then every hood (so a tongue never fills the hood of the joint behind it)
    from . import flexi
    cuts = []
    for j in range(segs + 1):
        cut = link_cutters(d, rhos[j + 1], T)
        mat = flexi._local(np.array([pins[j], 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
        cuts.append((cut, mat))
        shadow = extrude(union(outlines[j], CS.circle(rhos[j + 1] + gap + 0.05, 96).translate((pins[j], 0))), T + 2, -1)
        solids[j] = solids[j] + (cut["tongue"].transform(mat) ^ shadow)
    for j, (cut, mat) in enumerate(cuts):
        solids[j + 1] = solids[j + 1] - cut["hood"].transform(mat) + cut["pin"].transform(mat)
    if eyes is not None:                                     # the eyes are set into the head in another colour
        solids[-1] = solids[-1] - extrude(eyes, 0.8, T - 0.8)
    names = ["tail"] + [f"segment {i}" for i in range(1, segs + 1)] + ["head"]
    for i, sol in enumerate(solids):
        slot = s["slot"] if (i % 2 == 0 or not s["stripes"]) else s["slot2"]
        made.add(slot, sol, names[i])
    for i, band in extras:
        made.add(s["band_slot"], band, f"band on {names[i]}")
    if eyes is not None:
        made.add(s["eye_slot"], extrude(eyes, 0.8, T - 0.8), "eyes")
    total = max(sol.bounding_box()[3] for sol in solids) - min(sol.bounding_box()[0] for sol in solids)
    made.notes.append(f"{len(solids)} {LINKS[theme].split(' (')[0].lower()} links that print already joined, lying flat, with no "
                      f"supports: each one's round back end sits in a curved notch in the one behind and turns on a pin under a "
                      f"little roof ({g:.2f} mm gap; it bends about {d['swing']:.0f} degrees at every link). When it's cool, "
                      "wiggle each link to free it.")
    if lay["longer"]:
        made.notes.append(f"Each link needs room for its joint, so it came out {total:.0f} mm long. For a shorter one, use fewer body pieces.")
    if theme in ("leaves", "bands") and max(lay["widths"]) < lay["W"] * 0.85:
        made.notes.append("Round links get fatter with fewer body pieces: try 6 for plump round leaves or pebbles.")
    if s["width"] * {"fish": 1.7, "dragon": 1.15}.get(kind, 1.0) < lay["w_min"] - 0.1:
        made.notes.append(f"The links are at least {lay['w_min']:.0f} mm wide so the joint fits inside them.")
    if theme == "bands":
        made.notes.append("The wavy band on each link is its own colour: change filament for the top layers, or print it all in one colour.")
    if s["keyring"]:
        made.notes.append("The loop at the nose takes a split keyring (5.5 mm hole).")
    made.view = "top"
    return made


def flexi_creature(s, output, folder=None, bed=None):
    made = Made()
    if s.get("from") == "model":                             # your own critter from a picture: Articulator adds the joints
        from . import finishing
        try:
            pieces, notes = finishing.flexi_from_model(s["model"], folder, float(s["length"]), int(s["joints"]))
        except Exception as e:                               # noqa: BLE001 - a model that can't be used is said plainly
            made.warnings.append(str(e))
            return made
        for k, p in enumerate(pieces):
            made.add(s["slot2"] if (s["stripes"] and k % 2) else s["slot"], p, f"piece {k + 1}")
        made.notes += notes
        made.notes.append("Your model file isn't changed. The flexi joints are the same as in Make my model move.")
        made.view = "top"
        return made
    if s.get("links", "plain") != "plain":
        return themed_creature(s, folder)
    g = hinge_gap()
    T = s["thick"]
    pieces, extras, eyes = creature_parts(s["creature"], s["length"], s["width"], int(s["segments"]))
    if s.get("keyring"):
        tab, hole = _key_loop(pieces[-1])
        pieces[-1] = union(pieces[-1], tab) - hole
    solids, joints = pin_joined(pieces, T, g)
    clear = union(*joints)
    for k, piece_index_and_shape in enumerate(extras):
        i, deco = piece_index_and_shape
        deco = deco - clear.offset(0.5)
        solids[i] = solids[i] + extrude(deco, 1.0, T)       # spikes stand up on top of their segment
    # the eyes are set into the head in another colour
    eyes = eyes - clear.offset(0.5)
    solids[-1] = solids[-1] - extrude(eyes, 0.8, T - 0.8)
    for i, sol in enumerate(solids):
        slot = s["slot"] if (i % 2 == 0 or not s["stripes"]) else s["slot2"]
        made.add(slot, sol, "head" if i == len(solids) - 1 else ("tail" if i == 0 else f"segment {i}"))
    made.add(s["eye_slot"], extrude(eyes, 0.8, T - 0.8), "eyes")
    made.notes.append(f"{len(solids)} pieces joined by pins that print already in place ({g:.2f} mm gap). When it's cool, "
                      "wiggle each joint to free it.")
    if s.get("keyring"):
        made.notes.append("The loop at the nose takes a split keyring (5.5 mm hole).")
    return made


# ----------------------------------------------------------------------------
# Trinket dish
# ----------------------------------------------------------------------------
DISH_SHAPES = {"heart": "Heart", "circle": "Circle", "star": "Star", "scalloped": "Scalloped circle", "flower": "Flower",
               "oval": "Oval", "wine": "Wine glass", "cocktail": "Cocktail glass", "mug": "Mug", "name": "The name's outline"}


def glass_outline(kind, S):
    """A glass or mug seen from the side, about S tall, with soft corners: for glass-shaped trays."""
    soft = lambda cs, r: cs.offset(-r, ROUND).offset(r, ROUND, circular_segments=32)            # noqa: E731
    if kind == "mug":
        body = makers.rounded_rect(S * 0.6, S * 0.7, S * 0.08)
        handle = makers.oval(S * 0.36, S * 0.42) - makers.oval(S * 0.18, S * 0.24)
        return union(body, handle.translate((S * 0.32, 0)))
    stem = CS.square((S * 0.11, S * 0.5)).translate((-S * 0.055, -S * 0.42))
    foot = makers.oval(S * 0.5, S * 0.12).translate((0, -S * 0.44))
    if kind == "wine":
        bowl = CS.circle(S * 0.27, 96).scale((1.0, 1.15)).translate((0, S * 0.12)) ^ CS.square((S, S * 0.4)).translate((-S / 2, -S * 0.2))
        bowl = union(bowl, CS.square((S * 0.48, S * 0.06)).translate((-S * 0.24, S * 0.14)) ^ CS.circle(S * 0.27, 96).scale((1.0, 1.15)).translate((0, S * 0.12)))
    else:
        bowl = makers.poly([(-S * 0.42, S * 0.46), (S * 0.42, S * 0.46), (0, -S * 0.02)])
    return soft(union(bowl, stem, foot), S * 0.015)


def dish_outline(s):
    size = s["size"]
    k = s["shape"]
    if k == "heart":
        return makers.heart(size, size * 0.9)
    if k == "star":
        return makers.star(size, size, 5, 0.55).offset(-size * 0.04, ROUND).offset(size * 0.04, ROUND)
    if k == "scalloped":
        return makers.scalloped(size, size)
    if k == "flower":
        petals = [makers.circle(size * 0.42).translate((size * 0.29 * math.cos(a), size * 0.29 * math.sin(a)))
                  for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        return union(makers.circle(size * 0.6), *petals)
    if k == "oval":
        return makers.oval(size, size * 0.7)
    if k in ("wine", "cocktail", "mug"):
        return glass_outline(k, size)
    if k == "name":
        text = makers.stacked(s["text"] or "Mia", s["font"], size * 0.45, 2.0)
        return makers.blob(makers.bolder(text, 1.0), size * 0.12)
    return makers.circle(size)


def trinket_dish(s, output):
    made = Made()
    outer = makers.centred(dish_outline(s))
    wall, H, floor = s["wall"], s["height"], 2.0
    soft = min(s["soft"], H - floor - 0.5)
    sol = extrude(outer, H)
    # the inside: a soft rounded corner where the floor meets the wall, built up in thin slices
    inside = outer.offset(-wall, ROUND)
    if inside.is_empty():
        made.warnings.append("That's too small for its wall. Make it bigger or the wall thinner.")
        return made
    # (the hollow is a block with its top edge rounded over, turned upside down: one smooth curve, no steps)
    hollow = makers.soft_extrude(inside, H - floor + 1, 0.0, soft, steps=max(7, int(soft * 3)), finish=False)
    sol = sol - hollow.mirror((0, 0, 1)).translate((0, 0, H + 1))
    # a rounded top edge
    sol = makers.round_top_auto(sol, 0.8)
    made.add(s["slot"], sol, "dish")
    if s["text"].strip():
        from .gifts import fit_inside, line_count
        room = inside.offset(-soft - 2, ROUND)
        if not room.is_empty():
            b = room.bounds()
            words = fit_inside(makers.stacked(s["text"], s["font"], 20, 2.4), room, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]),
                               1.0, s["letter_mm"], line_count(s["text"]))
            if not words.is_empty():
                made.add(s["text_slot"], extrude(words, 0.6, floor), "name")
    made.notes.append("Prints the right way up with no supports. A dish for rings, keys or sweets in wrappers; "
                      "3D prints aren't for food straight on them.")
    return made


# ----------------------------------------------------------------------------
# Potion bottle
# ----------------------------------------------------------------------------
BOTTLES = {"round": "Round flask", "vial": "Tall vial", "cone": "Cone flask", "bulb": "Bulb bottle"}


def bottle_profile(kind, H, D, neck_d, wall):
    """The bottle's outside as (radius, height) points from the base up to the top of the neck, every slope no flatter
    than 45 degrees so it prints without supports."""
    R = D / 2
    rn = neck_d / 2 + wall
    neck_h = H * 0.22
    body_h = H - neck_h
    pts = []
    if kind == "round":
        # a ball cut off flat underneath where its side gets steeper than 45 degrees
        # a ball cut off flat underneath and roofed over the top, wherever its side would get flatter than 45 degrees
        rb = min(R, body_h / (2 * 0.7071 + 0.6))
        zc = rb * 0.7071
        for a in np.linspace(-45, 45, 24):
            pts.append((rb * math.cos(math.radians(a)), zc + rb * math.sin(math.radians(a))))
        pts.append((rn, pts[-1][1] + (pts[-1][0] - rn)))          # in to the neck at 45 degrees
    elif kind == "cone":
        pts = [(R, 0), (R, 3)]
        pts.append((rn, 3 + (R - rn) * 1.25))
    elif kind == "bulb":
        rb = R
        pts = [(rb * 0.75, 0), (rb, rb * 0.25)]
        for t in np.linspace(0, 1, 12)[1:]:
            pts.append((rb - (rb - rn) * t ** 1.6, rb * 0.25 + (body_h - rb * 0.25) * t))
    else:                                                        # vial: a straight tube with a rounded-in shoulder
        pts = [(R, 0), (R, body_h - (R - rn))]
        pts.append((rn, body_h))
    z_neck = pts[-1][1]
    pts.append((rn, max(z_neck + neck_h * 0.8, H - 3)))
    pts.append((rn + 1.2, pts[-1][1] + 1.2))                    # the lip, flaring at 45 degrees
    pts.append((rn + 1.2, pts[-1][1] + 1.8))
    return flowing(pts, D * 0.6, keep_neck=13.0)


def flowing(pts, r, keep_neck=0.0):
    """A bottle's side with its creases turned into curves: each corner becomes an arc that touches both straight runs
    (as big as `r`, or as big as the runs allow). An arc only ever leans between the two runs it joins, so a side that
    was no flatter than 45 degrees stays that way. The neck keeps `keep_neck` mm of straight run for the stopper."""
    P = [np.array(q, dtype=float) for q in pts]
    n = len(P)
    turns = [0.0] * n
    for i in range(1, n - 1):
        u, v = P[i - 1] - P[i], P[i + 1] - P[i]
        cosang = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
        turns[i] = math.pi - math.acos(max(-1.0, min(1.0, cosang)))
    sharp = [t > math.radians(8) for t in turns]
    neck = max(range(n - 1), key=lambda i: (abs(P[i][0] - P[i + 1][0]) < 1e-9) * (P[i + 1][1] - P[i][1]))    # the longest upright run
    out = [tuple(P[0])]
    for i in range(1, n - 1):
        if not sharp[i]:
            out.append(tuple(P[i]))
            continue
        u, v = P[i - 1] - P[i], P[i + 1] - P[i]
        lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        u, v = u / lu, v / lv
        room_u = lu * (0.48 if sharp[i - 1] else 0.96)           # a run shared with another corner is shared half and half
        room_v = lv * (0.48 if sharp[i + 1] else 0.96)
        if keep_neck and i - 1 == neck:
            room_u = min(room_u, max(0.0, lu - keep_neck) * (0.5 if sharp[i - 1] else 1.0))
        if keep_neck and i == neck:
            room_v = min(room_v, max(0.0, lv - keep_neck) * (0.5 if sharp[i + 1] else 1.0))
        half = turns[i] / 2
        t = min(r * math.tan(half), room_u, room_v)
        if t < 0.15:
            out.append(tuple(P[i]))
            continue
        rr = t / math.tan(half)
        bis = (u + v) / (np.linalg.norm(u + v) + 1e-12)
        centre = P[i] + bis * (rr / math.cos(half))
        a, b = P[i] + u * t - centre, P[i] + v * t - centre
        a0, a1 = math.atan2(a[1], a[0]), math.atan2(b[1], b[0])
        sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi      # the short way round
        steps = max(3, int(math.degrees(abs(sweep)) / 5))
        for k in range(steps + 1):
            ang = a0 + sweep * k / steps
            out.append((float(centre[0] + rr * math.cos(ang)), float(centre[1] + rr * math.sin(ang))))
    out.append(tuple(P[-1]))
    return out


def bottle_solid(pts, neck_d, wall):
    outline = [(0.0, 0.0)] + [(float(x), float(z)) for x, z in pts] + [(0.0, float(pts[-1][1]))]
    outer = M.revolve(poly(outline), 96)
    inner_pts = [(max(0.0, x - wall), max(wall * 1.2, z)) for x, z in pts]
    top = pts[-1][1]
    widest = max(range(len(pts)), key=lambda i: pts[i][0])
    narrowed = next((i for i in range(widest, len(inner_pts)) if inner_pts[i][0] <= neck_d / 2 + 1e-6), len(inner_pts))
    inner_pts = [(min(x, neck_d / 2) if i >= narrowed else x, z) for i, (x, z) in enumerate(inner_pts)]
    inside = [(0.0, wall * 1.2)] + inner_pts[1:] + [(neck_d / 2, top + 1), (0.0, top + 1)]
    hollow = M.revolve(poly(inside), 96)
    return outer - hollow


def cork_top(neck_d, wall, plug_h):
    """A cork's top, standing on the plug: a touch wider at the top, its top edge taken off."""
    r0, r1 = neck_d / 2 + wall + 0.5, neck_d / 2 + wall + 1.5
    under = r0 - neck_d / 2                                      # a 45 degree underside, out from the plug
    return (M.cylinder(under, neck_d / 2, r0, 64).translate((0, 0, plug_h))
            + M.cylinder(6.05, r0, r1, 64).translate((0, 0, plug_h + under - 0.05))
            + M.cylinder(1.0, r1, r1 - 1.0, 64).translate((0, 0, plug_h + under + 6.0 - 0.001)))


def potion_bottle(s, output):
    made = Made()
    H, D = s["height"], s["width"]
    neck_d = s["neck"]
    wall = 1.6
    pts = bottle_profile(s["bottle"], H, D, neck_d, wall)
    bottle = bottle_solid(pts, neck_d, wall)
    bottle = bottle.translate((0, 0, -bottle.bounding_box()[2]))           # exactly on the bed (turning it can leave a hair below)
    made.add(s["slot"], bottle, "bottle")
    # the stopper: a plug that fits the neck with your push-fit gap, under a round knob
    gap = fit_gap(0.05)
    plug_h = 10.0
    plug = M.cylinder(plug_h, neck_d / 2 - gap - 0.3, neck_d / 2 - gap, 48)
    knob_r = neck_d / 2 + wall + 2.5
    top = plug_h + 6.0
    if s["knob"] == "gem":                                       # a flat top facet, tapering down into the neck
        narrow = neck_d / 2 / math.cos(math.pi / 8) + 0.2              # an octagon wide enough to cover the plug
        knob = (M.cylinder(top - plug_h - 2.0, narrow, knob_r * 1.15, 8).translate((0, 0, plug_h))
                + M.cylinder(2.05, knob_r * 1.15 + 1.8 * 0.05 / 2.0, knob_r * 1.15 - 1.8, 8).translate((0, 0, top - 2.05)))   # the crown: no flatter than 45 degrees
    elif s["knob"] == "heart":
        heart = makers.centred(makers.heart(knob_r * 2.6, knob_r * 2.4))
        knob = extrude(heart, 4.0, top - 4.0) + M.cylinder(top - 4.0 - plug_h + 0.01, neck_d / 2, neck_d / 2 + 1.5, 32).translate((0, 0, plug_h))
    else:
        knob = cork_top(neck_d, wall, plug_h)
    upright = plug + knob
    stopper = upright.rotate((180, 0, 0))                        # printed knob down, plug up
    sb = stopper.bounding_box()
    stopper = stopper.translate((D / 2 + knob_r + 8, 0, -sb[2]))
    made.add(s["stopper_slot"], stopper, "stopper")
    # the picture shows it put together: the stopper in the neck, and the tag hanging at the front on a string
    lip = bottle.bounding_box()[5]
    shown = [(s["slot"], bottle, "bottle"), (s["stopper_slot"], upright.translate((0, 0, lip - plug_h)), "stopper")]
    # a label to tie round the neck: the words set neatly, a fine line round the edge and a hole at the top for the string
    if s["text"].strip():
        words = makers.sturdy(makers.lockup(s["text"], s["font"], s["letter_mm"], s["layout"]))
        ww, wh = size_of(words)
        hole, edge = 3.0, 4.0
        tw, th = ww + 2 * edge + 2.0, wh + 2 * edge + hole + 2.5
        label = makers.plaque(tw, th)
        spot = (0.0, th / 2 - edge * 0.5 - hole / 2)
        words = makers.centred(words).translate((0, -(hole + 2.5) / 2))
        line = label.offset(-1.4, ROUND) - label.offset(-2.2, ROUND)
        line = line - CS.circle(hole / 2 + 2.0, 48).translate(spot)             # the line stops short of the hole
        tag = label - CS.circle(hole / 2, 48).translate(spot)
        at = (0.0, -D / 2 - 8 - th / 2)
        tag_t = 2.0
        made.add(s["tag_slot"], makers.soft_extrude(tag, tag_t, 0.0, 0.5).translate(at + (0,)), "tag")
        raised = makers.soft_extrude(makers.union(words, line), 0.8, tag_t, 0.3)
        made.add(s["text_slot"], raised.translate(at + (0,)), "tag words")
        # where it hangs: flat against the widest part of the bottle, a little askew, on a loop of string round the neck
        widest = max(pts, key=lambda q: q[0])
        mid_z = max(widest[1], th / 2 + 3.0)
        front = -widest[0] - 0.4
        stand = lambda part: part.rotate((90, 0, 0)).rotate((0, -7, 0)).translate((0, front, mid_z))     # noqa: E731
        shown.append((s["tag_slot"], stand(makers.soft_extrude(tag, tag_t, 0.0, 0.5)), "tag"))
        shown.append((s["text_slot"], stand(raised), "tag words"))
        tie = np.array([spot[1] * math.sin(math.radians(7)), front - tag_t / 2, mid_z + spot[1] * math.cos(math.radians(7))])
        neck_z = lip - 9.0
        back = np.array([0.0, neck_d / 2 + wall + 0.6, neck_z])
        across = float(np.linalg.norm(back - tie))
        string = M.revolve(CS.circle(0.6, 12).translate((across / 2, 0)), 72)
        string = string.scale((min(1.0, (neck_d + 2 * wall + 5.0) / across), 1.0, 1.0))      # a narrow loop, snug round the neck
        lean = math.degrees(math.atan2(back[2] - tie[2], back[1] - tie[1]))
        string = string.rotate((lean, 0, 0)).translate(tuple((back + tie) / 2))
        shown.append((8, string, "string (not printed)"))
    made.preview = shown
    made.view = "front"
    made.notes.append("The bottle prints standing up with no supports (every slope is 45 degrees or steeper). The stopper prints "
                      "knob down and pushes into the neck. Tie the tag round the neck with a string. For decoration only: "
                      "3D-printed bottles aren't for drinks. The picture shows it put together; the pieces print side by side.")
    return made


def rack_bottle(s):
    bottle = bottle_solid(bottle_profile(s["bottle"], s["height"], s["width"], s["neck"], 1.6), s["neck"], 1.6)
    return bottle.translate((0, 0, -bottle.bounding_box()[2]))


def rack_layout(s):
    """The rack's size and where each bottle's pocket goes (pockets are centred on their spots)."""
    n = int(s["count"])
    deep = min(18.0, s["height"] * 0.22)
    foot = rack_bottle(s).trim_by_plane((0, 0, -1), -deep).project()      # the widest the bottle gets inside the pocket
    pocket = makers.centred(foot.offset(fit_gap(0.05) + 0.4, ROUND))
    fw, fd = size_of(pocket)
    wall, floor = 4.0, 3.0
    pitch = fw + wall
    L = n * pitch + wall
    strip = 16.0 if s["text"].strip() else 0.0
    Wd = fd + 2 * wall + strip
    y0 = -Wd / 2 + strip + wall + fd / 2                                  # the pockets sit behind the name strip
    spots = [(-L / 2 + wall + pitch * k + fw / 2, y0) for k in range(n)]
    return {"L": L, "Wd": Wd, "deep": deep, "floor": floor, "strip": strip, "pocket": pocket, "spots": spots}


def potion_rack(s, output):
    """A stand that holds a set of potion bottles in shaped pockets, with a name strip along the front."""
    made = Made()
    R = rack_layout(s)
    L, Wd, deep, floor, strip, pocket = R["L"], R["Wd"], R["deep"], R["floor"], R["strip"], R["pocket"]
    n, H, D = int(s["count"]), s["height"], s["width"]
    rack = extrude(rounded_rect(L, Wd, 6.0), floor + deep)
    for x, y in R["spots"]:
        rack = rack - extrude(pocket, deep + 1, floor).translate((x, y, 0))
    rack = makers.round_top_auto(rack, 0.8)
    made.add(s["slot"], rack, "rack")
    if L > 250:
        made.warnings.append(f"The rack is {L:.0f} mm long, longer than most printer beds. Use fewer bottles.")
    if strip:
        words = makers.bolder(makers.stacked(s["text"], s["font"], 10.0, 1.5), 0.3)
        ww, wh = size_of(words)
        k = min((L - 12) / ww, (strip - 5) / wh, 1.6)
        words = words.scale((k, k)).translate((0, -Wd / 2 + strip / 2 + 1))
        made.add(s["text_slot"], makers.soft_extrude(words, 0.8, floor + deep, 0.4), "name")
    # the picture shows the bottles standing in it, corked, each in its own colour (they come from the potion bottle maker)
    bottle = rack_bottle(s)
    corked = cork_top(s["neck"], 1.6, 10.0).translate((0, 0, bottle.bounding_box()[5] - 10.0))
    made.preview = list(made.solids)
    for k, (x, y) in enumerate(R["spots"]):
        made.preview.append(((7, 6, 5, 2)[k % 4], bottle.translate((x, y, floor)), f"bottle {k + 1} (not printed here)"))
        made.preview.append((8, corked.translate((x, y, floor)), f"stopper {k + 1} (not printed here)"))
    made.notes.append(f"Holds {n} {BOTTLES[s['bottle']].lower()}{'s' if n != 1 else ''} made with the same sizes in the potion bottle maker "
                      f"({H:g} mm tall, {D:g} mm wide): each stands {deep:.0f} mm deep in a pocket shaped to fit, with a little room to spare.")
    return made


TEMPLATES = {
    "potion_rack": {
        "title": "Potion rack", "group": GIFTS, "outputs": ["3d"], "build": potion_rack,
        "about": "A stand that holds a set of potion bottles in pockets shaped to fit them, with a name along the front.",
        "fields": [CHOICE("bottle", "Bottle shape", "round", BOTTLES), MM("height", "Bottle height", 90, 40, 200), MM("width", "Bottle width", 60, 25, 120),
                   MM("neck", "Neck opening", 14, 8, 30), F("count", "Bottles", "number", 3, min=1, max=8, step=1),
                   TEXT("Potions", label="Words on the front (optional)"), FONT("Fredoka Bold"),
                   SLOT("slot", "Rack colour", 3), SLOT("text_slot", "Words colour", 1)]},
    "flexi_creature": {
        "title": "Flexi creature", "group": GAMES, "outputs": ["3d"], "build": flexi_creature, "needs_folder": True,
        "picture_style": __import__("app.chatgpt", fromlist=["STYLES"]).STYLES["flexi_critter"],
        "about": "A snake, fish, dragon or caterpillar that wiggles: its body pieces are joined by pins that print already in place. "
                 "Pick a link shape (scales, leaves, stripes, feathers or bones), your own head model and a keychain loop. "
                 "Or bring your own critter from a picture and Articulator adds the flexi joints.",
        "fields": [CHOICE("from", "Made from", "shapes", {"shapes": "Articulator's own shapes",
                                                           "model": "Your model (ChatGPT draws it, Tripo or Meshy makes it)"}),
                   when(F("picture", "A picture of your critter (ChatGPT draws it; Tripo or Meshy makes the model)", "picture",
                          "sample:bear", subject="a smiling green dragon with little round spikes"), **{"from": ["model"]}),
                   when(F("model", "Your critter (your model, lying flat)", "model", "sample:lizard"), **{"from": ["model"]}),
                   when(F("joints", "Flexi joints", "number", 3, min=1, max=10, step=1), **{"from": ["model"]}),
                   when(CHOICE("creature", "Creature", "snake", CREATURES), **{"from": ["shapes"]}),
                   MM("length", "Length", 180, 80, 400),
                   when(MM("width", "Width", 26, 14, 60), **{"from": ["shapes"]}),
                   when(F("segments", "Body pieces", "number", 9, min=3, max=24, step=1), **{"from": ["shapes"]}),
                   when(MM("thick", "Thickness", 6, 4, 12, step=0.5), **{"from": ["shapes"]}),
                   when(CHOICE("links", "Link shape", "plain", LINKS), **{"from": ["shapes"]}),
                   when(CHOICE("head", "Head", "shapes", HEADS), **{"from": ["shapes"], "links": [k for k in LINKS if k != "plain"]}),
                   when(F("head_model", "Your head model", "model", "sample:bear"),
                        **{"from": ["shapes"], "links": [k for k in LINKS if k != "plain"], "head": ["model"]}),
                   when(CHOICE("head_pose", "How your head model stands", "face_up", HEAD_POSES),
                        **{"from": ["shapes"], "links": [k for k in LINKS if k != "plain"], "head": ["model"]}),
                   when(CHECK("keyring", "Keychain loop on the nose", False), **{"from": ["shapes"]}),
                   CHECK("stripes", "Stripes (every other piece in a second colour)", True),
                   SLOT("slot", "Colour", 4), SLOT("slot2", "Stripe colour", 3), SLOT("eye_slot", "Eye colour", 2),
                   when(SLOT("band_slot", "Band colour", 1), **{"from": ["shapes"], "links": ["bands"]})]},
    "trinket_dish": {
        "title": "Trinket dish", "group": GIFTS, "outputs": ["3d"], "build": trinket_dish,
        "about": "A little dish in a shape with a soft rounded inside and a name in the middle: for rings, keys or treasures.",
        "fields": [CHOICE("shape", "Shape", "heart", DISH_SHAPES), TEXT("Mia", label="Name (optional)"), FONT("Pacifico"),
                   MM("letter_mm", "Biggest letter height", 18, 6, 40), MM("size", "Size", 90, 40, 220), MM("height", "Height", 18, 8, 50),
                   MM("wall", "Wall thickness", 3, 1.6, 8, step=0.2), MM("soft", "Soft inside corner", 5, 0, 15),
                   SLOT("slot", "Dish colour", 1), SLOT("text_slot", "Name colour", 4)]},
    "potion_bottle": {
        "title": "Potion bottle", "group": GIFTS, "outputs": ["3d"], "build": potion_bottle,
        "about": "A potion bottle with a stopper that fits and a name tag: round, tall, cone or bulb shaped, no supports needed.",
        "fields": [CHOICE("bottle", "Shape", "round", BOTTLES), MM("height", "Height", 90, 40, 200), MM("width", "Width", 60, 25, 120),
                   MM("neck", "Neck opening", 14, 8, 30), CHOICE("knob", "Stopper top", "cork", {"cork": "Cork", "gem": "Gem", "heart": "Heart"}),
                   TEXT("Love\nPotion", label="Words on the tag (optional)", lines=True), FONT("Pacifico"),
                   MM("letter_mm", "Biggest letter height", 9, 5, 20), makers.LAYOUT("last"),
                   SLOT("slot", "Bottle colour", 7), SLOT("stopper_slot", "Stopper colour", 8), SLOT("tag_slot", "Tag colour", 1),
                   SLOT("text_slot", "Tag words colour", 3)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
