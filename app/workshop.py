"""The maker library, Batch 7: workshop tools (the plan: articulator-plan-makers.md).

Bolts and nuts with real threads, brackets, and a slot size tester for the laser. Fits use your printer's calibrated gap.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers, text2d
from .makers import CS, CHECK, CHOICE, MM, SLOT, F, Made, centred, extrude, only, rounded_rect, size_of, union

GROUP = "Workshop"
ROUND = manifold3d.JoinType.Round
M = manifold3d.Manifold
# metric coarse threads: size -> (diameter, pitch, hex across flats for the head and nut)
METRIC = {"M3": (3.0, 0.5, 5.5), "M4": (4.0, 0.7, 7.0), "M5": (5.0, 0.8, 8.0), "M6": (6.0, 1.0, 10.0), "M8": (8.0, 1.25, 13.0),
          "M10": (10.0, 1.5, 16.0), "M12": (12.0, 1.75, 18.0), "M16": (16.0, 2.0, 24.0), "M20": (20.0, 2.5, 30.0), "M24": (24.0, 3.0, 36.0)}


def thread_section(d_major, pitch, inside=False, n=96):
    """The cross-section of a single-start ISO metric thread: going once round the circle is going up one pitch, so the
    radius at each angle follows the thread's tooth shape. Twisted as it's pulled up, it makes a true helical thread."""
    H = 0.866 * pitch
    r_major = d_major / 2
    depth = 5 / 8 * H                                          # from the crest to the root
    r_minor = r_major - depth
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        f = k / n                                              # how far up the pitch this angle is
        # the tooth: flat crest (1/8 of the pitch), flank up, flat root (1/4), flank down
        if f < 1 / 16 or f >= 15 / 16:
            r = r_major
        elif f < 7 / 16:
            r = r_major - depth * (f - 1 / 16) / (6 / 16)
        elif f < 9 / 16:
            r = r_minor
        else:
            r = r_minor + depth * (f - 9 / 16) / (6 / 16)
        pts.append((r * math.cos(th), r * math.sin(th)))
    return makers.poly(pts)


def threaded(d_major, pitch, length, inside=False):
    """A threaded rod (or, inside=True, the shape to cut a threaded hole) `length` mm long, starting at z = 0."""
    sec = thread_section(d_major, pitch, inside)
    turns = length / pitch
    # turning the section anticlockwise as it rises makes the thread climb anticlockwise: a right-hand thread, like shop-bought bolts
    return sec.extrude(length, n_divisions=max(8, int(turns * 16)), twist_degrees=360.0 * turns)


def hex_prism(across_flats, height):
    return CS.circle(across_flats / math.sqrt(3), 6).extrude(height)


def bolt_nut(s, output):
    made = Made()
    d, pitch, af = METRIC[s["size"]]
    gap = s["clearance"]
    L = s["length"]
    head_h = d * 0.7
    rod = threaded(d - 2 * gap * 0.5, pitch, L)                 # the bolt is a touch thinner by half the clearance
    chamfer = M.cylinder(pitch, d / 2 - pitch * 0.6, d / 2 + 0.01, 64).translate((0, 0, L - pitch))
    cone_cut = M.cylinder(pitch + 0.01, d, d, 64).translate((0, 0, L - pitch)) - chamfer
    rod = rod - cone_cut                                       # a chamfered tip so it starts easily
    x = 0.0
    if s["head"] != "none":
        if s["head"] == "hex":
            head = hex_prism(af, head_h)
        elif s["head"] == "round":
            head = M.cylinder(head_h, af * 0.55, af * 0.5, 64)
        else:                                                  # a knurled thumb knob
            knob = CS.circle(af * 0.9, 64)
            for k in range(12):
                knob = knob - CS.circle(af * 0.12, 24).translate((af * 0.9 * math.cos(2 * math.pi * k / 12), af * 0.9 * math.sin(2 * math.pi * k / 12)))
            head = knob.extrude(head_h * 1.2)
        bolt = head + rod.translate((0, 0, head.bounding_box()[5] - 0.01))
    else:
        bolt = rod
    made.add(s["slot"], bolt, "bolt")
    x = af * 1.2 + 6
    if s["nut"]:
        nut_h = d * 0.8
        hole = threaded(d + 2 * gap, pitch, nut_h + 2 * pitch).translate((0, 0, -pitch))
        nut = hex_prism(af, nut_h) - hole
        # countersink both faces so the thread starts cleanly
        cs = M.cylinder(pitch * 0.6, d / 2 + pitch * 0.6, d / 2 - 0.01, 64)
        nut = nut - cs.translate((0, 0, -0.01)) - cs.rotate((180, 0, 0)).translate((0, 0, nut_h + 0.01))
        made.add(s["slot"], nut.translate((x, 0, 0)), "nut")
    made.notes.append(f"{s['size']} x {L:g} mm (pitch {pitch:g} mm). The bolt is {gap * 0.5:.2f} mm thinner and the nut's hole "
                      f"{gap:.2f} mm wider than true size, so printed threads turn. Print the bolt standing up, slowly, for clean threads.")
    return made


# ----------------------------------------------------------------------------
# Bracket maker: an L bracket with screw holes and a stiffening gusset
# ----------------------------------------------------------------------------
def bracket(s, output):
    made = Made()
    a, b, w, t = s["arm_a"], s["arm_b"], s["width"], s["thick"]
    hd, n = s["hole_d"], int(s["holes"])
    base = M.cube((a, w, t))
    upright = M.cube((t, w, b))
    br = base + upright
    if s["gusset"]:
        g = min(a, b) * 0.6
        tri = makers.poly([(0, 0), (g, 0), (0, g)]).extrude(min(t, w * 0.25)).rotate((90, 0, 0)).translate((0, w / 2 + min(t, w * 0.25) / 2, 0))
        br = br + tri
    for i in range(n):
        x = t + (a - t) * (i + 1) / (n + 1)
        y = w / 2 if not s["gusset"] else (w * 0.25 if w > 3 * hd else w / 2)
        hole = M.cylinder(t + 2, hd / 2, hd / 2, 32).translate((x, y, -1))
        sink = M.cylinder(hd * 0.5, hd / 2, hd, 32).translate((x, y, t - hd * 0.5 + 0.01)) if s["countersink"] else M()
        br = br - hole - sink
        z = t + (b - t) * (i + 1) / (n + 1)
        hole2 = M.cylinder(t + 2, hd / 2, hd / 2, 32).rotate((0, 90, 0)).translate((-1, y, z))
        sink2 = M.cylinder(hd * 0.5, hd / 2, hd, 32).rotate((0, 90, 0)).translate((t - hd * 0.5 + 0.01, y, z)) if s["countersink"] else M()
        br = br - hole2 - sink2
    if s["fillet"]:
        r = t
        inner = M.cube((r, w, r)).translate((t, 0, t)) - M.cylinder(w + 2, r, r, 32).rotate((-90, 0, 0)).translate((t + r, -1, t + r))
        br = br + inner
    made.add(s["slot"], br, "bracket")
    made.notes.append("Print it lying as shown (the long arm flat on the bed); for strength, print with 4 walls and 40% infill.")
    return made


# ----------------------------------------------------------------------------
# Laser only: a slot size tester to find the snug slot for your material
# ----------------------------------------------------------------------------
def slot_tester(s, output):
    """A pocket-sized slot gauge: labelled slots along one edge in small steps round your material's thickness, a hanging hole,
    rounded corners, and a test piece to push into each slot."""
    made = Made()
    t = s["material"]
    step = s["step"]
    n = int(s["count"])
    widths = [round(t + (i - (n - 1) / 2) * step, 3) for i in range(n)]
    pitch = max(8.5, t * 2.8)
    margin, hole_room = 8.0, 14.0
    W = n * pitch + 2 * margin + hole_room
    H = 45.0
    deep = 14.0
    x0 = -W / 2 + margin + hole_room                     # the slots start after the hanging hole
    gauge = rounded_rect(W, H, 6.0).translate((0, H / 2))
    gauge = gauge - CS.circle(2.5, 48).translate((-W / 2 + margin + 1.5, H - margin - 1.5))   # a 5 mm hanging hole
    labels = []
    for i, w in enumerate(widths):
        x = x0 + i * pitch + pitch / 2
        slot = union(CS.square((w, deep)).translate((x - w / 2, H - deep)),
                     CS.circle(w / 2, 32).translate((x, H - deep)))          # a round-bottomed slot (no sharp corner to crack)
        gauge = gauge - slot
        lab = text2d.text_shape(f"{w:.2f}", "Arial Black" if abs(w - t) < 1e-6 else "Arial", 3.0)
        if not lab.is_empty():
            labels.append(centred(lab).rotate(90).translate((x, H - deep - 7.5)))
        if abs(w - t) < 1e-6:                          # the material's own size: a bold mark under it
            labels.append(CS.square((w + 1.5, 1.2), True).translate((x, H - deep - 15.0)))
    title = text2d.text_shape(f"SLOT GAUGE  {t:g} mm", "Arial Black", 4.2)
    if not title.is_empty():
        tb = title.bounds()
        labels.append(title.translate((-W / 2 + margin - tb[0], 6.0 - tb[1])))
    made.cut(gauge)
    if labels:
        made.cut(union(*labels), "engrave")
    coupon = rounded_rect(25.0, 18.0, 3.0).translate((W / 2 - 12.5 - margin, -14.0))
    made.cut(coupon)
    clab = text2d.text_shape(f"{t:g}", "Arial Black", 6.0)
    if not clab.is_empty():
        made.cut(centred(clab).translate((W / 2 - 12.5 - margin, -14.0)), "engrave")
    made.notes.append(f"A {W:.0f} x {H:.0f} mm gauge with slots from {widths[0]:.2f} to {widths[-1]:.2f} mm, and a test piece. Push the "
                      "test piece into each slot: the one that grips without forcing is your slot size. Use it for finger joints and "
                      "slotted stands (the kerf setting). Hang it by the hole, near the laser.")
    return made


TEMPLATES = {
    "bolt_nut": {
        "title": "Bolt and nut", "group": GROUP, "outputs": ["3d"], "build": bolt_nut,
        "about": "A bolt and nut with real metric threads, M3 to M24, any length, with a hex, round or thumb-knob head.",
        "fields": [CHOICE("size", "Size", "M8", {k: k for k in METRIC}), MM("length", "Bolt length", 25, 5, 150),
                   CHOICE("head", "Head", "hex", {"hex": "Hex", "round": "Round", "knob": "Thumb knob", "none": "None (threaded rod)"}),
                   CHECK("nut", "A nut too", True), MM("clearance", "Thread clearance", 0.3, 0, 0.8, step=0.05), SLOT("slot", "Filament", 1)]},
    "bracket": {
        "title": "Bracket", "group": GROUP, "outputs": ["3d"], "build": bracket,
        "about": "An L bracket with screw holes, a stiffening gusset and a rounded inside corner: type the arm lengths, width and screw size.",
        "fields": [MM("arm_a", "Bottom arm", 40, 10, 200), MM("arm_b", "Upright arm", 40, 10, 200), MM("width", "Width", 20, 8, 100),
                   MM("thick", "Thickness", 4, 2, 15, step=0.5), MM("hole_d", "Screw hole", 4.5, 2, 12, step=0.1), F("holes", "Holes on each arm", "number", 1, min=0, max=4, step=1),
                   CHECK("countersink", "Countersunk holes", True), CHECK("gusset", "A stiffening gusset", True), CHECK("fillet", "A rounded inside corner", True),
                   SLOT("slot", "Filament", 8)]},
    "slot_tester": {
        "title": "Slot size tester", "group": "Laser only", "outputs": ["laser"], "build": slot_tester,
        "about": "A comb of slots in small steps around your material's thickness, labelled, with a test piece: find the snug slot for finger joints.",
        "fields": [MM("material", "Material thickness", 3, 1, 12, step=0.05), MM("step", "Step between slots", 0.05, 0.02, 0.3, step=0.01),
                   F("count", "How many slots", "number", 11, min=3, max=21, step=1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
