"""The maker library: party glasses and tote bag charms (Batch 6 extras, shown with the ornaments, tags and gifts)."""
from __future__ import annotations

import math

import manifold3d

from . import gifts, makers, text2d
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, centred, extrude, rounded_rect, size_of, union

ROUND = manifold3d.JoinType.Round
GIFTS_GROUP = "Ornaments, tags and gifts"       # gifts.GROUP, written out so this file loads in any order
M = manifold3d.Manifold


def fit_gap(extra):
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15)) + extra


# ----------------------------------------------------------------------------
# Party glasses: words across the top of a pair of glasses, with arms that push on
# ----------------------------------------------------------------------------
def party_glasses(s, output):
    made = Made()
    lens, pd, rim = s["lens_d"], s["pd"], s["rim"]
    t = s["thick"]
    rings = union(*[makers.circle(lens + 2 * rim).translate((sx * pd / 2, 0)) for sx in (-1, 1)])
    holes = union(*[makers.circle(lens).translate((sx * pd / 2, 0)) for sx in (-1, 1)])
    bridge = CS.square((pd - lens, rim * 2.2), True).translate((0, lens * 0.18))
    words = makers.stacked(s["text"], s["font"], s["letter_mm"], s["letter_mm"] * 0.12) if s["text"].strip() else CS()
    words = makers.bolder(words, s["weight"])
    front = union(rings, bridge)
    if not words.is_empty():
        wb = words.bounds()
        words = words.translate((-(wb[0] + wb[2]) / 2, (lens / 2 + rim) - wb[1] - s["letter_mm"] * 0.35))
        front = union(front, makers.blob(words, s["border"]))
    # side tabs, each with a slot the arm's stub pushes into
    tab_w = rim * 2 + 6
    ends = []
    slot = CS.square((s["arm_t"] + 2 * fit_gap(0.05), 4.0 + 2 * fit_gap(0.05)), True)
    for sx in (-1, 1):
        x = sx * (pd / 2 + lens / 2 + rim + tab_w / 2 - 2)
        ends.append(rounded_rect(tab_w, 12, 3).translate((x, lens * 0.15)))
    front = union(front, *ends)
    front = front.offset(1.0, ROUND).offset(-1.0, ROUND) - holes
    for sx in (-1, 1):
        x = sx * (pd / 2 + lens / 2 + rim + tab_w / 2 - 2)
        front = front - slot.translate((x, lens * 0.15))
    # the arms, lying flat: a strip with a curve down behind the ear, and a stub at the front that pushes into the slot
    L, at = s["arm_len"], s["arm_t"]
    arm = union(CS.square((L * 0.82, 6), True).translate((L * 0.41, 0)),
                CS.square((L * 0.25, 6), True).rotate(-28).translate((L * 0.82 + L * 0.1, -L * 0.055)),
                CS.square((t + 1.0, 4.0), True).translate((-(t + 1.0) / 2 + 0.01, 0)))
    arm = arm.offset(1.5, ROUND).offset(-1.5, ROUND)
    fb = front.bounds()
    if output == "3d":
        made.add(s["frame_slot"], makers.soft_extrude(front, t, 0.0, makers.soft_under(front, words, soft=0.8)), "frame")
        if not words.is_empty():
            made.add(s["text_slot"], makers.soft_letters(words, s["letters_t"], t), "words")
        for k in range(2):
            stub_arm = extrude(arm, at)
            made.add(s["arm_slot"], stub_arm.translate((fb[0] + t + 2, fb[1] - 14 - k * 12, 0)), f"arm {k + 1}")
        made.notes.append("The frame and two arms print flat. Push each arm's stub into the slot at the side of the frame "
                          "(a drop of glue if it's loose). Party glasses only: the lenses are open, not for sun or eye protection.")
    else:
        made.cut(front)
        if not words.is_empty():
            made.cut(words, "engrave" if s["letters"] == "engrave" else "score")
        for k in range(2):
            made.cut(arm.translate((fb[0] + t + 2, fb[1] - 14 - k * 12)))
        made.notes.append("Cut the frame and two arms; the arm stubs push into the frame's side slots (cut them from the same thickness).")
    return made


# ----------------------------------------------------------------------------
# Tote bag charm: a name charm with a plug that pushes into the holes of a rubber tote bag
# ----------------------------------------------------------------------------
def tote_charm(s, output):
    made = Made()
    text = makers.bolder(makers.stacked(s["text"], s["font"], s["letter_mm"], s["letter_mm"] * 0.12), s["weight"])
    if text.is_empty():
        made.warnings.append("Type a name first.")
        return made
    if s["shape"] == "outline":
        base = makers.blob(text, s["border"], straight=True)
    else:
        base = makers.backing(s["shape"], text, s["border"])
    t = s["thick"]
    hole = s["hole_d"]
    socket_d = 6.0
    gap = fit_gap(0.0)
    c = base.bounds()
    cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
    charm = makers.soft_extrude(base, t, 0.0, makers.soft_under(base, text)) - M.cylinder(t - 1.2 + 0.01, socket_d / 2 + gap, socket_d / 2 + gap, 32).translate((cx, cy, -0.01))
    made.add(s["base_slot"], charm, "charm")
    made.add(s["text_slot"], makers.soft_letters(text, s["letters_t"], t), "name")
    # the plug, printed standing: a domed head that pops through the bag's hole, a neck as thick as the bag, a pin for the charm
    bag_t = s["bag_t"]
    stem = hole - 0.8
    head_d = hole + 3.0
    # (the collar above the neck widens at 45 degrees, so it prints without hanging out over nothing)
    plug = M.cylinder(3.0, head_d / 2, head_d / 2 - 1.5, 48) + M.cylinder(bag_t, stem / 2, stem / 2, 48).translate((0, 0, 3.0)) + \
        M.cylinder(2.0, stem / 2, stem / 2 + 2, 48).translate((0, 0, 3.0 + bag_t)) + \
        M.cylinder(t - 1.2 - 0.3, socket_d / 2, socket_d / 2, 32).translate((0, 0, 3.0 + bag_t + 2.0))
    slit = M.cube((1.2, head_d + 2, 3.0 + bag_t * 0.7), True).translate((0, 0, (3.0 + bag_t * 0.7) / 2 - 0.01))
    plug = plug - slit                                       # a slit so the head squeezes through the hole and springs open
    made.add(s["plug_slot"], plug.translate((c[2] + head_d / 2 + 8, cy, 0)), "plug")
    made.notes.append(f"Push the plug's head through a {hole:g} mm hole in the bag from the outside, then press the charm onto its pin "
                      "(a drop of glue keeps it for good). Not for under-3s: the plug is small.")
    return made


TEMPLATES = {
    "party_glasses": {
        "title": "Party glasses", "group": GIFTS_GROUP, "outputs": ["3d", "laser"], "build": party_glasses,
        "about": "Party glasses with words across the top (like 2027, Birthday Girl or Bride), and arms that push on.",
        "fields": [TEXT("2027", lines=True), FONT("Luckiest Guy"), MM("letter_mm", "Letter height", 28, 10, 60), MM("weight", "Fatten the letters", 0.6, 0, 3, step=0.1),
                   MM("border", "Outline round the words", 3, 1, 10), MM("lens_d", "Lens hole width", 40, 25, 60), MM("pd", "Distance between the eyes", 62, 50, 75),
                   MM("rim", "Rim width", 4, 2, 10), MM("thick", "Frame thickness", 3, 2, 6, step=0.5), MM("letters_t", "Words stand up", 1.2, 0.4, 4, step=0.2),
                   MM("arm_len", "Arm length", 135, 100, 170), MM("arm_t", "Arm thickness", 3, 2, 5, step=0.5),
                   CHOICE("letters", "Words (laser)", "engrave", {"engrave": "Engrave", "score": "Score outline"}),
                   SLOT("frame_slot", "Frame colour", 3), SLOT("text_slot", "Words colour", 4), SLOT("arm_slot", "Arm colour", 3)]},
    "tote_charm": {
        "title": "Tote bag charm", "group": GIFTS_GROUP, "outputs": ["3d"], "build": tote_charm,
        "about": "A name charm for a rubber tote bag: a plug pushes through one of the bag's holes and the charm presses on. Type the hole size.",
        "fields": [TEXT("Mia"), FONT("Luckiest Guy"), MM("letter_mm", "Letter height", 16, 8, 40), MM("weight", "Fatten the letters", 0.4, 0, 3, step=0.1),
                   CHOICE("shape", "Backing", "outline", {"outline": "Follows the letters", "circle": "Circle", "heart": "Heart", "star": "Star", "rounded": "Rounded rectangle"}),
                   MM("border", "Outline thickness", 3.5, 1, 10), MM("thick", "Charm thickness", 5, 3.5, 10, step=0.5), MM("letters_t", "Letters stand up", 1.2, 0.4, 4, step=0.2),
                   MM("hole_d", "Bag hole width", 16, 8, 30, step=0.5), MM("bag_t", "Bag thickness", 4, 1, 10, step=0.5),
                   SLOT("base_slot", "Charm colour", 2), SLOT("text_slot", "Name colour", 1), SLOT("plug_slot", "Plug colour", 2)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
