"""Cake topper upgrades (group D, 28 November 2026): a ring frame, side charms, and a figure topper from your model.

The words topper itself stays in makers.cake_topper. This file adds:
  ring     a hoop with the words (a name, an age) inside on a bar across it, flowers on the ring if you like, on stakes;
  figure   your model (a couple from Tripo, a character) on an oval base with a name, and pins that push into the cake;
  charms   small matching picks (hearts, stars, flowers or the first letter) for the side or top of the cake.

Food: printed plastic isn't sold as food-safe here; the notes say to keep it off the icing (cling film round the stakes) and
leave the choice to you. Nothing here says a topper is safe for food.
"""
from __future__ import annotations

import math

import manifold3d

from . import makers, text2d
from .makers import CHECK, CHOICE, CS, MM, SLOT, F, Made, extrude, when

M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
STYLES = {"words": "Words on stakes", "ring": "A ring frame with the words inside", "figure": "My figure on a base (a couple, a character)"}
CHARMS = {"heart": "Hearts", "star": "Stars", "flower": "Flowers", "initial": "The first letter"}
FOOD = ("Printed plastic touching food is your choice to make: wrap the stakes in cling film and keep the topper off the "
        "icing, or use a filament sold as food-safe.")


def stake(x, bottom_y, top_y, w, length):
    """A pointed stake `w` wide from top_y down `length` mm below bottom_y."""
    return makers.poly([(x - w / 2, top_y), (x + w / 2, top_y), (x + w / 2, bottom_y - length + w),
                        (x, bottom_y - length), (x - w / 2, bottom_y - length + w)])


def ring_design(s):
    """The ring frame: (everything as one outline, the words, the flowers)."""
    D = s["width"]
    ring_w = max(3.0, D * 0.05)
    R = D / 2
    ring = CS.circle(R, 160) - CS.circle(R - ring_w, 160)
    inner = R - ring_w
    words, _ = text2d.joined(s["text"], s["font"], 20.0, dots="join", bar="always")
    if words.is_empty():
        return ring, CS(), CS()
    words = makers.bolder(words, s["weight"])
    w, h = makers.size_of(words)
    k = min(1.62 * inner / w, 0.9 * inner / h)
    words = makers.centred(words.scale((k, k))).translate((0, -0.06 * D))
    wb = words.bounds()
    # the bar across the ring under the words: every letter stands on it, and it holds them in the ring
    bar_h = max(2.6, ring_w * 0.8)
    bar = CS.square((2 * R, bar_h)).translate((-R, wb[1] - bar_h * 0.35)) ^ CS.circle(R - ring_w * 0.5, 160)
    flowers = CS()
    if s["flowers"]:
        sizes = [0.2, 0.15, 0.12]
        for ang, f in zip((222, 246, 200), sizes):
            a = math.radians(ang)
            r = R - ring_w / 2
            flowers = flowers + makers.picture("flower", D * f).translate((r * math.cos(a), r * math.sin(a)))
    return ring + bar + words + flowers, words, flowers


def charm_shape(kind, size, letter, font):
    """One charm `size` mm across: (the outline, what is raised on it)."""
    if kind == "initial":
        disc = makers.circle(size)
        ring = disc - disc.offset(-1.2, ROUND)
        ch = makers.centred(text2d.text_shape(letter or "A", font, size * 0.6))
        w, h = makers.size_of(ch)
        k = min(1.0, size * 0.62 / max(w, h, 1e-6))
        return disc, ring + ch.scale((k, k))
    pic = makers.picture(kind, size)
    return pic, pic.offset(-max(1.2, size * 0.08), ROUND) ^ CS()      # (nothing raised: one colour, softly rounded)


def add_charms(made, s, output, at_x):
    n, size, pick = int(s["charm_n"]), s["charm_size"], s["charm_pick"]
    letter = next((ch for ch in str(s["text"]) if ch.isalnum()), "A")
    pick_w = max(3.0, size * 0.14)
    for i in range(n):
        shape, top = charm_shape(s["charm_kind"], size, letter.upper(), s["font"])
        b = shape.bounds()
        strip = shape ^ CS.square((pick_w, b[3] - b[1] + 2)).translate((-pick_w / 2, b[1] - 1))
        top_y = (strip.bounds()[1] if not strip.is_empty() else b[1]) + pick_w
        outline = shape + stake(0.0, b[1], top_y, pick_w, pick)
        dx = at_x + i * (size + 8.0) + size / 2
        if output == "3d":
            t = 3.0
            if not top.is_empty():
                makers.raised(made, outline.translate((dx, 0)), top.translate((dx, 0)), t, 1.0, s["base_slot"], s["slot"])
                made.solids[-2] = (made.solids[-2][0], made.solids[-2][1], f"charm {i + 1}")
                made.solids[-1] = (made.solids[-1][0], made.solids[-1][1], f"charm {i + 1} letter")
            else:
                made.add(s["base_slot"], makers.soft_extrude(outline.translate((dx, 0)), t, 0.0, 1.0), f"charm {i + 1}")
        else:
            made.cut(outline.translate((dx, 0)))
            if not top.is_empty():
                made.cut(top.translate((dx, 0)), "engrave")
    made.notes.append(f"{n} matching charms on short picks ({pick:g} mm) for the side or top of the cake.")


def ring_topper(s, output):
    made = Made()
    allcs, words, flowers = ring_design(s)
    if words.is_empty():
        made.warnings.append("Type the words first.")
        return made
    D = s["width"]
    b = allcs.bounds()
    stake_w = max(4.0, D * 0.04)
    spots = [0.0] if int(s["stakes"]) == 1 else [-D * 0.18, D * 0.18]
    stakes = []
    for x in spots:
        strip = allcs ^ CS.square((stake_w, D)).translate((x - stake_w / 2, b[1] - 1))
        top = (strip.bounds()[1] if not strip.is_empty() else b[1]) + stake_w
        stakes.append(stake(x, b[1], top, stake_w, s["stake_mm"]))
    topper = makers.union(allcs, *stakes)
    if output == "3d":
        on_top = words + flowers
        if s["layered"]:
            makers.raised(made, topper, on_top, s["thick"], s["top_t"], s["base_slot"], s["slot"])
        else:
            made.add(s["slot"], makers.soft_extrude(topper, s["thick"], 0.0, makers.SOFT_LETTERS), "topper")
    else:
        made.cut(topper)
        made.cut(words, "score")
    made.notes.append(f"A ring {D:g} mm across with the words inside on a bar that holds every letter. Print it lying flat.")
    return made, topper.bounds()


def figure_topper(s, output, folder):
    from . import calibrate, finishing
    made = Made()
    if output != "3d":
        made.warnings.append("A figure topper is 3D printed only.")
        return made
    try:
        fig = finishing.sized(s["model"], folder, s["fig_h"])
        fig = finishing.floored(fig, 0.6)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    fb = fig.bounding_box()
    fw, fd = fb[3] - fb[0], fb[4] - fb[1]
    name = str(s["text"]).replace("\n", " ").strip()
    plate_w, plate_d, plate_t = max(fw + 12.0, 40.0), max(fd + 12.0, 26.0), 4.0
    words = CS()
    if name:
        words, _ = finishing.fitted_text(name, s["font"], CS.square((plate_w * 0.8, 10.0), True), 9.0, 4.0)
        if not words.is_empty():
            plate_d += 12.0
    oval = makers.rounded_rect(plate_w, plate_d, min(plate_w, plate_d) * 0.45)
    fy = (plate_d - fd) / 2 - 6.0 if name else 0.0                 # the figure stands at the back, the name in front of it
    fig = fig.translate((-(fb[0] + fb[3]) / 2, fy - (fb[1] + fb[4]) / 2, plate_t - 0.6))
    base = makers.soft_extrude(oval, plate_t, 0.0, 1.0)
    fit = float(calibrate.current().get("fit", 0.15))
    pin_d, pin_l = 5.0, s["stake_mm"]
    holes = [(-plate_w * 0.28, 0.0), (plate_w * 0.28, 0.0)]
    for x, y in holes:                                             # sockets for the pins, from underneath
        side = pin_d + 2 * fit                                     # (square, so the pin can't turn and prints flat)
        base = base - M.cube((side, side, plate_t - 1.2 + 0.01)).translate((x - side / 2, y - side / 2, -0.01))
    made.add(s["base_slot"], base, "base")
    made.add(s["fig_slot"], fig - base, "figure")
    if not words.is_empty():
        made.add(s["slot"], makers.soft_letters(words.translate((0, -(plate_d / 2) + 8.0)), 1.0, plate_t), "name")
    # the pins print lying down (stronger), a pointed end to push into the cake and a stub for the socket
    for i in range(2):
        pin = makers.poly([(0, -pin_d / 2), (pin_l - pin_d, -pin_d / 2), (pin_l, 0), (pin_l - pin_d, pin_d / 2), (0, pin_d / 2)])
        bar = makers.extrude(pin, pin_d).translate((plate_w / 2 + 8.0, -10.0 + i * (pin_d + 6.0), 0))
        made.add(s["base_slot"], bar, f"pin {i + 1}")
    made.notes.append(f"Your figure {s['fig_h']:g} mm tall on an oval base{' with the name in front' if name else ''}. Two pins "
                      "push into the sockets under the base (your printer's push fit) and into the cake.")
    made.notes.append("A figure from Tripo or Meshy may need supports under arms or a dress: let your slicer add them where it "
                      "says. The base and pins print flat with none.")
    made.view = "front"
    return made


def cake_topper(s, output, folder=None, bed=None):
    style = s.get("style", "words")
    if style == "figure":
        made = figure_topper(s, output, folder)
        right = max((sol.bounding_box()[3] for _, sol, _ in made.solids), default=0.0)
    elif style == "ring":
        got = ring_topper(s, output)
        if isinstance(got, Made):
            return got
        made, b = got
        right = b[2]
    else:
        made = makers.cake_topper(s, output)
        right = max((sol.bounding_box()[3] for _, sol, _ in made.solids), default=0.0) if output == "3d" else 0.0
        if output != "3d" and made.laser:
            right = max(c.bounds()[2] for _, c in made.laser)
    if s.get("charms") and not made.warnings:
        add_charms(made, s, output, right + 12.0)
    if output == "3d":
        made.notes.append(FOOD)
    return made


def _install():
    t = makers.TEMPLATES["cake_topper"]
    t["build"] = cake_topper
    t["needs_folder"] = True
    t["about"] = ("Words on one or two stakes, a ring frame with a name or age inside, or your own figure (a couple, a "
                  "character) on a base with a name. Matching charms for the side of the cake if you like.")
    old = [f for f in t["fields"] if f["key"] not in ("style",)]
    keep_words = {"stakes", "stake_mm", "layered", "border", "weight", "curve", "thick", "top_t", "width", "font", "text"}
    fields = [CHOICE("style", "Make", "words", STYLES),
              when(F("model", "Your figure (from Tripo or Meshy)", "model", "sample:sitter"), style=["figure"]),
              when(MM("fig_h", "Figure height", 90, 40, 180), style=["figure"])]
    for f in old:
        if f["key"] == "border":
            fields.append(when(f, style=["words"]))
        elif f["key"] in ("curve",):
            fields.append(when(f, style=["words"]))
        elif f["key"] in ("stakes", "layered", "weight", "width", "thick", "top_t"):
            fields.append(when(f, style=["words", "ring"]))
        else:
            fields.append(f)
    fields.insert(fields.index(next(f for f in fields if f["key"] == "stake_mm")) + 1,
                  when(CHECK("flowers", "Flowers on the ring", True), style=["ring"]))
    fields += [CHECK("charms", "Matching charms for the side of the cake", False),
               when(CHOICE("charm_kind", "Charms", "heart", CHARMS), charms=[True]),
               when(F("charm_n", "How many charms", "number", 4, min=1, max=10, step=1), charms=[True]),
               when(MM("charm_size", "Charm size", 28, 15, 60), charms=[True]),
               when(MM("charm_pick", "Charm pick length", 30, 15, 60), charms=[True]),
               when(SLOT("fig_slot", "Figure colour", 2), style=["figure"])]
    del keep_words
    t["fields"] = fields


_install()
