"""The maker library: earrings, bookmarks and wall clocks (more ornaments, tags and gifts)."""
from __future__ import annotations

import math

import manifold3d

from . import gifts, makers, text2d
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, centred, extrude, rounded_rect, size_of, union

ROUND = manifold3d.JoinType.Round
GIFTS_GROUP = "Ornaments, tags and gifts"       # gifts.GROUP, written out so this file loads in any order


# ----------------------------------------------------------------------------
# Earrings: a pair in a shape, with a hole for the hook and an optional cut-out
# ----------------------------------------------------------------------------
def teardrop(w, h):
    """A teardrop: pointed at the top (where the hook goes), round at the bottom."""
    pts = [(math.sin(t) * math.sin(t / 2) ** 1.3, math.cos(t)) for t in [2 * math.pi * k / 160 for k in range(160)]]
    return gifts.fitted(makers.poly(pts), w, h)


def rainbow(w, h):
    outer = makers.circle(w) ^ CS.square((w, w / 2)).translate((-w / 2, 0))
    inner = makers.circle(w * 0.45) ^ CS.square((w, w / 2)).translate((-w / 2, 0))
    return gifts.fitted((outer - inner).offset(-0.5, ROUND).offset(0.5, ROUND), w, h)


EARRING_SHAPES = {"teardrop": "Teardrop", "circle": "Circle", "heart": "Heart", "star": "Star", "rainbow": "Rainbow", "scalloped": "Scalloped",
                  "oval": "Oval", "leaf": "Leaf", "snowflake": "Snowflake"}


def earring_shape(kind, w, h):
    if kind == "teardrop":
        return teardrop(w, h)
    if kind == "circle":
        return makers.circle(min(w, h))
    if kind == "heart":
        return makers.heart(w, h)
    if kind == "star":
        return makers.star(w, h, 5, 0.5).offset(-0.4, ROUND).offset(0.4, ROUND)
    if kind == "rainbow":
        return rainbow(w, h)
    if kind == "scalloped":
        return makers.scalloped(w, h)
    if kind == "oval":
        return makers.oval(w, h)
    if kind == "leaf":
        a = makers.circle(h * 1.4).translate((h * 0.42, 0)) ^ makers.circle(h * 1.4).translate((-h * 0.42, 0))
        return gifts.fitted(a, w, h)
    if kind == "snowflake":
        return makers.picture("snowflake", h).offset(0.4, ROUND)
    return makers.circle(min(w, h))


def earrings(s, output):
    made = Made()
    w, h = s["width"], s["height"]
    shape = earring_shape(s["shape"], w, h)
    if s["cutout"] != "none":
        inner = shape.offset(-s["frame"], ROUND)
        if s["cutout"] == "open":
            shape = shape - inner
        elif s["cutout"] == "heart":
            ib = inner.bounds()
            shape = shape - makers.heart(size_of(inner)[0] * 0.6, size_of(inner)[1] * 0.55).translate(((ib[0] + ib[2]) / 2, (ib[1] + ib[3]) / 2))
        elif s["cutout"] == "star":
            ib = inner.bounds()
            shape = shape - makers.star(size_of(inner)[0] * 0.6, size_of(inner)[1] * 0.6, 5, 0.5).translate(((ib[0] + ib[2]) / 2, (ib[1] + ib[3]) / 2))
    b = shape.bounds()
    hole_r = s["hole_mm"] / 2
    strip = shape ^ CS.square((hole_r * 4, b[3] - b[1] + 2)).translate((-hole_r * 2, b[1] - 1))
    top = strip.bounds()[3] if not strip.is_empty() else b[3]
    if s["loop"]:
        shape = makers.with_loop(shape, "top", s["hole_mm"], wall=1.2)
    else:                                                     # the hole moves down until it's wholly inside with 1.2 mm round it
        y = top - hole_r - 1.2
        while y > b[1] and (CS.circle(hole_r + 1.2, 32).translate((0, y)) - shape).area() > 0.01:
            y -= 0.3
        shape = shape - CS.circle(hole_r, 32).translate((0, y))
    deco = earring_deco(s, shape, h)
    step = size_of(shape)[0] + 6
    pair = [(shape, deco), (shape.mirror((1, 0)).translate((step, 0)), (deco.mirror((1, 0)) if s["deco"] == "edge" else mirrored_spot(deco, shape)).translate((step, 0)))]
    if output == "3d":
        inlay = 0.6
        for i, (p, d) in enumerate(pair):
            body = extrude(p, s["thick"])
            if not d.is_empty():
                body = body - extrude(d, inlay + 0.01, s["thick"] - inlay)
            made.add(s["slot"], body, f"earring {i + 1}")
            if not d.is_empty():
                made.add(s["deco_slot"], extrude(d, inlay, s["thick"] - inlay), f"earring {i + 1} decoration")
        made.notes.append("A pair, printed flat" + (", with the decoration flush in the top in its own colour" if not deco.is_empty() else "")
                          + ". Add earring hooks and jump rings from a craft shop.")
    else:
        for p, d in pair:
            made.cut(p)
            if not d.is_empty():
                made.cut(d, "engrave")
        made.notes.append("A pair. Thin wood, acrylic or leather all work; add hooks and jump rings.")
    return made


def mirrored_spot(deco, shape):
    """The same picture or letter (not mirrored, so it reads right) in the matching spot on the mirrored earring."""
    if deco.is_empty():
        return deco
    b = deco.bounds()
    cx = (b[0] + b[2]) / 2
    return deco.translate((-2 * cx, 0))


def earring_deco(s, shape, h):
    """The decoration on the front: a coloured edge, a little picture or an initial (nothing on an open frame)."""
    kind = s["deco"]
    if kind == "none":
        return CS()
    if kind == "edge":
        return shape - shape.offset(-min(1.4, s["frame"] * 0.5), ROUND)
    if s["cutout"] != "none":
        return CS()
    room = shape.offset(-2.0, ROUND)
    if room.is_empty():
        return CS()
    rb = room.bounds()
    size = min(size_of(room)) * 0.55
    if kind == "picture":
        pic = makers.picture(s["picture"], size)
    else:
        from . import text2d
        pic = makers.centred(text2d.text_shape((s["initial"] or "M")[:2], s["font"], size * 0.8))
    pic = pic.translate(((rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2 - h * 0.06))
    return pic ^ room


# ----------------------------------------------------------------------------
# Bookmark: a name on a long tag, with a tassel hole
# ----------------------------------------------------------------------------
def bookmark(s, output):
    made = Made()
    W, L = s["width"], s["length"]
    shape = rounded_rect(W, L, min(W / 2 - 0.1, s["corner"]))
    if s["top"] == "point":
        shape = union(shape - CS.square((W, W)).translate((-W / 2, L / 2 - W / 2)),
                      makers.poly([(-W / 2, L / 2 - W / 2), (W / 2, L / 2 - W / 2), (0, L / 2)]))
    elif s["top"] == "arch":
        shape = union(shape - CS.square((W, W / 2)).translate((-W / 2, L / 2 - W / 2)), makers.circle(W).translate((0, L / 2 - W / 2)) ^ CS.square((W, W)).translate((-W / 2, L / 2 - W / 2)))
    hole = CS.circle(s["hole_mm"] / 2, 32).translate((0, L / 2 - max(s["hole_mm"], W * 0.3)))
    shape = shape - hole
    from .gifts import fit_inside, line_count
    text = makers.stacked(s["text"], s["font"], 20.0, 2.4)
    area = shape - CS.circle(s["hole_mm"] + 3, 32).translate((0, L / 2 - max(s["hole_mm"], W * 0.3)))
    if s["sideways"]:                                         # fit the words along the bookmark, then turn them to run up it
        turned = area.rotate(-90)
        text = fit_inside(text, turned, (-s["hole_mm"], 0, L * 0.75, W * 0.8), 3.0 + s["weight"], s["letter_mm"], line_count(s["text"])).rotate(90)
    else:
        text = fit_inside(text, area, (0, -s["hole_mm"], W * 0.8, L * 0.75), 3.0 + s["weight"], s["letter_mm"], line_count(s["text"]))
    text = makers.bolder(text, s["weight"])
    pic = makers.picture(s["picture"], W * 0.45) if s["picture"] != "none" else CS()
    if not pic.is_empty():
        pic = pic.translate((0, -L / 2 + W * 0.45))
        text = text - pic.offset(2.0, ROUND)
        text = union(text, pic)
    if output == "3d":
        made.add(s["base_slot"], makers.soft_extrude(shape, s["thick"], 0.0, makers.soft_under(shape, text, soft=0.6)), "bookmark")
        made.add(s["text_slot"], makers.soft_extrude(text, s["letters_t"], s["thick"], 0.4), "words")
        made.notes.append("Keep it thin (2 mm or less) so it sits flat in the book. Thread a tassel or ribbon through the hole.")
    else:
        made.cut(shape)
        made.cut(text, "engrave")
        made.notes.append("Thread a tassel or ribbon through the hole.")
    return made


# ----------------------------------------------------------------------------
# Wall clock: numbers round a face, with a hole for a standard clock movement
# ----------------------------------------------------------------------------
def wall_clock(s, output):
    made = Made()
    D = s["size"]
    face = makers.circle(D) if s["shape"] == "round" else makers.scalloped(D, D) if s["shape"] == "scalloped" else gifts.soft(CS.circle(D / 2, 6).rotate(30), D * 0.02)
    shaft = CS.circle(s["shaft_mm"] / 2 + 0.2, 48)
    marks = []
    R = D / 2 - s["margin"] - s["number_mm"] * 0.6
    for k in range(12):
        n = 12 if k == 0 else k
        ang = math.pi / 2 - k * math.pi / 6
        if s["numbers"] == "arabic" or (s["numbers"] == "quarters" and n in (12, 3, 6, 9)):
            g = centred(text2d.text_shape(str(n), s["font"], s["number_mm"]))
        elif s["numbers"] == "roman":
            g = centred(text2d.text_shape(["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"][k], s["font"], s["number_mm"]))
        else:
            g = CS.circle(s["number_mm"] * 0.18, 32) if s["numbers"] != "quarters" else CS.square((s["number_mm"] * 0.12, s["number_mm"] * 0.6), True).rotate(-k * 30)
        marks.append(g.translate((R * math.cos(ang), R * math.sin(ang))))
    art = union(*marks)
    if s["text"].strip():
        from .gifts import fit_inside, line_count
        words = makers.stacked(s["text"], s["font"], 20.0, 2.4)
        inside_ring = makers.circle(2 * (R - s["number_mm"] * 1.1))          # the words stay inside the ring of numbers
        band = CS.square((D, D * 0.18), True).translate((0, -D * 0.2)) ^ inside_ring
        words = fit_inside(words, band, (0, -D * 0.2, D * 0.5, D * 0.16), 0.5, s["number_mm"] * 0.8, line_count(s["text"]))
        art = union(art, words)
    hanger = CS.circle(3.0, 32).translate((0, D / 2 - s["margin"] * 0.5 - 6)) if s["hang"] else CS()
    body = face - shaft - hanger
    if output == "3d":
        made.add(s["base_slot"], makers.soft_extrude(body, s["thick"], 0.0, makers.soft_under(body, art)), "face")
        made.add(s["text_slot"], makers.soft_letters(art, s["letters_t"], s["thick"]), "numbers")
        made.notes.append(f"The middle hole fits a clock movement's {s['shaft_mm']:g} mm shaft (most are 7.5 to 8 mm). Check the shaft is long "
                          f"enough for a {s['thick']:g} mm face.")
    else:
        made.cut(body)
        made.cut(art, "engrave")
        made.notes.append(f"The middle hole fits a clock movement's {s['shaft_mm']:g} mm shaft (most are 7.5 to 8 mm).")
    return made


TEMPLATES = {
    "earrings": {
        "title": "Earrings", "group": GIFTS_GROUP, "outputs": ["3d", "laser"], "build": earrings,
        "about": "A pair of earrings: teardrop, circle, heart, star, rainbow, scalloped, oval, leaf or snowflake, plain or with a cut-out.",
        "fields": [CHOICE("shape", "Shape", "teardrop", EARRING_SHAPES), MM("width", "Width", 28, 8, 70), MM("height", "Height", 40, 10, 90),
                   CHOICE("cutout", "Cut-out", "none", {"none": "None", "open": "Open (a frame)", "heart": "A heart", "star": "A star"}),
                   MM("frame", "Frame width (open cut-out)", 3, 1.2, 10, step=0.2), CHECK("loop", "A loop on top (instead of a hole)", False),
                   MM("hole_mm", "Hook hole", 1.8, 1, 4, step=0.1), MM("thick", "Thickness (3D)", 2, 1, 4, step=0.2),
                   CHOICE("deco", "Decoration", "picture", {"none": "None", "edge": "A coloured edge", "picture": "A little picture", "letter": "An initial"}),
                   makers.when(CHOICE("picture", "Picture", "heart", {k: v for k, v in makers.PICTURES.items() if k != "none"}), deco=["picture"]),
                   makers.when(F("initial", "Initial", "text", "M"), deco=["letter"]), makers.when(FONT("Fredoka Bold"), deco=["letter"]),
                   SLOT("slot", "Filament", 2), SLOT("deco_slot", "Decoration colour", 1)]},
    "bookmark": {
        "title": "Bookmark", "group": GIFTS_GROUP, "outputs": ["3d", "laser"], "build": bookmark,
        "about": "A bookmark with a name or a short quote, a little picture if you like, and a hole for a tassel.",
        "fields": [TEXT("Mia", lines=True), FONT("Pacifico"), MM("width", "Width", 40, 20, 70), MM("length", "Length", 150, 80, 220),
                   CHOICE("top", "Top", "arch", {"arch": "Rounded", "point": "Pointed", "square": "Square"}), MM("corner", "Corner rounding", 5, 0, 20),
                   CHECK("sideways", "Words run up the bookmark", True), MM("letter_mm", "Biggest letters", 22, 5, 50), MM("weight", "Fatten the letters", 0.3, -1, 3, step=0.1),
                   CHOICE("picture", "Little picture", "heart", makers.PICTURES), MM("hole_mm", "Tassel hole", 5, 3, 10),
                   MM("thick", "Thickness (3D)", 1.6, 1, 3, step=0.2), MM("letters_t", "Words stand up (3D)", 0.6, 0.4, 2, step=0.2),
                   SLOT("base_slot", "Bookmark colour", 2), SLOT("text_slot", "Words colour", 1)]},
    "wall_clock": {
        "title": "Wall clock", "group": GIFTS_GROUP, "outputs": ["3d", "laser"], "build": wall_clock,
        "about": "A clock face with numbers (or Roman numerals, or dots), words if you like, and a hole for a standard clock movement.",
        "fields": [CHOICE("numbers", "Numbers", "arabic", {"arabic": "1 to 12", "roman": "Roman numerals", "quarters": "12, 3, 6, 9 and marks", "dots": "Dots"}),
                   FONT("Fredoka Bold"), MM("size", "Size across", 250, 100, 400), CHOICE("shape", "Shape", "round", {"round": "Round", "scalloped": "Scalloped", "hexagon": "Hexagon"}),
                   MM("number_mm", "Number height", 24, 8, 60), MM("margin", "Space round the edge", 12, 4, 40), TEXT("The Smiths", label="Words (optional)"),
                   MM("shaft_mm", "Clock movement shaft", 8, 5, 12, step=0.1), CHECK("hang", "A hanging hole", False),
                   MM("thick", "Face thickness (3D)", 4, 2, 8, step=0.5), MM("letters_t", "Numbers stand up (3D)", 1.2, 0.4, 4, step=0.2),
                   SLOT("base_slot", "Face colour", 1), SLOT("text_slot", "Numbers colour", 3)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
