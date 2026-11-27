"""Word in a shape: any word stretched to fill an animal's silhouette (or any outline), for laser cutting or 3D printing.

How it's built (like the layered wooden "word animals" makers sell):
- A **backing** cut to the animal's outline (dark wood, or the first filament), showing an even border all round.
- On top, **the word**: its letters stretched to the animal's body, so they're tall where the body is tall and small at the
  nose and tail end. The parts of the animal the letters don't reach (legs, tail, head, ears) are joined onto the nearest
  letter, so a stroke becomes a leg or a tail, the way makers draw them by hand. A part too far from any letter becomes
  its own piece.
- A thin, even **gap** between every piece shows the backing, so each letter reads.

The word is fitted to the body by an "envelope" stretch: across the body, each letter's top follows the body's top edge
and its bottom follows the bottom edge. The body is the silhouette with its thin parts (legs, tail) set aside, found by
rounding the shape off at about half its thickest width.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from scipy import ndimage

from . import makers
from .makers import CHECK, CHOICE, CS, MM, SLOT, F, Made, extrude, only, union, when

GROUP = "Names and text"
ROUND = manifold3d.JoinType.Round
M = manifold3d.Manifold


def silhouette_from(path, length):
    """The outline of the dark (or solid) shape in a picture, `length` mm long: its biggest shape, smoothed a little."""
    from PIL import Image, ImageOps
    from skimage import measure
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        a = np.asarray(im.convert("RGBA"))[:, :, 3] > 128
        g = np.asarray(im.convert("L"))
        solid = a if a.mean() < 0.97 else (g < 128)
    else:
        solid = np.asarray(im.convert("L")) < 128
    if solid.mean() > 0.6:                                     # a light shape on a dark background
        solid = ~solid
    k = max(1, max(solid.shape) // 900)
    solid = solid[::k, ::k]
    solid = ndimage.binary_opening(ndimage.binary_closing(solid, iterations=2), iterations=1)
    lab, n = ndimage.label(solid)
    if not n:
        return CS()
    sizes = ndimage.sum(solid, lab, range(1, n + 1))
    solid = lab == (int(np.argmax(sizes)) + 1)
    solid = ndimage.binary_fill_holes(solid)
    polys = []
    for c in measure.find_contours(np.pad(solid.astype(float), 2), 0.5):
        c = measure.approximate_polygon(c, 0.8)
        if len(c) >= 3:
            polys.append([(float(x), float(-y)) for y, x in c])
    if not polys:
        return CS()
    cs = CS(polys, manifold3d.FillRule.EvenOdd)
    w, h = makers.size_of(cs)
    s = length / max(w, h)
    cs = makers.centred(cs.scale((s, s)))
    return cs.offset(-0.6, ROUND, 2.0, 32).offset(0.6, ROUND, 2.0, 32)


def body_of(inner, pitch):
    """The animal's body: the silhouette with its thin parts (legs, tail, ears) rounded away. Returns (body, radius used)."""
    b = inner.bounds()
    xs = np.arange(b[0] - 2 * pitch, b[2] + 2 * pitch, pitch)
    ys = np.arange(b[1] - 2 * pitch, b[3] + 2 * pitch, pitch)
    inside = makers._raster(inner, xs, ys)
    thick = float(ndimage.distance_transform_edt(inside).max()) * pitch       # half the thickest width
    r = 0.55 * thick
    body = inner.offset(-r, ROUND, 2.0, 48).offset(r, ROUND, 2.0, 48)
    parts = body.decompose()
    if not parts:
        return inner, r
    return max(parts, key=lambda p: p.area()), r


def envelope(body, pitch):
    """Along the body: its x positions, and its smoothed bottom and top edges at each."""
    b = body.bounds()
    xs = np.arange(b[0], b[2] + pitch, pitch)
    ys = np.arange(b[1] - pitch, b[3] + pitch, pitch)
    inside = makers._raster(body, xs, ys)
    lo, hi, keep = [], [], []
    for i in range(inside.shape[1]):
        col = np.where(inside[:, i])[0]
        if len(col):
            lo.append(ys[col[0]])
            hi.append(ys[col[-1]])
            keep.append(xs[i])
    lo = ndimage.gaussian_filter1d(np.array(lo), 3.0 / pitch)
    hi = ndimage.gaussian_filter1d(np.array(hi), 3.0 / pitch)
    return np.array(keep), lo, hi


def _dense(poly, step):
    """A closed outline with extra points so it bends smoothly when stretched."""
    pts = np.asarray(poly, dtype=float)
    out = []
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        for k in range(n):
            out.append(a + (b - a) * k / n)
    return np.array(out)


STRETCH = 1.9          # letters may be at most this much taller than the font draws them (more and they stop reading)


def fit_word(word, font, body, pitch, spacing=0.0, margin=0.03):
    """The word's letters stretched into the body: [letter shapes] (each letter one shape, with its holes)."""
    from . import text2d
    plain = text2d.text_shape(word, font, 100.0, spacing=spacing)
    if plain.is_empty():
        return []
    tb = plain.bounds()
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    ex, lo, hi = envelope(body, pitch)
    # the word goes along the torso: the longest stretch where the body is at least two thirds of its fullest height
    # (a head or a narrow neck at either end becomes its own piece)
    tall = (hi - lo) >= 0.66 * float(np.max(hi - lo))
    best, run, start = (0, len(ex) - 1), 0, 0
    for i, ok in enumerate(tall):
        if ok:
            if run == 0:
                start = i
            run += 1
            if run > best[1] - best[0] + 1:
                best = (start, i)
        else:
            run = 0
    span0, span1 = ex[best[0]], ex[best[1]]
    pad = (span1 - span0) * margin
    x0, x1 = span0 + pad, span1 - pad
    letters = []
    for g in plain.decompose():
        polys = []
        for poly in g.to_polygons():
            d = _dense(poly, tw / 400.0)
            u = (d[:, 0] - tb[0]) / tw
            v = (d[:, 1] - tb[1]) / th
            X = x0 + u * (x1 - x0)
            ylo, yhi = np.interp(X, ex, lo), np.interp(X, ex, hi)
            most = STRETCH * th * (x1 - x0) / tw                 # the tallest a letter may be at this width
            mid, half = (ylo + yhi) / 2, np.minimum((yhi - ylo) / 2, most / 2)
            Y = (mid - half) + v * 2 * half
            polys.append([(float(a), float(b)) for a, b in zip(X, Y)])
        cs = CS(polys, manifold3d.FillRule.EvenOdd)
        if not cs.is_empty():
            letters.append(cs)
    return letters


def pieces_for(silhouette, word, font, border, gap, spacing=0.0, join=True, weight=None, fill=True):
    """Everything for one design: (backing outline, [top pieces], notes)."""
    notes = []
    inner = silhouette.offset(-border, ROUND, 2.0, 48)
    inner = union(*[p for p in inner.decompose() if p.area() > 1.0])
    if inner.is_empty():
        return silhouette, [], ["The border is too wide for this shape."]
    b = inner.bounds()
    pitch = max(0.3, max(b[2] - b[0], b[3] - b[1]) / 500.0)
    body, r = body_of(inner, pitch)
    letters = [cs ^ inner for cs in fit_word(word, font, body, pitch, spacing)]
    letters = [cs for cs in letters if cs.area() > 0.5]
    # chunkier letters: fattened in proportion to the body, each kept a gap clear of the letters before it
    bb = body.bounds()
    fat = min(2.0, 0.02 * (bb[3] - bb[1])) if weight is None else weight
    if fat > 0:
        grown = []
        for cs in letters:
            g = cs.offset(fat, ROUND, 2.0, 32) ^ inner
            if grown:
                g = g - union(*grown).offset(gap, ROUND, 2.0, 32)
            g = union(*[q for q in g.decompose() if q.area() > 0.5])
            if not g.is_empty():
                grown.append(g)
        letters = grown
    if not letters:
        return silhouette, [], ["Type a word to fill the shape."]
    # the parts of the animal the letters don't reach: legs, tail, head, ears (outside the body)
    taken = union(*letters).offset(gap, ROUND, 2.0, 32)
    leftover = inner - taken
    outside = leftover - body.offset(-0.5, ROUND, 2.0, 32)
    smallest = max(4.0, 0.004 * inner.area())
    parts = [p for p in outside.decompose() if p.area() > smallest]
    fillers = []
    if join:
        for part in parts:
            near = part.offset(gap * 2.5, ROUND, 2.0, 32)
            contact = [(near ^ cs).area() for cs in letters]
            k = int(np.argmax(contact)) if contact else -1
            # only thin parts (a leg, a tail, an ear) join a letter; a big one (a head) stays its own piece, so the
            # letter it touches still reads
            if k >= 0 and contact[k] > 0.05 and part.area() < 0.7 * letters[k].area():
                # the part becomes part of that letter: joined smoothly across the gap between them (a rounded closing),
                # kept clear of the other letters
                both = union(letters[k], part)
                c = gap * 2.0
                closed = both.offset(c, ROUND, 2.0, 32).offset(-c, ROUND, 2.0, 32)
                joined = union(both, closed ^ part.offset(c * 1.5, ROUND, 2.0, 32)) ^ inner     # (only round the join itself)
                others = union(*[cs for j, cs in enumerate(letters) if j != k])
                if not others.is_empty():
                    joined = joined - others.offset(gap, ROUND, 2.0, 32)
                if not joined.is_empty():
                    letters[k] = joined                   # (keep every bit: if the join didn't connect, the letter stays too)
            else:
                fillers.append(part)
    else:
        fillers = parts
    if fill:                                              # the spaces between the letters become pieces too
        taken = union(*letters, *fillers).offset(gap, ROUND, 2.0, 32)
        spaces = inner - taken
        fillers += [q for q in spaces.decompose() if q.area() > smallest and not q.offset(-0.9, ROUND).is_empty()]
    # every piece shrunk by half the gap, so neighbours are a gap apart
    out = []
    for cs in letters + fillers:
        piece = cs.offset(-gap / 2, ROUND, 2.0, 32) ^ inner.offset(-0.01, ROUND)
        for p in piece.decompose():
            if p.area() > 2.0:
                out.append(p)
    if r < 3:
        notes.append("This shape is very thin, so the letters come out small. A chunkier animal works better.")
    return silhouette, out, notes


# ----------------------------------------------------------------------------
# A black-and-white design (ChatGPT draws it): white pieces, black gaps and background
# ----------------------------------------------------------------------------
def design_pieces(path, length):
    """The white pieces of a black-and-white design picture, `length` mm long: [pieces]. Anything white that touches the
    picture's edge is background (so a design on a white background works too)."""
    from PIL import Image, ImageOps
    from skimage import measure
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    g = np.asarray(im)
    k = max(1, max(g.shape) // 1400)
    g = g[::k, ::k]
    white = g > 128
    lab, n = ndimage.label(white)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    if not n:
        return []
    sizes = ndimage.sum(white, lab, range(1, n + 1))
    keep = [i + 1 for i in range(n) if (i + 1) not in edge and sizes[i] > 0.0004 * white.size]
    if not keep:
        return []
    ys, xs = np.nonzero(np.isin(lab, keep))
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    s = length / span
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    pieces = []
    for i in keep:
        m = np.pad(lab == i, 2)
        polys = []
        for c in measure.find_contours(m.astype(float), 0.5):
            c = measure.approximate_polygon(c, 0.7)
            if len(c) >= 3:
                polys.append([(float((x - 2 - cx) * s), float(-(y - 2 - cy) * s)) for y, x in c])
        if polys:
            cs = CS(polys, manifold3d.FillRule.EvenOdd)
            cs = cs.offset(-0.25, ROUND, 2.0, 32).offset(0.25, ROUND, 2.0, 32)       # (smooth the picture's pixel steps)
            if cs.area() > 1.0:
                pieces.append(cs)
    return pieces


def outline_of(pieces, gap):
    """The design's whole outline: the pieces with the gaps between them filled in."""
    c = gap * 1.5 + 0.5
    from .relief import _filled
    whole = union(*pieces).offset(c, ROUND, 2.0, 48).offset(-c, ROUND, 2.0, 48)
    return _filled(union(*[q for q in whole.decompose() if q.area() > 1.0]))      # (solid inside: a backing has no holes)


def thin_parts(pieces, smallest):
    """How many pieces have parts thinner than `smallest` mm (weak, or burnt away)."""
    n = 0
    for q in pieces:
        opened = q.offset(-smallest / 2, ROUND, 2.0, 24).offset(smallest / 2, ROUND, 2.0, 24)
        if opened.area() < 0.9 * q.area():
            n += 1
    return n


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
HOW = {"design": "ChatGPT designs it (a black-and-white picture)", "auto": "Fit my word into a silhouette"}
TOPS = {"flat": "Flat with soft edges", "rounded": "Rounded", "puffy": "Puffy"}


def word_shape(s, output, folder=None, bed=None):
    from .pictures import picture_file
    made = Made()
    path = picture_file(s, folder, made)
    L, border, gap = s["length"], s["border"], s["gap"]
    if s["how"] == "design":
        pieces = design_pieces(path, L - 2 * border)
        if not pieces:
            made.warnings.append("I couldn't find the white pieces in that picture. It needs white pieces on black (or black "
                                 "lines on white).")
            return made
        if s["gap"] > 0.05:                                    # widen the picture's gaps to at least the gap asked for
            pieces = [q.offset(-max(0.0, gap - 1.0) / 2, ROUND, 2.0, 32) for q in pieces]
            pieces = [q for q in pieces if q.area() > 1.0]
        inner = outline_of(pieces, gap)
        silhouette = inner.offset(border, ROUND, 2.0, 48)
        notes = []
        made.notes.append("Designed by ChatGPT: check the word is spelt the way you want before you cut. If it isn't, draw it again.")
    else:
        sil = silhouette_from(path, L)
        if sil.is_empty():
            made.warnings.append("I couldn't find a shape in that picture. Use a solid dark silhouette on a light background.")
            return made
        silhouette, pieces, notes = pieces_for(sil, s["text"], s["font"], border, gap, join=s["join"])
        if not pieces:
            made.warnings += notes or ["Type a word to fill the shape."]
            return made
    made.notes += notes
    smallest = 2.5 if output == "laser" else 1.6
    thin = thin_parts(pieces, smallest)
    if thin:
        made.warnings.append(f"{thin} piece{'s have' if thin > 1 else ' has'} parts thinner than {smallest:g} mm, which "
                             + ("may burn away or snap." if output == "laser" else "print weakly.")
                             + " Make it bigger, or the gap smaller.")
    b = silhouette.bounds()
    w, h = b[2] - b[0], b[3] - b[1]
    if output == "laser":
        made.cut(silhouette)                                   # sheet 1: the backing
        if s["guide"]:
            made.cut(union(*pieces).offset(0.0), "score")      # (where the pieces go, lightly scored)
        shift = w + 10
        for q in pieces:                                       # sheet 2: the top pieces, cut in place
            made.cut(q.translate((shift, 0)))
        made.notes.append(f"Two sheets, side by side: the backing ({w:.0f} x {h:.0f} mm) in dark wood, and the {len(pieces)} top "
                          f"pieces in light wood, cut where they go so you can lift them straight across. Use 3 mm plywood "
                          "(1/8 in): walnut or stained birch for the backing, maple for the top. Glue each piece on (wood glue or "
                          "a thin CA glue)" + (", using the scored lines on the backing to place them." if s["guide"] else "."))
        made.notes.append(f"The gaps between pieces are {gap:g} mm and the border {border:g} mm; your laser's beam widens them a little.")
        return made
    # 3D: a backing slab in one colour, the pieces standing on it in another
    from . import relief
    base = relief._L(what="shape", profile="rounded", height=s["base_t"], edge=min(0.8, s["base_t"] / 2), slot=s["base_slot"])
    top = relief._L(what="shape", profile=s["top"], height=s["top_t"], edge=min(0.8, s["top_t"] / 2), mode="raise",
                    slot=s["top_slot"])
    top["_glyphs"] = pieces
    solid, parts, _, _ = relief.build([base, top], "Fredoka Bold", given=[silhouette, union(*pieces)])
    if solid.is_empty():
        made.warnings.append("That couldn't be made. Try it bigger.")
        return made
    for slot, part in parts:
        made.add(slot, part, "backing" if slot == s["base_slot"] else "letters and pieces")
    made.view = 0.55
    made.notes.append(f"It's {w:.0f} x {h:.0f} mm. Print it flat, face up, with no supports: the backing in a dark colour, the "
                      f"letters in a light one (with one nozzle, swap filament at {s['base_t']:g} mm).")
    return made


TEMPLATES = {
    "word_shape": {
        "title": "Word in an animal", "group": GROUP, "outputs": ["laser", "3d"], "build": word_shape, "needs_folder": True,
        "about": "Any word shaped into any animal (or any outline): the letters fill the shape, a stroke becomes a leg or a tail, "
                 "on a dark backing with an even border. Two layers of wood for the laser, or two colours for the printer.",
        "picture_style": ("A flat black-and-white cut-file design for a two-layer laser-cut piece, our own original design. Pure white "
                          "shapes on a pure solid black background, nothing else: no grey, no shading, no outlines, no texture. The "
                          "word in chunky, rounded, retro letters, stretched and bent so the word fills the whole silhouette of the "
                          "animal, side view: letter strokes become its legs, tail, head and ears; leftover parts of the body are "
                          "separate white pieces. Every white piece is separated from the next by a thin, even black gap, so each "
                          "letter reads clearly. Spell the word exactly. The animal fills most of the picture."),
        "fields": [CHOICE("how", "How it's designed", "design", HOW),
                   F("picture", "The design (or the animal's silhouette)", "picture", "sample:wordshape_cat"),
                   when(F("text", "Word", "text", "LUCKY"), how=["auto"]),
                   when(F("font", "Font", "font", "Cherry Bomb One"), how=["auto"]),
                   when(CHECK("join", "Let letters stretch into legs and tails", True), how=["auto"]),
                   MM("length", "Size (longest side)", 160, 60, 600, step=5),
                   MM("border", "Border round the outside", 3.0, 1.0, 10.0, step=0.5),
                   MM("gap", "Gap between pieces", 1.2, 0.6, 4.0, step=0.1),
                   only(CHECK("guide", "Score where the pieces go on the backing", True), "laser"),
                   only(CHOICE("top", "The letters' tops", "rounded", TOPS), "3d"),
                   only(MM("base_t", "Backing thickness", 2.0, 1.2, 6.0, step=0.2), "3d"),
                   only(MM("top_t", "Letters stand up by", 1.4, 0.6, 6.0, step=0.2), "3d"),
                   SLOT("base_slot", "Backing colour", 3), SLOT("top_slot", "Letters colour", 1)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()


# ----------------------------------------------------------------------------
# ChatGPT draws the design, then reads its own word back (image AIs often misspell lettering), and redraws if it's wrong
# ----------------------------------------------------------------------------
SPELL_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["intended", "reads", "weak_letters", "matches"],
                "properties": {"intended": {"type": "string"}, "reads": {"type": "string"},
                               "weak_letters": {"type": "array", "items": {"type": "string"}}, "matches": {"type": "boolean"}}}


def read_back(request, picture, ask):
    """What the person asked to be spelt, what the letters in the picture actually spell, and whether they match."""
    prompt = ("A person asked for a picture with this request: \"" + request.strip()[:300] + "\". The picture shows a word made of "
              "white letters shaped into an animal. 1) intended: the exact word (or words) the person wants spelt, in capitals. "
              "2) reads: exactly what the letters in the picture spell, in capitals, read left to right, letter by letter - "
              "count a letter only if it is clearly there and would be recognised (a very thin or missing stroke does not count). "
              "3) weak_letters: any letter that is much thinner, smaller or fainter than the others, or easy to miss (it would "
              "snap or burn away when cut), each as its letter; empty if every letter is bold and clear. "
              "4) matches: true only if reads is exactly intended and there are no weak letters.")
    a = ask(prompt, SPELL_SCHEMA, 300, pictures=[picture])
    intended, reads = str(a.get("intended", "")).strip().upper(), str(a.get("reads", "")).strip().upper()
    weak = [str(w).strip().upper() for w in a.get("weak_letters", []) if str(w).strip()]
    if weak and intended == reads:
        reads = reads + " (with a weak " + ", ".join(weak) + ")"
    return intended, reads, bool(a.get("matches")) and intended == reads and not weak


def draw_checked(subject, folder, style, start_from, draw, ask, tries=3):
    """Draw the design, read the word back, and draw again (telling ChatGPT what went wrong) until it's spelt right or
    `tries` drawings are used. Returns (picture name, a plain sentence about the spelling)."""
    from pathlib import Path
    style_now = style
    name, said = None, ""
    for n in range(tries):
        name = draw(subject, folder, style=style_now, start_from=start_from if n == 0 else None)
        try:
            intended, reads, ok = read_back(subject, Path(folder) / "pictures" / name, ask)
        except ValueError:
            return name, "I couldn't check the spelling this time: please check the word yourself before you cut."
        if ok:
            return name, (f"Checked: it spells {reads}." if n == 0 else
                          f"Checked: it spells {reads} (the first {'try' if n == 1 else f'{n} tries'} didn't, so ChatGPT drew it again).")
        said = f"It still reads \"{reads}\" instead of \"{intended}\" after {n + 1} tries."
        style_now = ((style or "") + f" IMPORTANT: the word must read exactly '{intended}', letter by letter. The last drawing "
                     f"read '{reads}'. Make every letter of {intended} clearly there, full height, bold and separate, in the right order.")
    return name, said + " Press Draw it to try again, or use the silhouette way and type the word."
