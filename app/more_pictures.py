"""The maker library: layered pictures and papel picado banners (the picture lampshade is in lampshade.py).

- Layered picture: a picture or drawing in stacked layers, one colour each: printed in colours, or cut from wood and
  glued in a stack (each piece has its number engraved where the next layer hides it).
- Papel picado: Mexican-style cut paper flags, a letter or word on each, with patterns and a fold for the string.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from . import makers, puzzle
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, extrude, only, rounded_rect, union, when

PICTURES_GROUP = "Pictures and photos"
GIFTS_GROUP = "Ornaments, tags and gifts"
ROUND = manifold3d.JoinType.Round
M = manifold3d.Manifold


def _clean(cs, smallest=4.0):
    """Drop crumbs (pieces too small to cut or print) and soften jaggies."""
    if cs.is_empty():
        return cs
    cs = cs.offset(-0.2, ROUND).offset(0.2, ROUND)
    keep = [p for p in cs.decompose() if p.area() >= smallest]
    return union(*keep) if keep else CS()


# ----------------------------------------------------------------------------
# Layered picture
# ----------------------------------------------------------------------------
def _filled(cs):
    """A shape with its holes filled in."""
    outers = [q for q in cs.to_polygons() if makers.poly(q).area() > 0 and _ccw(q)]
    return makers.CS(outers, manifold3d.FillRule.NonZero) if outers else cs


def _ccw(q):
    q = np.asarray(q)
    return float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])) > 0


def layered_stack(s, folder, made):
    """The stack's pieces: [(colour index in the picture, level, piece)], level 1 the base. Every colour sits on the base,
    except parts that sit inside another colour (a nose on a face), which go up a level on top of it."""
    from .pictures import worked_out
    a = worked_out(s, folder, made, s["size"], s["colours"])
    regions, rgb = a["regions"], a["rgb"]
    outline = a["outline"]
    areas = [r.area() for r in regions]
    order = sorted(range(len(regions)), key=lambda i: -areas[i])
    dark = [i for i in order if np.mean(rgb[i]) < 80]
    bottom = dark[0] if dark else order[0]              # the lines show between the pieces above, if there are lines
    pieces = [(bottom, 1, _clean(outline.offset(s["border"], ROUND) if s["border"] > 0 else outline))]
    # each colour's separate parts are separate pieces; a part inside another colour's part goes on top of it
    parts = []
    for i in order:
        if i == bottom:
            continue
        for q in _clean(regions[i] ^ outline, 6.0).decompose():
            parts.append([i, q, _filled(q), None])
    for k, (i, q, f, _) in enumerate(parts):
        hosts = [j for j, (i2, q2, f2, _) in enumerate(parts) if j != k and i2 != i and f2.area() > f.area()
                 and (q.offset(-0.3, ROUND) - f2).is_empty()]
        if hosts:
            parts[k][3] = min(hosts, key=lambda j: parts[j][2].area())
    def level(k, depth=0):
        h = parts[k][3]
        return 2 if h is None or depth > 6 else min(4, level(h, depth + 1) + 1)
    for k, (i, q, f, host) in enumerate(parts):
        under = [parts[j][1] for j in range(len(parts)) if _is_above(parts, j, k)]
        piece = union(q, *under) ^ f if under else q          # filled in underneath whatever sits on it
        if piece.area() >= 8.0:                          # smaller than about 3 x 3 mm is too fiddly to cut or glue
            pieces.append((i, level(k), piece))
    pieces.sort(key=lambda p: p[1])
    return pieces, a


def _is_above(parts, j, k):
    """Whether part j sits (directly or higher up) on part k."""
    h, seen = parts[j][3], 0
    while h is not None and seen < 8:
        if h == k:
            return True
        h, seen = parts[h][3], seen + 1
    return False


def _hidden_spot(text, inside):
    """Somewhere the text fits wholly inside `inside` (so the next layer covers it), or None."""
    if inside.is_empty():
        return None
    b = inside.bounds()
    tb = text.bounds()
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    for fy in np.linspace(0.5, 0.1, 5).tolist() + np.linspace(0.55, 0.9, 4).tolist():
        for fx in (0.5, 0.35, 0.65, 0.2, 0.8):
            x = b[0] + (b[2] - b[0]) * fx - tw / 2 - tb[0]
            y = b[1] + (b[3] - b[1]) * fy - th / 2 - tb[1]
            moved = text.translate((x, y))
            if (moved - inside).is_empty():
                return moved
    return None


KEEPSAKE_FINISH = {"none": "Nothing", "hole": "A hole to hang it up", "keyring": "A keyring loop", "magnet": "A magnet in the back"}


def name_banner(name, font, width):
    """A ribbon banner `width` mm across with the name as big as it goes on its band: (outline, words), at the origin."""
    from . import cutters, gifts, text2d
    outline, band, _ = cutters.banner_outline(width)
    words = CS()
    if str(name or "").strip():
        cs = text2d.text_shape(str(name).strip(), font, 0.2 * width)
        room = band.offset(-max(1.6, 0.03 * width), ROUND)
        words = gifts.fit_inside(cs, room, (0.0, 0.03 * width, 0.62 * width, 0.22 * width), 0.8, 0.22 * width)
    return outline, words


def layered_picture(s, output, folder=None, bed=None):
    from . import finishing
    made = Made()
    pieces, a = layered_stack(s, folder, made)
    made.notes.extend(n for n in a["notes"] if n not in made.notes)
    colours = []
    for i, _, _ in pieces:
        if i not in colours:
            colours.append(i)
    slot_of = {i: n + 1 for n, i in enumerate(colours[:8])}
    made.palette = [a["palette"][i] for i in colours[:8]]
    finish = s.get("finish", "none")
    if finish == "none" and s.get("hang"):                    # (projects made before the finish choice)
        finish = "hole"
    if finish in ("hole", "keyring"):
        i0, l0, p0 = pieces[0]
        pieces[0] = (i0, l0, makers.with_loop(p0, "top", 5.0 if finish == "hole" else 4.5, wall=2.6 if finish == "keyring" else 2.4))
    # the name on a banner across the bottom, overlapping the picture, in its own colour, the words in the darkest colour
    banner = words = None
    name = str(s.get("name", "") or "").strip()
    if name:
        b = pieces[0][2].bounds()
        bw = (b[2] - b[0]) * 0.92
        banner, words = name_banner(name, s.get("font", "Luckiest Guy"), bw)
        at = ((b[0] + b[2]) / 2, b[1] + 0.12 * bw)
        banner, words = banner.translate(at), words.translate(at)
        if len(made.palette) < 8:
            made.palette.append("#FFF4DC")
            banner_slot = len(made.palette)
        else:
            banner_slot = 1
        darkest = min(colours[:8], key=lambda i: float(np.mean(a["rgb"][i])))
        words_slot = slot_of[darkest]
        if not words.is_empty() and makers.size_of(words)[1] < 4.0:
            made.warnings.append("The name is too small on its banner to print clearly: a bigger picture or a shorter name helps.")
    levels = max(lv for _, lv, _ in pieces)
    if output == "3d":
        t = s["layer_t"]
        base_t = t
        if finish in ("hole", "keyring"):
            base_t = max(t, 2.0)                              # a loop thinner than this snaps
        if finish == "magnet":
            md, mt = finishing.magnet_size(s.get("magnet", "10x2"))
            base_t = max(t, finishing.SEAL_SKIN + mt + 0.8)
        lift = base_t - t
        banner_solid = None
        if banner is not None:
            top = levels * t + lift
            banner_solid = makers.soft_extrude(banner, top + 0.8, 0.0, 0.5)
        for k, (i, lv, piece) in enumerate(pieces):
            if lv == 1:
                solid = extrude(piece, base_t, 0.0)
                if finish == "magnet":
                    spot = cutters_deepest(piece)
                    solid = solid - finishing.magnet_pocket(spot[0], spot[1], s.get("magnet", "10x2"), False)
            else:
                solid = extrude(piece, t, (lv - 1) * t + lift)
            if banner_solid is not None:
                solid = solid - banner_solid                  # (the banner takes the space it covers: no two colours in one place)
                bits = solid.decompose()
                if len(bits) > 1:                             # a crumb left poking out past the banner is dropped
                    most = max(q.volume() for q in bits)
                    solid = manifold3d.Manifold.compose([q for q in bits if q.volume() > 0.15 * most])
                if solid.is_empty():
                    continue
            made.add(slot_of.get(i, 8), solid, f"layer {lv} piece {k + 1}")
        if banner_solid is not None:
            made.add(banner_slot, banner_solid, "name banner")
            if not words.is_empty():
                made.add(words_slot, extrude(words, 0.8, top + 0.8), "name")
        made.notes.append(f"{levels} levels, {t:g} mm each: the base in filament 1, and each colour of the picture in its "
                          "own filament on top. It prints as one piece.")
        if lift > 0.01:
            made.notes.append(f"The base is {base_t:.1f} mm thick so the " + ("loop is strong." if finish != "magnet" else "magnet fits in the back."))
        if banner is not None:
            made.notes.append("The name banner across the bottom stands just above the picture, the name raised on it.")
        if finish == "magnet":
            finishing.magnet_notes(made, s.get("magnet", "10x2"), 1, False)
        if finish == "keyring":
            made.notes.append("A keyring loop at the top: a small keepsake (about 50 mm) makes a good keychain.")
    else:
        gap = 6.0
        x = 0.0
        for k, (i, lv, piece) in enumerate(pieces):
            b = piece.bounds()
            shift = (x - b[0], -b[1])
            made.cut(piece.translate(shift))
            # faint lines on each piece show where the pieces above it go
            above = [p for (_, lv2, p) in pieces if lv2 == lv + 1 and not (p ^ piece).is_empty()]
            if above:
                guide = union(*[p ^ piece for p in above])
                made.cut(guide.translate(shift), "score")
            x += (b[2] - b[0]) + gap
        if banner is not None:
            bb = banner.bounds()
            shift = (x - bb[0], -bb[1])
            made.cut(banner.translate(shift))
            if not words.is_empty():
                made.cut(words.translate(shift), "engrave")
            made.notes.append("The name banner is its own piece with the name engraved: glue it across the bottom last.")
        if finish == "magnet":
            made.notes.append("Glue a round magnet to the middle of the back.")
        names = ", ".join(f"{sum(1 for p in pieces if p[0] == i)} in {puzzle.colour_name(a['rgb'][i])}" for i in colours)
        made.notes.append(f"{len(pieces)} pieces ({names}). Cut each from wood or card in its colour (or paint them). Glue the "
                          f"pieces onto the base where the faint lines show, then any smaller pieces on top of those.")
    return made


def cutters_deepest(piece):
    from . import cutters
    return cutters.deepest(piece)[0]


# ----------------------------------------------------------------------------
# Papel picado
# ----------------------------------------------------------------------------
PATTERNS = {"flowers": "Flowers", "stars": "Stars", "hearts": "Hearts", "snowflakes": "Snowflakes", "diamonds": "Diamonds"}
EDGES = {"zigzag": "Zigzag", "scallops": "Scallops", "fringe": "Fringe", "straight": "Straight"}


def _small(pattern, size):
    if pattern == "diamonds":
        return makers.poly([(0, size / 2), (size / 2.6, 0), (0, -size / 2), (-size / 2.6, 0)])
    kind = {"flowers": "flower", "stars": "star", "hearts": "heart", "snowflakes": "snowflake"}[pattern]
    return makers.picture(kind, size)


def flag_outline(w, h, edge, depth=8.0):
    """The flag's shape: a rectangle with a fancy bottom edge, the top at y = h."""
    if edge == "straight":
        return CS.square((w, h))
    n = max(4, int(round(w / 15)))
    step = w / n
    pts = [(0, h), (0, depth)]
    for i in range(n):
        x0 = i * step
        if edge == "zigzag":
            pts += [(x0 + step / 2, 0), (x0 + step, depth)]
        elif edge == "scallops":
            for t in np.linspace(0, 1, 13)[1:]:
                pts.append((x0 + step * t, depth - depth * math.sin(math.pi * t)))
        else:                                            # fringe: tall thin tabs
            pts += [(x0 + step * 0.15, depth), (x0 + step * 0.15, 0), (x0 + step * 0.85, 0), (x0 + step * 0.85, depth), (x0 + step, depth)]
    pts.append((w, h))
    return makers.poly(pts)


def flag(word, s):
    """One flag: its outline, the holes to cut, the fold line, and where the string holes go (3D)."""
    w, h, fold = s["flag_w"], s["flag_h"], s["fold"]
    depth = 8.0
    body_top = h - fold
    outline = flag_outline(w, h, s["edge"], depth)
    margin = 7.0
    cuts = []
    # the word in a window: the letters stay (paper), the window round them is cut away
    area_w, area_h = w - 2 * margin - 16, body_top - depth - 2 * margin - 16
    letters = CS()
    if word.strip():
        raw = makers.bolder(makers.stacked(word, s["font"], 40.0, 4.0), 1.2)
        rb = raw.bounds()
        k = min(area_w / (rb[2] - rb[0]), area_h / (rb[3] - rb[1]), s["letter_mm"] / 40.0 * 40.0 / max(rb[3] - rb[1], 1e-6))
        letters = raw.scale((k, k))
        lb = letters.bounds()
        cx, cy = w / 2, depth + margin + 8 + area_h / 2
        letters = letters.translate((cx - (lb[0] + lb[2]) / 2, cy - (lb[1] + lb[3]) / 2))
        lb = letters.bounds()
        window = rounded_rect(lb[2] - lb[0] + 12, lb[3] - lb[1] + 12, 6).translate(((lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2))
        wb = window.bounds()
        bar = CS.square((wb[2] - wb[0] + 2, 2.4)).translate((wb[0] - 1, lb[1] - 0.6))      # the letters stand on a line
        keep = letters + bar
        # anything left floating (the dot of an i, say) gets a thin tie up to the window's top
        ties = []
        for part in keep.decompose():
            if (part ^ bar).is_empty():
                pb = part.bounds()
                ties.append(CS.square((1.6, wb[3] - pb[1] + 1)).translate(((pb[0] + pb[2]) / 2 - 0.8, pb[1] + 0.5)))
        keep = union(keep, *ties) ^ window.offset(0.5)
        cut = _clean(window - keep, 2.0)
        cuts.append(cut)
        clear = window.offset(4.0, ROUND)
    else:
        clear = CS()
    # a border of little shapes, and bigger ones in the corners
    small = _small(s["pattern"], 6.0)
    inner = CS.square((w - 2 * margin, body_top - depth - 2 * margin)).translate((margin, depth + margin))
    edge_pts = []
    nxs = max(3, int((w - 2 * margin) / 11))
    nys = max(3, int((body_top - depth - 2 * margin) / 11))
    for i in range(nxs + 1):
        x = margin + 3 + (w - 2 * margin - 6) * i / nxs
        edge_pts += [(x, depth + margin + 3), (x, body_top - margin - 3)]
    for j in range(1, nys):
        y = depth + margin + 3 + (body_top - depth - 2 * margin - 6) * j / nys
        edge_pts += [(margin + 3, y), (w - margin - 3, y)]
    border = [small.translate(p) for p in edge_pts]
    big = _small(s["pattern"], 14.0)
    corners = [big.translate((x, y)) for x in (margin + 16, w - margin - 16) for y in (depth + margin + 16, body_top - margin - 16)]
    deco = [c for c in border + corners if (c ^ clear).is_empty() and (c - inner.offset(-1.0)).is_empty()]
    if deco:
        cuts.append(union(*deco))
    holes = union(*cuts) if cuts else CS()
    return outline, holes, (0, body_top, w, body_top)


def papel_picado(s, output):
    made = Made()
    text = s["text"].replace("\r", "")
    words = [c for c in text.replace("\n", "").replace(" ", "")] if s["each"] == "letter" else [ln for ln in text.split("\n") if ln.strip()]
    if not words:
        words = [""]
    words = words[:16]
    w, h = s["flag_w"], s["flag_h"]
    gap = 6.0
    for n, word in enumerate(words):
        outline, holes, fold = flag(word, s)
        x = n * (w + gap)
        if output == "3d":
            body = outline - holes
            body = body - CS.square((w, s["fold"] + 1)).translate((0, h - s["fold"]))          # no fold: string holes instead
            body = union(body, CS.square((w, 10)).translate((0, h - s["fold"] - 10)))
            for hx in (8, w - 8):
                body = body - makers.circle(4.0).translate((hx, h - s["fold"] - 5))
            made.add(s["slot"] if n % 2 == 0 else s["slot2"], extrude(body.translate((x, 0)), s["thick"]), f"flag {n + 1}")
        else:
            made.cut(outline.translate((x, 0)))
            if not holes.is_empty():
                made.cut(holes.translate((x, 0)))
            made.cut(CS.square((w, 0.2)).translate((x, fold[1] - 0.1)), "score")
    if output == "3d":
        made.notes.append(f"{len(words)} flags, {s['thick']:g} mm thick: thread a string through the two holes at the top of each.")
    else:
        made.notes.append(f"{len(words)} flags. Cut them from tissue paper, card or thin wood. Fold along the blue line over a "
                          "string and glue the flap down.")
    return made


TEMPLATES = {
    "layered_picture": {
        "title": "Layered picture", "group": PICTURES_GROUP, "outputs": ["3d", "laser"], "build": layered_picture, "needs_folder": True,
        "about": "A picture or drawing in stacked layers, a colour each, on a backing that follows its outline: a keepsake with a "
                 "name banner, a hole, a keyring loop or a magnet. Print it, or cut the layers from wood and glue them in a stack.",
        "fields": [F("picture", "Picture or drawing", "picture", "sample:rocket"), MM("size", "Size (longest side)", 120, 40, 400),
                   F("colours", "Layers (colours)", "number", 5, min=2, max=8, step=1), MM("border", "Edge round the bottom layer", 3, 0, 12),
                   F("name", "Name on a banner across the bottom (leave empty for none)", "text", ""),
                   F("font", "Banner font", "font", "Luckiest Guy"),
                   CHOICE("finish", "Finish", "none", KEEPSAKE_FINISH),
                   when(CHOICE("magnet", "Magnet", "10x2", {"10x2": "Round 10 x 2 mm", "10x3": "Round 10 x 3 mm", "12x3": "Round 12 x 3 mm"}), finish=["magnet"]),
                   only(MM("layer_t", "Each layer", 1.2, 0.6, 4, step=0.2), "3d"),
                   CHECK("no_white", "Leave out white parts (drawings)", False)]},
    "papel_picado": {
        "title": "Papel picado banner", "group": GIFTS_GROUP, "outputs": ["laser", "3d"], "build": papel_picado,
        "about": "Mexican-style cut paper flags with a letter or word on each, patterns round them, and a fold for the string.",
        "fields": [TEXT("FIESTA", label="Words", lines=True), CHOICE("each", "On each flag", "letter", {"letter": "One letter", "line": "One line of words"}),
                   FONT("Luckiest Guy"), MM("letter_mm", "Letter height", 45, 15, 120),
                   CHOICE("pattern", "Pattern", "flowers", PATTERNS), CHOICE("edge", "Bottom edge", "zigzag", EDGES),
                   MM("flag_w", "Flag width", 110, 60, 300), MM("flag_h", "Flag height", 150, 80, 400), MM("fold", "Fold for the string", 15, 8, 30),
                   only(MM("thick", "Thickness", 1.0, 0.6, 3, step=0.2), "3d"),
                   SLOT("slot", "Colour", 2), SLOT("slot2", "Second colour (every other flag)", 6)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
