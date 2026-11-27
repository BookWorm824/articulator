"""Text as exact flat shapes, from any font on this computer (the engine under the name and text templates).

  fonts()        every font installed, by name, found once and remembered
  text_shape()   words -> one flat shape (a manifold3d CrossSection, in mm), lines centred, letters a chosen height
  joined()       make a name one piece: squeeze the letters together until they touch, and tie on loose dots
  bridge()       join a loose bit (an i's dot, an accent) to the rest with a short rounded bar

Everything is offline: the fonts are read straight from the font files with fontTools.
"""
from __future__ import annotations

import functools
import json
import os
import threading
from functools import lru_cache
from pathlib import Path

import manifold3d
import numpy as np

MY_FONTS = Path(__file__).resolve().parent.parent / "my_fonts"     # fonts you add yourself (ones you have bought)
BUILT_IN = Path(__file__).resolve().parent / "fonts"                 # free fonts that come with Articulator (licences inside)
FONT_DIRS = [MY_FONTS, BUILT_IN, Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
             Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"]
CACHE = Path(__file__).resolve().parent.parent / "fonts_found.json"
# a few good ones to list first: bold for signs and keychains, scripts for joined-up names
POPULAR = ["Luckiest Guy", "Cherry Bomb One", "Fredoka Bold", "Lilita One", "Titan One", "Chewy", "Bubblegum Sans", "Sniglet ExtraBold",
           "Bangers", "Rubik Bubbles", "Fredoka SemiBold", "Cooper Black", "Gill Sans Ultra Bold", "Showcard Gothic", "Arial Rounded MT Bold",
           "Arial Black", "Bahnschrift",
           "Poppins Bold", "Poppins SemiBold", "Bebas Neue", "Alfa Slab One", "Abril Fatface", "DM Serif Display", "Playfair Display SC Bold",
           "Pacifico", "Lobster", "Dancing Script Bold", "Dancing Script", "Great Vibes", "Sacramento", "Satisfy", "Kaushan Script", "Caveat Brush",
           "Segoe Script Bold", "Magneto Bold", "Brush Script MT Italic", "Freestyle Script", "Kunstler Script", "Edwardian Script ITC"]
STEPS = 12            # line pieces per curve: smooth at name sizes, quick to build
_FONT_LOCK = threading.RLock()      # a font file is read bit by bit as letters are needed, and that can't happen twice at once


def _one_at_a_time(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        with _FONT_LOCK:
            return fn(*a, **k)
    return run


def _font_files():
    for d in FONT_DIRS:
        if d.is_dir():
            for f in d.iterdir():
                if f.suffix.lower() in (".ttf", ".otf", ".ttc"):
                    yield f


def fonts():
    """{font name: [file, index in the file]} for every font found, regular faces first. Remembered in fonts_found.json."""
    files = sorted(_font_files())
    stamp = sum(int(f.stat().st_mtime) for f in files) + len(files)
    if CACHE.exists():
        try:
            data = json.loads(CACHE.read_text(encoding="utf-8"))
            if data.get("stamp") == stamp:
                return data["fonts"]
        except (ValueError, KeyError):
            pass
    from fontTools.ttLib import TTCollection, TTFont
    out = {}
    for f in files:
        try:
            faces = TTCollection(str(f), lazy=True).fonts if f.suffix.lower() == ".ttc" else [TTFont(str(f), lazy=True)]
        except Exception:                                # noqa: BLE001 - a broken or unusual font file is skipped
            continue
        for i, font in enumerate(faces):
            try:
                name = font["name"].getBestFullName() or font["name"].getBestFamilyName()
                if "glyf" not in font and "CFF " not in font:
                    continue
            except Exception:                            # noqa: BLE001
                continue
            if name and name not in out:
                out[str(name)] = [str(f), i]
    CACHE.write_text(json.dumps({"stamp": stamp, "fonts": out}), encoding="utf-8")
    return out


def font_list():
    """Names for the page: your own fonts first, then the popular ones that are installed, then the rest A to Z."""
    have = fonts()
    mine = sorted(n for n, (f, _) in have.items() if Path(f).parent == MY_FONTS)
    first = [n for n in POPULAR if n in have and n not in mine]
    return mine + first + sorted(n for n in have if n not in first and n not in mine)


def my_font_names():
    have = fonts()
    return sorted(n for n, (f, _) in have.items() if Path(f).parent == MY_FONTS)


def add_font(file_name: str, data: bytes):
    """Keep a copy of a font file you own in Articulator's my_fonts folder. Returns the names of the fonts in it.
    The file is checked first: only real TrueType or OpenType fonts are kept. Your original file isn't touched."""
    from io import BytesIO

    from fontTools.ttLib import TTCollection, TTFont
    ending = Path(file_name).suffix.lower()
    if ending not in (".ttf", ".otf", ".ttc"):
        raise ValueError("That isn't a font file. Pick a .ttf or .otf file (a .zip from a font shop has these inside it: unzip it first).")
    try:
        faces = TTCollection(BytesIO(data)).fonts if ending == ".ttc" else [TTFont(BytesIO(data))]
        names = [str(f["name"].getBestFullName() or f["name"].getBestFamilyName()) for f in faces]
    except Exception:                                    # noqa: BLE001
        raise ValueError("I couldn't read that font file. It may be damaged, or a kind of font I can't use.") from None
    MY_FONTS.mkdir(exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_. " else "_" for ch in Path(file_name).name)
    target, n = MY_FONTS / safe, 2
    while target.exists():                              # never replace a font already there
        target, n = MY_FONTS / f"{Path(safe).stem}_{n}{ending}", n + 1
    target.write_bytes(data)
    _open.cache_clear()
    _hb.cache_clear()
    return names


@lru_cache(maxsize=16)
def _open(name):
    from fontTools.ttLib import TTFont
    have = fonts()
    if name not in have:
        name = next((n for n in POPULAR if n in have), next(iter(have)))
    file, index = have[name]
    return TTFont(file, fontNumber=index)


class _Flat:
    """A fontTools pen that turns a glyph's curves into straight-line outlines."""

    def __init__(self, glyphset):
        from fontTools.pens.basePen import BasePen

        outer = self

        class Pen(BasePen):
            def _moveTo(self, p):
                outer.contours.append([p])

            def _lineTo(self, p):
                outer.contours[-1].append(p)

            def _curveToOne(self, a, b, c):
                p0 = np.array(outer.contours[-1][-1], dtype=float)
                a, b, c = (np.array(x, dtype=float) for x in (a, b, c))
                for t in np.linspace(0, 1, STEPS + 1)[1:]:
                    u = 1 - t
                    outer.contours[-1].append(tuple(u ** 3 * p0 + 3 * u * u * t * a + 3 * u * t * t * b + t ** 3 * c))

            def _qCurveToOne(self, a, b):
                p0 = np.array(outer.contours[-1][-1], dtype=float)
                a, b = np.array(a, dtype=float), np.array(b, dtype=float)
                for t in np.linspace(0, 1, STEPS + 1)[1:]:
                    u = 1 - t
                    outer.contours[-1].append(tuple(u * u * p0 + 2 * u * t * a + t * t * b))

            def _closePath(self):
                pass

            _endPath = _closePath

        self.contours = []
        self.pen = Pen(glyphset)


@lru_cache(maxsize=16)
def _hb(name):
    """The same font, opened for HarfBuzz (the text shaper web browsers use), or None if it isn't available."""
    try:
        import uharfbuzz as hb
    except ImportError:
        return None
    have = fonts()
    if name not in have:
        name = next((n for n in POPULAR if n in have), next(iter(have)))
    file, index = have[name]
    face = hb.Face(hb.Blob.from_file_path(file), index)
    return hb.Font(face)


@_one_at_a_time
def _shaped(name, line, k):
    """One line set by HarfBuzz: [(letter shape at its place, pen position after it, is it a space)], in mm.
    Kerning pairs, ligatures and a script font's own joining forms are all used. Falls back to letter by letter."""
    font = _open(name)
    hbf = _hb(name)
    gs = font.getGlyphSet()
    out = []
    if hbf is None:
        x = 0.0
        for ch in line:
            glyph, adv = _glyph(font, ch)
            contours = [[(px * k + x, py * k) for px, py in c] for c in glyph]
            out.append((manifold3d.CrossSection(contours, manifold3d.FillRule.NonZero) if contours else manifold3d.CrossSection(), x, adv * k, ch.isspace()))
            x += adv * k
        return out
    import uharfbuzz as hb
    buf = hb.Buffer()
    buf.add_str(line)
    buf.guess_segment_properties()
    hb.shape(hbf, buf, {"kern": True, "liga": True, "calt": True, "clig": True})
    x = 0.0
    order = font.getGlyphOrder()
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        gname = order[info.codepoint] if info.codepoint < len(order) else ".notdef"
        flat = _Flat(gs)
        try:
            gs[gname].draw(flat.pen)
        except (KeyError, IndexError):                  # (a font missing a letter's outline: that letter is left blank)
            flat.contours = []
        ox, oy = x + pos.x_offset * k, pos.y_offset * k
        contours = [[(px * k + ox, py * k + oy) for px, py in c] for c in flat.contours if len(c) >= 3]
        space = info.cluster < len(line) and line[info.cluster].isspace()
        out.append((manifold3d.CrossSection(contours, manifold3d.FillRule.NonZero) if contours else manifold3d.CrossSection(), x, pos.x_advance * k, space))
        x += pos.x_advance * k
    return out


@_one_at_a_time
def _glyph(font, ch):
    """One letter: its outline contours in font units, and how far it moves the pen along."""
    cmap = font.getBestCmap() or {}
    name = cmap.get(ord(ch))
    if name is None:
        name = cmap.get(ord("?"), ".notdef")
    gs = font.getGlyphSet()
    flat = _Flat(gs)
    try:
        gs[name].draw(flat.pen)
        width = gs[name].width
    except (KeyError, IndexError):                      # (a font missing that outline: nothing drawn, no room taken)
        return [], 0
    return [c for c in flat.contours if len(c) >= 3], width


def _letters_or_say(font, font_name, text):
    """A symbol font (Marlett, Wingdings...) has pictures, not letters: say so plainly instead of failing."""
    cmap = font.getBestCmap() or {}
    wanted = [ch for ch in str(text) if not ch.isspace()]
    if wanted and not any(ord(ch) in cmap for ch in wanted):
        raise ValueError(f"The font '{font_name}' is made of symbols, not letters, so it can't write words. Pick another font.")


@_one_at_a_time
def _cap_height(font):
    os2 = font["OS/2"] if "OS/2" in font else None
    cap = getattr(os2, "sCapHeight", 0) if os2 else 0
    if not cap:
        contours, _ = _glyph(font, "H")
        cap = max((p[1] for c in contours for p in c), default=0) or font["head"].unitsPerEm * 0.7
    return float(cap)


def text_shape(text, font_name, letter_mm=20.0, spacing=0.0, line_gap=0.25, align="center"):
    """Words as one flat shape. letter_mm = how tall a capital letter is; spacing = extra room between letters, in
    fractions of the letter height (negative squeezes them together). Lines are stacked and centred.
    Returns a CrossSection with the middle of the text at (0, 0), or an empty one for no text."""
    font = _open(font_name)
    _letters_or_say(font, font_name, text)
    k = float(letter_mm) / _cap_height(font)
    lines = [ln for ln in str(text).replace("\r", "").split("\n")]
    pitch = letter_mm * (1 + line_gap) / 0.7 * 0.7 + letter_mm * line_gap      # one line height plus the gap
    pieces = []
    for row, line in enumerate(lines):
        shapes = []
        for n, (g, x0, adv, space) in enumerate(_shaped(font_name, line, k)):
            if not g.is_empty():
                shapes.append(g.translate((n * spacing * letter_mm, 0.0)))
        if not shapes:
            continue
        cs = manifold3d.CrossSection.batch_boolean(shapes, manifold3d.OpType.Add) if len(shapes) > 1 else shapes[0]
        if cs.is_empty():
            continue
        b = cs.bounds()
        width = b[2] - b[0]
        shift = -(b[0] + width / 2) if align == "center" else -b[0] if align == "left" else -b[2]
        pieces.append(cs.translate((shift, -row * pitch)))
    if not pieces:
        return manifold3d.CrossSection()
    whole = manifold3d.CrossSection.batch_boolean(pieces, manifold3d.OpType.Add) if len(pieces) > 1 else pieces[0]
    b = whole.bounds()
    return whole.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2))


def islands(cs):
    """The separate pieces of a flat shape, biggest first."""
    return sorted(cs.decompose(), key=lambda c: -c.area())


def bridge(a, b, width):
    """A short bar with rounded ends from the nearest point of shape a to the nearest point of shape b."""
    from scipy.spatial import cKDTree
    pa = np.vstack([np.asarray(p) for p in a.to_polygons()])
    pb = np.vstack([np.asarray(p) for p in b.to_polygons()])
    d, i = cKDTree(pb).query(pa)
    j = int(np.argmin(d))
    p, q = pa[j], pb[i[j]]
    r = width / 2
    ends = [manifold3d.CrossSection.circle(r, 24).translate(tuple(p)), manifold3d.CrossSection.circle(r, 24).translate(tuple(q))]
    return manifold3d.CrossSection.batch_hull(ends)


def _letters(line, font_name, k):
    """One line of text as separate letters, set by the shaper: [(shape at the letter's own origin, how far the pen moves, is it a space)]."""
    return [(g.translate((-x0, 0.0)) if not g.is_empty() else g, adv, space) for g, x0, adv, space in _shaped(font_name, line, k)]


def _touch(placed, nxt, x0, letter_mm, most):
    """How far left of its natural place (x0) the next letter must sit to just touch the letters before it.
    It moves in small steps and stops at the first touch, so letters that already touch don't move at all."""
    want = (letter_mm * 0.05) ** 2                      # a small overlap: enough to weld, not enough to swallow a letter
    for shift in np.arange(0.0, most + 1e-9, letter_mm * 0.01):
        if (placed ^ nxt.translate((x0 - shift, 0.0))).area() >= want:
            return shift
    return None


def joined(text, font_name, letter_mm=20.0, line_gap=0.25, dots="join", most_squeeze=0.15, bar="auto"):
    """A name as ONE piece, for cut-outs (cake toppers, script names, weld-and-score).
    1. Each letter is nudged towards the one before only until they just touch (letters that already touch stay put,
       and none moves more than most_squeeze of the letter height).
    2. If a line still isn't one piece, every letter is stood on a neat bar along the bottom of the line
       (bar="auto"); bar="always" adds it anyway, bar="never" leaves it off.
    3. Small loose bits (an i's dot, an accent) are tied on with a little bar (dots="join"), left off ("drop") or kept ("keep").
    Returns (shape, words): words say what was done, for the page."""
    font = _open(font_name)
    _letters_or_say(font, font_name, text)
    k = float(letter_mm) / _cap_height(font)
    words, rows, nudged, barred = [], [], 0, 0
    pitch = letter_mm * (1 + line_gap) + letter_mm * line_gap
    for row, line in enumerate(str(text).replace("\r", "").split("\n")):
        x, placed, line_cs = 0.0, None, None
        for cs, adv, space in _letters(line, font_name, k):
            if space or cs.is_empty():
                placed = None if space else placed           # a space starts a new word: don't squeeze across it
                x += adv
                continue
            if placed is not None:
                shift = _touch(placed, cs, x, letter_mm, most_squeeze * letter_mm)
                if shift:
                    x -= shift
                    nudged += 1
            here = cs.translate((x, 0.0))
            placed = here if placed is None else placed + here
            line_cs = here if line_cs is None else line_cs + here
            x += adv
        if line_cs is None:
            continue
        parts = islands(line_cs)
        big = [q for q in parts if q.area() >= parts[0].area() * 0.08]
        if bar == "always" or (bar == "auto" and len(big) > 1):
            b = line_cs.bounds()
            thick = letter_mm * 0.12
            line_cs = line_cs + manifold3d.CrossSection.square((b[2] - b[0] - letter_mm * 0.1, thick)).translate((b[0] + letter_mm * 0.05, -thick * 0.25))
            barred += 1
        rows.append((line_cs, row))
    if not rows:
        return manifold3d.CrossSection(), ["There are no letters to join."]
    shaped = []
    for line_cs, row in rows:
        b = line_cs.bounds()
        shaped.append(line_cs.translate((-(b[0] + b[2]) / 2, -row * pitch)))
    cs = shaped[0]
    for other in shaped[1:]:                             # lines under each other are tied together
        cs = cs + other + bridge(cs, other, letter_mm * 0.12)
    if nudged:
        words.append(f"{nudged} letter{'s were' if nudged != 1 else ' was'} nudged closer so the name joins up.")
    if barred:
        words.append("The letters stand on a bar along the bottom, so it cuts out as one piece.")
    parts = islands(cs)
    big = [q for q in parts if q.area() >= parts[0].area() * 0.08]
    if len(big) > 1:                                    # something still apart (a letter that doesn't reach the bottom)
        main = big[0]
        for other in big[1:]:
            main = main + other + bridge(main, other, letter_mm * 0.12)
        for q in parts:
            if q not in big:
                main = main + q
        cs = main
        words.append("A piece that didn't reach the others was joined with a small bar.")
        parts = islands(cs)
    small = parts[1:]
    if small:
        if dots == "drop":
            cs = parts[0]
            words.append(f"{len(small)} loose bit{'s' if len(small) != 1 else ''} (like an i's dot) left off.")
        elif dots == "join":
            main = parts[0]
            for s_ in small:
                main = main + s_ + bridge(main, s_, max(0.8, letter_mm * 0.08))
            cs = main
            words.append(f"{len(small)} loose bit{'s' if len(small) != 1 else ''} (like an i's dot) tied on with a small bar.")
    b = cs.bounds()
    return cs.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2)), words
