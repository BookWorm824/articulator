"""Laser helpers (Batch 8 of the maker plan): your own laser files (SVG or DXF) as the starting point.

  laser file to 3D print   the cut pieces pulled up to a thickness, engraving raised (or sunk), scoring as grooves
  resize for a thickness   a design made for one material made to fit another: scale it all, or just change the slots
  nesting                  lay the pieces onto sheets of your material, turned to fit, to waste less
  birdhouse ornament       (its own section below) laser pieces that glue together, or a 3D print

A laser file is read by colour, the way LightBurn does: red lines cut, blue lines score, filled areas engrave; any other
line colour is taken as a cut. Your files are never changed: a copy is kept in the project's laser_files folder.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import manifold3d
import numpy as np

from . import makers, text2d
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, extrude, when

M = manifold3d.Manifold

GROUP = "Laser helpers"
EVENODD = manifold3d.FillRule.EvenOdd
SAMPLES_DIR = Path(__file__).resolve().parent / "laser_samples"
SAMPLES = {"heart_tag": "Sample: heart tag", "stand": "Sample: slot-together stand (3 mm)",
           "ornaments": "Sample: six Christmas ornaments (55 mm, with hanging holes)"}
_NAME = r"[A-Za-z0-9_\- .()]+"
PX_MM = 25.4 / 96.0


# ----------------------------------------------------------------------------
# Your laser files: choosing, keeping and reading them
# ----------------------------------------------------------------------------
def choices(folder=None):
    out = []
    mine = Path(folder) / "laser_files" if folder else None
    if mine and mine.exists():
        for f in sorted([*mine.glob("*.svg"), *mine.glob("*.dxf")], key=lambda f: -f.stat().st_mtime):
            out.append({"name": f"file:{f.name}", "title": f.name})
    for k, words in SAMPLES.items():
        out.append({"name": f"sample:{k}", "title": words})
    return out


def file_path(value, folder=None):
    v = str(value or "").strip()
    if v.startswith("sample:"):
        p = SAMPLES_DIR / f"{v[7:]}.svg"
        return p if v[7:] in SAMPLES and p.exists() else None
    if v.startswith("file:") and folder:
        name = v[5:]
        if not re.fullmatch(_NAME, name) or name.startswith(".") or Path(name).suffix.lower() not in (".svg", ".dxf"):
            return None
        p = Path(folder) / "laser_files" / name
        return p if p.exists() else None
    return None


def title_of(value):
    v = str(value or "")
    return SAMPLES.get(v[7:], "sample").replace("Sample: ", "") if v.startswith("sample:") else v.split(":", 1)[-1]


def keep_file(folder, file_name, data: bytes) -> str:
    """Keep a copy of a laser file (SVG or DXF) in the project; never replaces one already there. Checks it reads."""
    ext = Path(str(file_name)).suffix.lower()
    if ext not in (".svg", ".dxf"):
        raise ValueError("I can read laser files saved as SVG or DXF. Save it as one of those and try again.")
    stem = re.sub(r"[^A-Za-z0-9_\- ]+", "", Path(str(file_name)).stem).strip()[:40] or "laser file"
    mine = Path(folder) / "laser_files"
    mine.mkdir(parents=True, exist_ok=True)
    name, n = f"{stem}{ext}", 2
    while (mine / name).exists():
        name, n = f"{stem}_{n}{ext}", n + 1
    (mine / name).write_bytes(data)
    try:
        found = read(mine / name)
    except ValueError:
        (mine / name).unlink(missing_ok=True)
        raise
    if found["cut"].is_empty() and found["engrave"].is_empty():
        (mine / name).unlink(missing_ok=True)
        raise ValueError("I couldn't find any closed shapes to cut in that file.")
    return name


def _role_of_colour(rgb, filled=False):
    if rgb is None:
        return None
    r, g, b = rgb
    if b > 150 and r < 100 and g < 120:
        return "score"
    if filled:
        return "engrave"
    return "cut"


def _close_up(paths, tol=0.05):
    """Join open line pieces end to end (a DXF often draws an outline as separate lines and arcs)."""
    closed = [p for p, c in paths if c]
    open_ = [list(p) for p, c in paths if not c and len(p) >= 2]
    changed = True
    while changed:
        changed = False
        for i in range(len(open_)):
            a = open_[i]
            if a is None:
                continue
            if math.dist(a[0], a[-1]) < tol and len(a) > 3:
                closed.append(a[:-1])
                open_[i] = None
                changed = True
                continue
            for j in range(len(open_)):
                b = open_[j]
                if i == j or b is None:
                    continue
                if math.dist(a[-1], b[0]) < tol:
                    a.extend(b[1:])
                elif math.dist(a[-1], b[-1]) < tol:
                    a.extend(reversed(b[:-1]))
                elif math.dist(a[0], b[-1]) < tol:
                    a[:0] = b[:-1]
                elif math.dist(a[0], b[0]) < tol:
                    a[:0] = list(reversed(b[1:]))
                else:
                    continue
                open_[j] = None
                changed = True
    return closed, [p for p in open_ if p]


def _read_svg(data):
    from svgelements import Path as SvgPath, Shape
    from . import drawing
    svg = drawing._parse(data)
    cuts, scores, fills = [], [], []
    for el in svg.elements():
        if not isinstance(el, Shape):
            continue
        try:
            path = SvgPath(el)
            path.reify()
        except Exception:
            continue
        fill, stroke = drawing._rgb(el.fill), drawing._rgb(el.stroke)
        for sub in path.as_subpaths():
            pts, closed = drawing._points(list(sub), 0.3 / PX_MM)
            pts = [(x * PX_MM, y * PX_MM) for x, y in pts]
            if len(pts) < 2:
                continue
            if fill is not None and closed and _role_of_colour(stroke) != "cut" and _role_of_colour(fill, True) == "engrave":
                fills.append(pts)
            elif stroke is not None or fill is not None:
                role = _role_of_colour(stroke) or "cut"
                (scores if role == "score" else cuts).append((pts, closed))
    return cuts, scores, fills


def _read_dxf(path):
    import ezdxf
    from ezdxf import path as ezpath
    try:
        doc = ezdxf.readfile(str(path))
    except Exception:
        raise ValueError("I couldn't read that DXF file. Try saving it again (R2010 or newer works well).") from None
    units = doc.header.get("$INSUNITS", 4)
    k = 25.4 if units == 1 else 10.0 if units == 5 else 1.0               # inches, centimetres, or millimetres
    cuts, scores, fills = [], [], []
    for e in doc.modelspace():
        kind = e.dxftype()
        layer = str(e.dxf.get("layer", "")).upper()
        colour = e.dxf.get("color", 256)
        if colour == 256:                                                   # "by layer"
            try:
                colour = doc.layers.get(e.dxf.layer).color
            except Exception:
                colour = 7
        role = "score" if (colour == 5 or "SCORE" in layer) else "engrave" if ("ENGRAVE" in layer or kind == "HATCH") else "cut"
        try:
            if kind == "HATCH":
                for p in ezpath.from_hatch(e):
                    pts = [(v.x * k, v.y * k) for v in p.flattening(0.05)]
                    if len(pts) >= 3:
                        fills.append(pts)
                continue
            p = ezpath.make_path(e)
        except Exception:
            continue
        pts = [(v.x * k, v.y * k) for v in p.flattening(0.05)]
        if len(pts) < 2:
            continue
        closed = p.is_closed or (len(pts) > 2 and math.dist(pts[0], pts[-1]) < 1e-6) or kind == "CIRCLE"
        if closed and math.dist(pts[0], pts[-1]) < 1e-6:
            pts = pts[:-1]
        if role == "engrave" and closed:
            fills.append(pts)
        else:
            (scores if role == "score" else cuts).append((pts, closed))
    return cuts, scores, fills


def read(path):
    """A laser file as {"cut": shape of the pieces (holes cut out), "score": [(points, closed)], "engrave": shape,
    "loose_cuts": open cut lines that never closed}, in mm with y up, sitting at x, y >= 0."""
    path = Path(path)
    if path.suffix.lower() == ".dxf":
        cuts, scores, fills = _read_dxf(path)
    else:
        cuts, scores, fills = _read_svg(path.read_bytes())
    closed, loose = _close_up(cuts)
    rings = [r for r in closed if len(r) >= 3]
    cut = CS(rings, EVENODD) if rings else CS()
    engrave = CS(fills, manifold3d.FillRule.NonZero) if fills else CS()
    everything = [q for r in rings for q in r] + [q for f in fills for q in f] + [q for p, _ in scores for q in p] + [q for p in loose for q in p]
    if not everything:
        raise ValueError("That file has no lines in it to cut, score or engrave.")
    lo = np.min(np.array(everything), axis=0)
    shift = (-float(lo[0]), -float(lo[1]))
    return {"cut": cut.translate(shift), "engrave": engrave.translate(shift),
            "score": [([(x + shift[0], y + shift[1]) for x, y in p], c) for p, c in scores],
            "loose_cuts": [[(x + shift[0], y + shift[1]) for x, y in p] for p in loose]}


def load(value, folder=None):
    p = file_path(value, folder)
    if p is None:
        raise ValueError("I couldn't find that laser file. Pick another, or add your file again.")
    return read(p)


def size_words(cs):
    b = cs.bounds()
    w, h = b[2] - b[0], b[3] - b[1]
    return f"{w:.0f} x {h:.0f} mm ({w / 25.4:.1f} x {h / 25.4:.1f} in)"


def _score_shape(lines):
    """Score lines that close up, as shapes the laser files and pictures understand; open ones stay as lines."""
    closed = [p for p, c in lines if c and len(p) >= 3]
    return CS(closed, EVENODD) if closed else CS(), [p for p, c in lines if not c]


def _carry(made, found):
    made.cut(found["cut"])
    shape, open_lines = _score_shape(found["score"])
    made.cut(shape, "score")
    for p in open_lines:
        made.lines.append(("score", p))
    made.cut(found["engrave"], "engrave")
    for p in found["loose_cuts"]:
        made.lines.append(("cut", p))


# ----------------------------------------------------------------------------
# Laser file to 3D print
# ----------------------------------------------------------------------------
def _as_tray(s, found, made):
    """The outline made into a trinket tray: a floor, walls with a rounded rim, and the engraving set flush into the floor in a
    second colour. Holes in the outline (a tag's hole) are filled; it is sized by its width."""
    outer = [r for r in found["cut"].to_polygons() if _area(r) > 0]
    outline = CS(outer, manifold3d.FillRule.Positive) if outer else found["cut"]
    b = outline.bounds()
    k = s.get("tray_w", 90.0) / max(b[2] - b[0], 1e-6)
    mid = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    outline = outline.translate((-mid[0], -mid[1])).scale((k, k))
    eng = (found["engrave"] ^ found["cut"]).translate((-mid[0], -mid[1])).scale((k, k))
    j = manifold3d.JoinType.Round
    outline = outline.offset(4.0, j, 2.0, 48).offset(-4.0, j, 2.0, 48)       # sharp inside points (a heart's dip) rounded off
    floor, wall_h, wall = 3.0, s.get("tray_h", 9.0), 2.4
    H = floor + wall_h
    inner = outline.offset(-wall, manifold3d.JoinType.Round)
    if inner.is_empty() or inner.area() < 50:
        made.warnings.append("That outline is too small or too thin to make a tray. Make it wider, or choose flat pieces.")
        return made
    tray = makers.soft_extrude(outline, H, 0.0, 1.2) - extrude(inner, H + 1, floor)
    tray = makers.round_top(tray, outline - inner, H, 1.0)                                  # a softly rounded rim, inside and out
    if not eng.is_empty() and s["engrave"] != "skip":
        eng = eng ^ inner.offset(-1.0, manifold3d.JoinType.Round)
        if not eng.is_empty():
            depth = max(0.4, min(s["depth"], 1.2))
            tray = tray - extrude(eng, depth + 0.01, floor - depth)
            made.add(s["engrave_slot"], extrude(eng, depth, floor - depth), "inlay")
            made.notes.append(f"The engraving is set flush into the floor, {depth:g} mm deep, in filament {s['engrave_slot']}: "
                              f"a colour change at {floor - depth:g} mm.")
    made.solids.insert(0, (s["slot"], tray, "tray"))
    bb = tray.bounding_box()
    made.notes.insert(0, f"A tray {bb[3] - bb[0]:.0f} x {bb[4] - bb[1]:.0f} mm, {H:g} mm tall, from your outline: a {floor:g} mm floor "
                         f"and {wall:g} mm walls with a rounded rim. Print it standing on its floor, no supports.")
    made.view = 0.5
    return made


def _area(ring):
    import numpy as np
    r = np.asarray(ring, dtype=float)
    return 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))


def laser_to_3d(s, output, folder=None, bed=None):
    made = Made()
    try:
        found = load(s["file"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    cut = found["cut"]
    if cut.is_empty():
        made.warnings.append("I couldn't find any closed outlines to cut in that file, so there is nothing to print.")
        return made
    if s.get("make", "pieces") == "tray":
        return _as_tray(s, found, made)
    t = s["thickness"]
    pieces = cut.decompose()
    body = M.batch_boolean([makers.soft_extrude(p, t, 0.0, min(0.6, t * 0.3)) for p in pieces], manifold3d.OpType.Add)   # soft top edges
    made.notes.append(f"{len(pieces)} piece{'s' if len(pieces) != 1 else ''}, {size_words(cut)} in all, {t:g} mm thick.")
    eng = found["engrave"] ^ cut
    if not eng.is_empty() and s["engrave"] != "skip":
        if s["engrave"] == "raised":
            made.add(s["slot"], body, "pieces")
            made.add(s["engrave_slot"], extrude(eng, s["depth"], t - 0.01), "engraving")
        else:
            body = body - extrude(eng, s["depth"] + 0.01, t - s["depth"])
            made.add(s["slot"], body, "pieces")
    else:
        made.add(s["slot"], body, "pieces")
    shape, open_lines = _score_shape(found["score"])
    if s["score"] == "groove" and (not shape.is_empty() or open_lines):
        from . import drawing
        groove = CS()
        if not shape.is_empty():
            groove = groove + (shape.offset(0.25, manifold3d.JoinType.Round) - shape.offset(-0.25, manifold3d.JoinType.Round))
        for p in open_lines:
            groove = groove + drawing._capsules(p, False, 0.25)
        groove = groove ^ cut
        if not groove.is_empty():
            made.solids = [(sl, sol - extrude(groove, 0.5, t - 0.4) if n == "pieces" else sol, n) for sl, sol, n in made.solids]
    if found["loose_cuts"]:
        made.notes.append(f"{len(found['loose_cuts'])} cut line{'s' if len(found['loose_cuts']) != 1 else ''} never closed up into a shape, so "
                          "they were left out. Check the file in LightBurn if a piece is missing.")
    made.notes.append("Engraving is " + {"raised": "raised in a second colour", "sunk": "sunk into the top", "skip": "left out"}[s["engrave"]] + ".")
    return made


# ----------------------------------------------------------------------------
# Resize for another thickness
# ----------------------------------------------------------------------------
def _scaled(found, k):
    return {"cut": found["cut"].scale((k, k)), "engrave": found["engrave"].scale((k, k)),
            "score": [([(x * k, y * k) for x, y in p], c) for p, c in found["score"]],
            "loose_cuts": [[(x * k, y * k) for x, y in p] for p in found["loose_cuts"]]}


def change_slots(ring, old, new, tol):
    """Slots in one outline (an edge notch, or a rectangular hole) whose width is about the old thickness, made the new
    width; each side moves half the difference, so the slot stays centred. Returns (new ring, slots changed)."""
    pts = [np.array(p, dtype=float) for p in ring]
    n = len(pts)
    if n < 4:
        return ring, 0
    moved = set()
    shifts = [np.zeros(2) for _ in range(n)]
    count = 0
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        e = b - a
        L = float(np.linalg.norm(e))
        if abs(L - old) > tol or L < 1e-6:
            continue
        u = e / L
        d1 = pts[i] - pts[i - 1]
        d2 = pts[(i + 2) % n] - pts[(i + 1) % n]
        l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        if l1 < old * 0.8 or l2 < old * 0.8:
            continue
        if abs(np.dot(d1, u)) / l1 > 0.05 or abs(np.dot(d2, u)) / l2 > 0.05 or np.dot(d1, d2) >= 0:
            continue                                     # not the end of a U-shaped slot
        idx = [(i - 1) % n, i, (i + 1) % n, (i + 2) % n]
        if moved & set(idx):
            continue
        delta = (new - old) / 2.0 * u
        shifts[idx[0]] -= delta
        shifts[idx[1]] -= delta
        shifts[idx[2]] += delta
        shifts[idx[3]] += delta
        moved |= set(idx)
        count += 1
    return [tuple(p + d) for p, d in zip(pts, shifts)], count


def thickness_resizer(s, output, folder=None, bed=None):
    made = Made()
    try:
        found = load(s["file"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    old, new = s["old"], s["new"]
    original = found["cut"]
    before = size_words(found["cut"]) if not found["cut"].is_empty() else "empty"
    if s["how"] == "scale":
        found = _scaled(found, new / old)
        made.notes.append(f"Everything is {new / old * 100:.0f}% of its size: {before} becomes {size_words(found['cut'])}. "
                          f"Slots and tabs made for {old:g} mm now fit {new:g} mm.")
    else:
        rings, changed = [], 0
        for ring in found["cut"].simplify(0.02).to_polygons():
            r2, k = change_slots(ring, old, new, s["tolerance"])
            rings.append(r2)
            changed += k
        found["cut"] = CS(rings, EVENODD) if rings else CS()
        if changed:
            made.notes.append(f"{changed} slot{'s' if changed != 1 else ''} {old:g} mm wide {'were' if changed != 1 else 'was'} made {new:g} mm wide. "
                              "The rest keeps its size.")
        else:
            made.warnings.append(f"I didn't find any slots about {old:g} mm wide. Check the old thickness, or use Scale everything.")
        made.notes.append("Only slots (notches and slot holes) change. Finger joints on box edges need the whole box remade: "
                          "use the finger-joint box maker with the new thickness, or Scale everything.")
    _carry(made, found)
    # the picture: the pieces as they were (made for the old material) above, and as they are now (for the new one) below,
    # as real slabs of wood, so the thicker material and the wider slots show
    if not original.is_empty() and not found["cut"].is_empty():
        shown = makers.laser_preview(made, new)
        ob, nb = original.bounds(), found["cut"].bounds()
        up = (nb[3] - nb[1]) + 22.0
        shown.append((1, extrude(original.translate((nb[0] - ob[0], nb[1] - ob[1] + up)), old), "as it was"))
        for words, y in ((f"MADE FOR {old:g} mm", up + (ob[3] - ob[1]) + 4.0), (f"NOW FITS {new:g} mm", -12.0)):
            label = text2d.text_shape(words, "Arial Black", 7.0)
            if not label.is_empty():
                lb = label.bounds()
                shown.append((2, extrude(label.translate((nb[0] - lb[0], nb[1] + y - lb[1])), 0.6), "label (not cut)"))
        made.preview = shown
        made.view = 0.25
    return made


# ----------------------------------------------------------------------------
# Nesting
# ----------------------------------------------------------------------------
def _turned(cs, deg):
    out = cs.rotate(deg) if deg else cs
    b = out.bounds()
    return out.translate((-b[0], -b[1]))


def nest_pieces(pieces, sheet_w, sheet_h, gap, turns, res=0.5):
    """Lay pieces (flat shapes) onto as few sheets as it takes, biggest first, each as low then as far left as it goes.
    Returns [(sheet number, piece index, angle, (x, y))] and the pieces that are bigger than a sheet."""
    from scipy.signal import fftconvolve
    W, H = int(sheet_w / res), int(sheet_h / res)
    sheets = []
    placed, too_big = [], []
    order = sorted(range(len(pieces)), key=lambda i: -pieces[i].area())
    masks = {}
    for i in order:
        best = None
        for deg in turns:
            key = (id(pieces[i]), deg)
            if key not in masks:
                grown = _turned(pieces[i].offset(gap / 2 + res / 2, manifold3d.JoinType.Round), deg)
                b = grown.bounds()
                w, h = int(math.ceil(b[2] / res)) + 1, int(math.ceil(b[3] / res)) + 1
                xs = np.arange(w) * res + res / 2
                ys = np.arange(h) * res + res / 2
                masks[key] = (makers._raster(grown, xs, ys).astype(np.float32), grown)
            mask, grown = masks[key]
            h, w = mask.shape
            if w > W or h > H:
                continue
            for k, occ in enumerate(sheets):
                hit = fftconvolve(occ, mask[::-1, ::-1], mode="valid")
                free = np.argwhere(hit < 0.5)
                if len(free):
                    y, x = free[np.lexsort((free[:, 1], free[:, 0]))][0]
                    cand = (k, y, x)
                    if best is None or cand < best[0]:
                        best = (cand, deg, mask)
                    break
        if best is None:
            fits = [deg for deg in turns if masks[(id(pieces[i]), deg)][0].shape[1] <= W and masks[(id(pieces[i]), deg)][0].shape[0] <= H]
            if not fits:
                too_big.append(i)
                continue
            sheets.append(np.zeros((H, W), dtype=np.float32))
            deg = fits[0]
            best = ((len(sheets) - 1, 0, 0), deg, masks[(id(pieces[i]), deg)][0])
        (k, y, x), deg, mask = best
        h, w = mask.shape
        sheets[k][y:y + h, x:x + w] = np.maximum(sheets[k][y:y + h, x:x + w], mask)
        placed.append((k, i, deg, (x * res, y * res)))
    return placed, too_big, len(sheets)


def nesting(s, output, folder=None, bed=None):
    made = Made()
    try:
        found = load(s["file"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    if found["cut"].is_empty():
        made.warnings.append("I couldn't find any closed outlines to cut in that file, so there is nothing to lay out.")
        return made
    # each piece keeps its own holes, engraving and scoring
    pieces = found["cut"].decompose()
    score_shape, open_scores = _score_shape(found["score"])
    parts = []
    for p in pieces:
        parts.append({"cut": p, "engrave": found["engrave"] ^ p, "score": score_shape ^ p.offset(0.01, manifold3d.JoinType.Miter)})
    copies = int(s["copies"])
    shapes = [parts[i % len(parts)]["cut"] for i in range(len(parts) * copies)]
    turns = {"none": [0], "quarter": [0, 90, 180, 270], "any": list(range(0, 360, 15))}[s["turn"]]
    edge = float(s.get("edge", 0.0))                  # a margin round each sheet (clamps and warped edges)
    placed, too_big, n_sheets = nest_pieces(shapes, s["sheet_w"] - 2 * edge, s["sheet_h"] - 2 * edge, s["gap"], turns)
    placed = [(k, i, deg, (x + edge, y + edge)) for k, i, deg, (x, y) in placed]
    step = s["sheet_w"] + 20.0
    for k, i, deg, (x, y) in placed:
        part = parts[i % len(parts)]
        ox = k * step

        def put(cs, part_cut=part["cut"], deg=deg, x=x, y=y, ox=ox):
            if cs.is_empty():
                return cs
            grown = part_cut.offset(s["gap"] / 2 + 0.25, manifold3d.JoinType.Round)
            turned_all = grown.rotate(deg) if deg else grown
            b = turned_all.bounds()
            moved = (cs.rotate(deg) if deg else cs).translate((-b[0] + x + ox, -b[1] + y))
            return moved
        made.cut(put(part["cut"]))
        made.cut(put(part["engrave"]), "engrave")
        made.cut(put(part["score"]), "score")
    made.notes.append(f"{len(placed)} piece{'s' if len(placed) != 1 else ''} on {n_sheets} sheet{'s' if n_sheets != 1 else ''} of "
                      f"{s['sheet_w']:g} x {s['sheet_h']:g} mm, {s['gap']:g} mm apart."
                      + (f" Sheet 1 is on the left; each next sheet starts {step:g} mm further right." if n_sheets > 1 else ""))
    if n_sheets:
        used = sum(p.area() for p in shapes[:len(placed)]) if placed else 0.0
        made.notes.append(f"The pieces use about {used / (n_sheets * s['sheet_w'] * s['sheet_h']) * 100:.0f}% of the wood.")
    if open_scores:
        made.notes.append("Score lines that don't belong to one piece were left out.")
    if too_big:
        made.warnings.append(f"{len(too_big)} piece{'s are' if len(too_big) != 1 else ' is'} bigger than the sheet, so "
                             f"{'they were' if len(too_big) != 1 else 'it was'} left out. Use a bigger sheet.")
    # one file per sheet, for cutting them one at a time
    if n_sheets > 1:
        import tempfile
        for k in range(n_sheets):
            sheet = Made()
            lo_x, hi_x = k * step - 1, k * step + s["sheet_w"] + 1
            for role, cs in made.laser:
                part = cs ^ CS.square((hi_x - lo_x, 1e5)).translate((lo_x, -1e4))
                sheet.cut(part, role)
            with tempfile.TemporaryDirectory() as tmp:
                svg, dxf = makers.laser_files(sheet, Path(tmp) / f"sheet{k + 1}")
                if svg:
                    made.extra_files.append((f"sheet{k + 1}.svg", svg.read_bytes(), f"Sheet {k + 1} on its own (SVG)"))
                    made.extra_files.append((f"sheet{k + 1}.dxf", dxf.read_bytes(), f"Sheet {k + 1} on its own (DXF)"))
    return made


# ----------------------------------------------------------------------------
# Birdhouse ornament
# ----------------------------------------------------------------------------
def _house_front(w, wall_h):
    """The front or back: a square with a 45 degree roof point on top."""
    return makers.poly([(0, 0), (w, 0), (w, wall_h), (w / 2, wall_h + w / 2), (0, wall_h)])


def birdhouse(s, output):
    made = Made()
    w, d, h = s["width"], s["depth"], s["height"]
    t = s["material"] if output == "laser" else 3.0
    door = min(s["door"], w - 8, h - 8)
    over = 4.0
    words = (s["text"] or "").strip()
    if output == "laser":
        front = _house_front(w, h)
        hang = CS.circle(1.6, 32).translate((w / 2, h + w / 2 - 7))
        door_hole = CS.circle(door / 2, 64).translate((w / 2, h * 0.55))
        perch = CS.circle(1.6, 32).translate((w / 2, h * 0.55 - door / 2 - 5))
        pieces = [front - door_hole - perch - hang, front - hang]
        side = makers.rounded_rect(d - 2 * t, h, 0.01).translate(((d - 2 * t) / 2, h / 2))
        pieces += [side, side]
        base = makers.rounded_rect(w, d, 0.01).translate((w / 2, d / 2))
        pieces.append(base)
        slope = w / 2 * math.sqrt(2) + t + over
        roof = makers.rounded_rect(slope, d + 2 * over, 0.01).translate((slope / 2, (d + 2 * over) / 2))
        pieces += [roof, roof]
        # lay them out in a row, 4 mm apart
        x, placed = 0.0, []
        for p in pieces:
            b = p.bounds()
            placed.append(p.translate((x - b[0], -b[1])))
            x += b[2] - b[0] + 4
        for p in placed:
            made.cut(p)
        if words:
            r = placed[-1].bounds()
            size = min(s["letter_mm"], (r[3] - r[1]) * 0.3)
            txt = text2d.text_shape(words, s["font"], size)
            tb = txt.bounds()
            if tb[2] - tb[0] > (r[2] - r[0]) - 6:
                txt = txt.scale(((r[2] - r[0] - 6) / (tb[2] - tb[0]),) * 2)
            made.cut(makers.centred(txt).rotate(90).translate(((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)), "engrave")
        made.notes.append(f"Glue the front and back to the sides, all standing on the base; the roof pieces meet at the top. "
                          f"Sized for {t:g} mm material. Thread a ribbon through the two little holes at the top to hang it.")
        return made
    # 3D: a little house on a ledge, with a roof, a door ring and a perch in a second colour, and a hanging loop
    Mf = manifold3d.Manifold
    ledge_t, out = 2.4, 3.5
    ledge = makers.soft_extrude(makers.rounded_rect(w + 2 * out, d + 2 * out, 3.0 + out), ledge_t, 0.0, 0.8)
    # the house: the front's outline pulled back, with its upright corners rounded
    body = extrude(_house_front(w, h), d).rotate((90, 0, 0)).translate((-w / 2, d / 2, 0))
    body = (body ^ extrude(makers.rounded_rect(w, d, 3.0), h + w)).translate((0, 0, ledge_t))
    door_z = (max(h * 0.7, door / 2 + 17.0) if words else h * 0.6) + ledge_t      # a little higher, to leave room for the name below
    door_z = min(door_z, h + ledge_t + w * 0.12 - door / 2)
    deep = 3.0
    body = body - Mf.cylinder(deep + 1.0, door / 2, door / 2, 64).rotate((90, 0, 0)).translate((0, -d / 2 + deep, door_z))
    dark = Mf.cylinder(0.6, door / 2, door / 2, 64).rotate((90, 0, 0)).translate((0, -d / 2 + deep, door_z))     # the dark of the doorway
    ring_w = max(1.8, door * 0.14)
    ring = (Mf.cylinder(1.0, door / 2 + ring_w, door / 2 + ring_w, 64) - Mf.cylinder(1.0, door / 2, door / 2, 64)) \
        .rotate((90, 0, 0)).translate((0, -d / 2 + 0.01, door_z))
    perch_z = door_z - door / 2 - ring_w - 3.0
    # (a teardrop perch: round on top, coming to a 45 degree point underneath, so it prints sticking out with no support)
    drop = CS.batch_hull([CS.circle(1.8, 32), CS.square((0.3, 0.3), True).translate((0, -1.8 * math.sqrt(2) + 0.15))])
    perch = drop.extrude(8.0).rotate((90, 0, 0)).translate((0, -d / 2 + 1.0, perch_z))
    rt, q, over = 3.0, 1 / math.sqrt(2), 4.0                # roof thickness; the slopes go at 45 degrees
    top_h = h + ledge_t
    eave_l, peak, eave_r = (-w / 2 - over * q, top_h - over * q), (0.0, top_h + w / 2), (w / 2 + over * q, top_h - over * q)
    band = makers.poly([eave_l, peak, eave_r, (eave_r[0] + rt * q, eave_r[1] + rt * q), (0.0, peak[1] + rt * math.sqrt(2)),
                        (eave_l[0] - rt * q, eave_l[1] + rt * q)])
    top = top_h + w / 2 + rt * math.sqrt(2)               # the top of the roof's ridge
    band = makers.union(band, CS.circle(2.2, 48).translate((0.0, top)))            # a rounded ridge along the top
    roof = extrude(band, d + 2 * over).rotate((90, 0, 0)).translate((0, (d + 2 * over) / 2, 0))
    # under the eaves, a soffit that grows out from the walls at 45 degrees: without it the eaves would start in mid-air
    # outside the walls and need supports. (The roof then has the chunky boxed eaves of a real house.)
    z0 = top_h - over * q - over - 0.5
    wall_top = makers.rounded_rect(w, d, 3.0)
    grow = top + 5.0 - z0
    reach = Mf.batch_hull([extrude(wall_top, 0.01, z0), extrude(wall_top.offset(grow, manifold3d.JoinType.Round), 0.01, z0 + grow)])
    under = makers.poly([(eave_l[0], z0 - 1.0), eave_l, peak, eave_r, (eave_r[0], z0 - 1.0)])      # the space under the roof's slopes
    under = extrude(under, d + 2 * over).rotate((90, 0, 0)).translate((0, (d + 2 * over) / 2, 0))
    roof = (roof + (reach ^ under)) - body
    loop = (Mf.cylinder(2.4, 5.0, 5.0, 48) - Mf.cylinder(2.4, 2.8, 2.8, 48)).rotate((90, 0, 0)).translate((0, 1.2, top + 5.4))
    roof = roof + loop                                     # the loop is sunk into the ridge, so it holds
    made.add(s["slot"], body + ledge if s["roof_slot"] == s["slot"] else body, "house")
    if s["roof_slot"] != s["slot"]:
        made.add(s["roof_slot"], ledge, "ledge")
    made.add(s["roof_slot"], roof, "roof")
    made.add(s["roof_slot"], ring + perch, "door ring and perch")
    made.add(s["text_slot"], dark, "doorway")
    if words:
        low, high = ledge_t + 2.5, perch_z - 3.5                       # between the ledge and the perch
        size = min(s["letter_mm"], (high - low) * 0.85)
        label = None
        if size >= 3.5:
            txt = makers.centred(text2d.text_shape(words, s["font"], size))
            tb = txt.bounds()
            room = w - 8
            if tb[2] - tb[0] > room:
                txt = txt.scale((room / (tb[2] - tb[0]),) * 2)
            label = extrude(txt, 0.8).rotate((90, 0, 0)).translate((0, -d / 2 + 0.01, (low + high) / 2))
        if label is not None:
            made.add(s["text_slot"], label, "name")
        else:
            made.notes.append("The name didn't fit under the door, so it was left off. Make the house taller or the door smaller.")
    made.view = "front"
    made.notes.append("Prints standing up, no supports: the roof slopes at 45 degrees. Hang it by the loop on top.")
    return made


TEMPLATES = {
    "laser_to_3d": {
        "title": "Laser file to 3D print", "group": GROUP, "outputs": ["3d"], "build": laser_to_3d, "needs_folder": True,
        "about": "Turn a laser file (SVG or DXF) into a 3D print: the cut pieces pulled up to a thickness, engraving raised or sunk.",
        "fields": [F("file", "Laser file", "vector", "sample:heart_tag"),
                   CHOICE("make", "Make", "tray", {"tray": "A trinket tray from the outline", "pieces": "Flat pieces, as they'd be cut"}),
                   when(MM("tray_w", "Tray width", 90, 30, 250), make=["tray"]), when(MM("tray_h", "Tray wall height", 9, 3, 60), make=["tray"]),
                   when(MM("thickness", "Thickness", 3, 0.6, 30, step=0.2), make=["pieces"]),
                   CHOICE("engrave", "Engraving", "raised", {"raised": "Raised, in a second colour", "sunk": "Sunk into the top", "skip": "Leave it out"}),
                   when(MM("depth", "How deep or high the engraving is", 0.6, 0.2, 3, step=0.1), engrave=["raised", "sunk"]),
                   CHOICE("score", "Score lines", "groove", {"groove": "Thin grooves", "skip": "Leave them out"}),
                   SLOT("slot", "Colour", 1), when(SLOT("engrave_slot", "Engraving colour", 2), engrave=["raised"])],
    },
    "thickness_resizer": {
        "title": "Resize for another thickness", "group": GROUP, "outputs": ["laser"], "build": thickness_resizer, "needs_folder": True,
        "about": "Make a laser design drawn for one material thickness fit another: scale everything, or just change the slots.",
        "fields": [F("file", "Laser file", "vector", "sample:stand"), MM("old", "Made for material", 3, 0.5, 25, step=0.1),
                   MM("new", "Your material", 6, 0.5, 25, step=0.1),
                   CHOICE("how", "How", "slots", {"slots": "Just change the slots (keeps its size)", "scale": "Scale everything"}),
                   when(MM("tolerance", "Count slots within", 0.5, 0.05, 3, step=0.05), how=["slots"])],
    },
    "nesting": {
        "title": "Nesting", "group": GROUP, "outputs": ["laser"], "build": nesting, "needs_folder": True,
        "about": "Lay the pieces of a laser file onto sheets of your material, turned to fit, to waste less.",
        "fields": [F("file", "Laser file", "vector", "sample:ornaments"), F("copies", "How many of each", "number", 1, min=1, max=60, step=1),
                   MM("sheet_w", "Sheet width", 180, 30, 1500, step=5), MM("sheet_h", "Sheet height", 120, 30, 1500, step=5),
                   MM("gap", "Gap between pieces", 2, 0, 20, step=0.5), MM("edge", "Keep clear of the sheet's edge", 4, 0, 30, step=0.5),
                   CHOICE("turn", "Turn pieces to fit", "quarter", {"none": "No", "quarter": "Quarter turns", "any": "Any angle (slower)"})],
    },
    "birdhouse": {
        "title": "Birdhouse ornament", "group": "Ornaments, tags and gifts", "outputs": ["laser", "3d"], "build": birdhouse,
        "about": "A little birdhouse to hang on the tree, with a name: laser pieces that glue together, or one 3D print.",
        "fields": [TEXT("Mia", label="Name (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Letter height", 9, 4, 20),
                   MM("width", "Width", 50, 30, 150), MM("depth", "Depth", 40, 25, 150), MM("height", "Wall height", 44, 25, 150),
                   MM("door", "Door across", 15, 6, 60),
                   makers.only(MM("material", "Material thickness", 3, 1.5, 6, step=0.1), "laser"),
                   SLOT("slot", "House colour", 1), makers.only(SLOT("roof_slot", "Roof, ledge and perch colour", 2), "3d"),
                   SLOT("text_slot", "Name and doorway colour", 3)],
    },
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
