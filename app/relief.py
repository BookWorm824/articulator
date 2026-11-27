"""Relief shapes: any outline (a name, a heart, a picture's outline, a border round another layer) made into a 3D relief
with a profile, built up in layers like a carver's: raise, carve, blend or lower, each layer in its own colour.

Profiles (how the outline is shaped from its edge inwards):
  puffy      a soft dome, like an inflated balloon letter: wide parts rise to the full height, thin strokes stay lower
  rounded    straight sides with a rounded top edge, a flat top
  bevel      straight sides with a 45 degree bevel, a flat top
  chiselled  sloping sides meeting in a sharp ridge down the middle, like carved or "prism" letters
  flat       straight sides, flat top, the top edge just softened

How it works: every layer's outline is a flat shape (exact). Its profile is worked out on a fine grid from how far each
spot is from the outline's edge, giving that layer's heights. The layers are combined in order into one height map, and
the solid is the height map cut to the exact outlines, so the walls stay crisp. The back is flat.

Every profile rises from a straight wall at its edge and only ever narrows going up, so a relief prints face up with no
supports. Layer colours: each layer can have its own filament; the parts are cut where that layer shows on top.
"""
from __future__ import annotations

import json
import math

import manifold3d
import numpy as np
from scipy import ndimage

from . import makers, vectors
from .makers import CHOICE, CS, MM, SLOT, F, Made, extrude, union

GROUP = "Names and text"
M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round

PROFILES = {"puffy": "Puffy (soft dome)", "dished": "Dished (curves in)", "rounded": "Rounded edge", "bevel": "Bevelled edge", "chiselled": "Chiselled (carved ridge)",
            "flat": "Flat"}
MODES = {"raise": "Raise (stand on what's below)", "carve": "Carve (into what's below)", "blend": "Blend (keep the higher)",
         "lower": "Lower (keep the lower)", "hole": "Cut a hole through", "inlay": "Inlay (a pocket, and a plug that fits it)"}
WHATS = {"text": "Words", "shape": "A shape", "border": "A border round a layer", "drawn": "A shape you draw", "picture": "A picture's outline",
         "sweep": "A moulding along an edge (frames, rope borders)", "texture": "A texture over a layer (scales, bricks, weave)",
         "model": "A 3D model pressed flat (a figure on a coin)"}
OWN_HEIGHTS = ("sweep", "texture", "model")            # layers that make their own heights (the top shape doesn't apply)
FOLLOWS = {"straight": "In a straight line", "arch": "Round an arch", "edge": "Along the edge of a layer"}
COPIES = {"none": "Just one", "grid": "In a grid", "ring": "Round in a ring", "path": "Along the edge of a layer"}
COMBINES = {"own": "On its own", "join": "Joined to a layer", "cut": "With a layer cut out of it", "overlap": "Only where it overlaps a layer"}
SHAPES = {"rounded": "Rounded rectangle", "sign": "Sign (clipped corners)", "circle": "Circle", "oval": "Oval", "heart": "Heart",
          "star": "Star", "scalloped": "Scalloped", "cloud": "Cloud", "tag": "Tag", "plaque": "Plaque", "hexagon": "Hexagon",
          "laurel": "Laurel leaves", "sprig": "Leaf sprig", "flower": "Flower", "crown": "Crown", "paw": "Paw print", "bow": "Bow",
          "snowflake": "Snowflake", "note": "Music note",
          # our own ready pieces (C5)
          "moon": "Moon", "sun": "Sun", "leaf": "Leaf", "butterfly": "Butterfly", "cat": "Cat face", "tree": "Tree", "balloon": "Balloon",
          "rainbow": "Rainbow"}

LAYER_DEFAULT = {"what": "text", "text": "Mia", "font": "", "size": 20.0, "weight": 0.0, "spacing": 0.0, "shape": "rounded",
                 "width": 60.0, "of": 0, "gap": 3.0,
                 "loop": "none", "profile": "puffy", "height": 4.0, "edge": 1.5, "angle": 30.0, "mode": "raise", "lift": 0.0,
                 "fade": 0.0, "fade_dir": 0.0, "tilt": 0.0, "tilt_dir": 90.0, "x": 0.0, "y": 0.0, "turn": 0.0, "slot": 1,
                 # vector tools (C2): grow/round, combine with a layer, copies, words that follow a curve, single-line letters, drawn points
                 "grow": 0.0, "corners": 0.0, "corner": "round", "combine": "own", "with": 0, "copies": "none", "count": 3, "count2": 2,
                 "step": 30.0, "step2": 30.0, "radius": 30.0, "along": 0, "face": 1, "follow": "straight", "arch": 40.0, "line": 0,
                 "pen": 1.2, "points": "", "smooth": 0,
                 # more layers (C3): mouldings, textures, a model pressed flat
                 "rail2": -1, "sprof": "round", "tex": "scales", "model": "", "view": "front", "flat_below": 0.0, "detail": 1.0, "band": 4.0}


# ----------------------------------------------------------------------------
# Layers
# ----------------------------------------------------------------------------
def read_layers(value):
    """The layer list from its saved form (JSON), each layer filled in with defaults and kept in sensible ranges."""
    try:
        raw = json.loads(value) if isinstance(value, str) else (value or [])
    except (TypeError, ValueError):
        raw = []
    out = []
    for item in raw[:12]:
        if not isinstance(item, dict):
            continue
        lay = dict(LAYER_DEFAULT)
        for k, v in item.items():
            if k not in LAYER_DEFAULT:
                continue
            want = LAYER_DEFAULT[k]
            try:
                lay[k] = type(want)(v) if not isinstance(want, str) else str(v)[:200]
            except (TypeError, ValueError):
                pass
        lay["what"] = lay["what"] if lay["what"] in WHATS else "text"
        lay["profile"] = lay["profile"] if lay["profile"] in PROFILES else "puffy"
        lay["mode"] = lay["mode"] if lay["mode"] in MODES else "raise"
        lay["shape"] = lay["shape"] if lay["shape"] in SHAPES else "rounded"
        lay["size"] = min(200.0, max(3.0, lay["size"]))
        lay["width"] = min(300.0, max(5.0, lay["width"]))
        lay["height"] = min(40.0, max(0.2, lay["height"]))
        lay["edge"] = min(20.0, max(0.2, lay["edge"]))
        lay["angle"] = min(70.0, max(10.0, lay["angle"]))
        lay["gap"] = min(30.0, max(0.5, lay["gap"]))
        lay["weight"] = min(3.0, max(-1.0, lay["weight"]))
        lay["spacing"] = min(0.5, max(-0.3, lay["spacing"]))
        lay["fade"] = min(1.0, max(0.0, lay["fade"]))
        lay["slot"] = min(8, max(1, int(lay["slot"])))
        lay["of"] = max(0, int(lay["of"]))
        lay["grow"] = min(20.0, max(-20.0, lay["grow"]))
        lay["corners"] = min(30.0, max(0.0, lay["corners"]))
        lay["corner"] = lay["corner"] if lay["corner"] in ("round", "cut") else "round"
        lay["combine"] = lay["combine"] if lay["combine"] in COMBINES else "own"
        lay["copies"] = lay["copies"] if lay["copies"] in COPIES else "none"
        lay["follow"] = lay["follow"] if lay["follow"] in FOLLOWS else "straight"
        lay["count"], lay["count2"] = min(60, max(1, int(lay["count"]))), min(30, max(1, int(lay["count2"])))
        lay["step"], lay["step2"] = min(300.0, max(1.0, lay["step"])), min(300.0, max(1.0, lay["step2"]))
        lay["radius"] = min(300.0, max(2.0, lay["radius"]))
        lay["arch"] = min(1000.0, max(-1000.0, lay["arch"]))
        lay["pen"] = min(6.0, max(0.4, lay["pen"]))
        lay["with"], lay["along"] = max(0, int(lay["with"])), max(0, int(lay["along"]))
        lay["line"], lay["smooth"], lay["face"] = (1 if lay["line"] else 0), (1 if lay["smooth"] else 0), (1 if lay["face"] else 0)
        from . import relief_more
        lay["sprof"] = lay["sprof"] if lay["sprof"] in relief_more.SWEEPS else "round"
        lay["tex"] = lay["tex"] if lay["tex"] in relief_more.TEXTURES else "scales"
        lay["view"] = lay["view"] if lay["view"] in relief_more.VIEWS else "front"
        lay["flat_below"] = min(0.9, max(0.0, lay["flat_below"]))
        lay["detail"] = min(3.0, max(0.0, lay["detail"]))
        lay["band"] = min(40.0, max(1.0, lay["band"]))
        out.append(lay)
    return out


def _shape(lay):
    w = lay["width"]
    h = w * 0.62
    kind = lay["shape"]
    if kind == "circle":
        return makers.circle(w)
    if kind == "oval":
        return makers.oval(w, h)
    if kind == "heart":
        return makers.heart(w, w * 0.9)
    if kind == "star":
        return makers.star(w, w * 0.95)
    if kind == "scalloped":
        return makers.scalloped(w, h)
    if kind == "tag":
        return makers.tag(w, h)
    if kind == "plaque":
        return makers.plaque(w, h)
    if kind == "hexagon":
        return CS.circle(w / 2, 6)
    if kind == "sign":
        hh, c = w * 0.4, w * 0.4 * 0.11
        return makers.poly([(-w / 2 + c, -hh / 2), (w / 2 - c, -hh / 2), (w / 2, -hh / 2 + c), (w / 2, hh / 2 - c),
                            (w / 2 - c, hh / 2), (-w / 2 + c, hh / 2), (-w / 2, hh / 2 - c), (-w / 2, -hh / 2 + c)])
    if kind == "cloud":
        return _cloud(w, w * 0.5)
    if kind == "laurel":
        return _laurel(w)
    if kind == "sprig":
        return _sprig(w)
    if kind in ("flower", "crown", "paw", "bow", "snowflake", "note"):
        return makers.picture(kind, w)
    if kind in PIECES:
        cs = PIECES[kind]()
        k = w / max(makers.size_of(cs))                            # (the piece's longest side is the width asked for)
        return makers.centred(cs).scale((k, k))
    return makers.rounded_rect(w, h, min(w, h) * 0.18)


def _moon():
    return CS.circle(0.5, 96) - CS.circle(0.42, 96).translate((0.22, 0.1))


def _sun():
    rays = [CS([[(0.0, 0.46), (-0.07, 0.25), (0.07, 0.25)]]).rotate(k * 30) for k in range(12)]
    return union(CS.circle(0.28, 96), *rays)


def _leaf_piece():
    return _leaf(1.0, 0.42, 90, (0.0, -0.5)) + makers.poly([(-0.02, -0.62), (0.02, -0.62), (0.02, -0.3), (-0.02, -0.3)])


def _butterfly():
    wing = lambda sx, sy, a, w, h: makers.oval(w, h).rotate(a).translate((sx, sy))         # noqa: E731
    return union(wing(-0.2, 0.12, 30, 0.46, 0.34), wing(0.2, 0.12, -30, 0.46, 0.34), wing(-0.13, -0.18, -25, 0.3, 0.24),
                 wing(0.13, -0.18, 25, 0.3, 0.24), makers.oval(0.1, 0.62))


def _cat():
    ear = lambda s: CS([[(s * 0.12, 0.2), (s * 0.42, 0.18), (s * 0.36, 0.55)]] if s > 0 else [[(s * 0.12, 0.2), (s * 0.36, 0.55), (s * 0.42, 0.18)]])  # noqa: E731
    face = makers.oval(0.9, 0.72)
    eyes = makers.oval(0.1, 0.16).translate((-0.17, 0.05)) + makers.oval(0.1, 0.16).translate((0.17, 0.05))
    nose = CS([[(-0.05, -0.08), (0.05, -0.08), (0.0, -0.14)]])
    return union(face, ear(1), ear(-1)) - eyes - nose


def _tree():
    tiers = [CS([[(-0.42 + 0.08 * k, 0.05 + 0.28 * k), (0.42 - 0.08 * k, 0.05 + 0.28 * k), (0.0, 0.42 + 0.28 * k)]]) for k in range(3)]
    return union(*tiers, makers.poly([(-0.07, -0.2), (0.07, -0.2), (0.07, 0.08), (-0.07, 0.08)]))


def _balloon():
    return union(makers.oval(0.62, 0.78).translate((0.0, 0.12)), CS([[(0.0, -0.25), (-0.07, -0.36), (0.07, -0.36)]]))


def _rainbow():
    return (CS.circle(0.5, 128) - CS.circle(0.22, 128)) ^ makers.poly([(-0.6, 0.0), (0.6, 0.0), (0.6, 0.6), (-0.6, 0.6)])


PIECES = {"moon": _moon, "sun": _sun, "leaf": _leaf_piece, "butterfly": _butterfly, "cat": _cat, "tree": _tree, "balloon": _balloon,
          "rainbow": _rainbow}





def _leaf(length, width, angle, at):
    """One pointed leaf (two arcs), `angle` degrees from pointing right, its stalk end at `at`."""
    t = np.linspace(0, math.pi, 24)
    top = [(length * (1 - math.cos(a)) / 2, width / 2 * math.sin(a)) for a in t]
    bottom = [(x, -y) for x, y in top[::-1]][1:-1]
    return makers.poly(top + bottom).rotate(angle).translate(at)


def _laurel(w):
    """Two curved sprays of leaves, like the laurels round the bottom of a coin: our own simple version."""
    leaves = []
    r = w * 0.5
    for side in (-1, 1):
        for k in range(6):
            a = math.radians(200 + k * 14) if side < 0 else math.radians(340 - k * 14)
            at = (r * math.cos(a), r * math.sin(a))
            tangent = math.degrees(a) + (90 if side < 0 else -90)
            leaves.append(_leaf(w * 0.2, w * 0.1, tangent + side * 25, at))
        stem = [(r * 0.98 * math.cos(math.radians(d)), r * 0.98 * math.sin(math.radians(d))) for d in
                (np.linspace(195, 285, 20) if side < 0 else np.linspace(255, 345, 20))]
        leaves.append(CS([stem + [(x * 1.04 / 0.98, y * 1.04 / 0.98) for x, y in stem[::-1]]], manifold3d.FillRule.NonZero))
    return union(*leaves)                    # (round the point it's drawn about: put it on a coin's middle)


def _sprig(w):
    """A little stem with leaves either side."""
    leaves = [CS.square((w, w * 0.05), True)]
    for k in range(4):
        x = -w / 2 + w * (0.18 + 0.22 * k)
        leaves.append(_leaf(w * 0.3, w * 0.13, 45, (x, 0)))
        leaves.append(_leaf(w * 0.3, w * 0.13, -45, (x + w * 0.08, 0)))
    leaves.append(_leaf(w * 0.3, w * 0.13, 0, (w / 2 - w * 0.05, 0)))
    return makers.centred(union(*leaves))


def _cloud(w, h):
    """A cloud: overlapping round bumps along the top and bottom."""
    bumps = [CS.square((w * 0.8, h * 0.6), True)]
    for k in range(5):
        x = -w * 0.4 + w * 0.2 * k
        bumps.append(CS.circle(h * 0.34, 48).translate((x, h * 0.18)))
        bumps.append(CS.circle(h * 0.3, 48).translate((x + w * 0.1, -h * 0.2)))
    bumps.append(CS.circle(h * 0.32, 48).translate((-w * 0.43, 0)))
    bumps.append(CS.circle(h * 0.32, 48).translate((w * 0.43, 0)))
    return makers.centred(union(*bumps))


def outlines(layers, font, picture_cs=None, model_folder=None):
    """Each layer's flat outline, in order (a border is drawn round an earlier layer)."""
    from . import text2d
    done = [CS() for _ in layers]
    late = ("border", "sweep", "texture")                # (these follow another layer, so they are worked out last)
    order = [i for i, lay in enumerate(layers) if lay["what"] not in late] + [i for i, lay in enumerate(layers) if lay["what"] in late]
    for i in order:                                    # (borders last, so a border can go round a layer above it)
        lay = layers[i]
        cs = CS()
        if lay["what"] == "text" and lay["text"].strip():
            plain = text2d.text_shape(lay["text"], lay["font"] or font, lay["size"], spacing=lay["spacing"])
            if lay["line"]:                                                     # single-line letters, drawn with an even pen
                lay["_paths"] = vectors.single_line_paths(plain)
                plain = vectors.stroked(lay["_paths"], lay["pen"])
            glyphs = []
            for g in _letters(plain):                                           # each letter (with its holes)
                if lay["weight"]:
                    g = g.offset(lay["weight"], ROUND, 2.0, 32)                 # fatter (or thinner) letters
                if lay["profile"] != "chiselled":
                    g = g.offset(-0.3, ROUND, 2.0, 32).offset(0.3, ROUND, 2.0, 32)   # (soften tiny inside notches)
                if not g.is_empty():
                    glyphs.append(g)
            if lay["follow"] == "arch":
                glyphs = vectors.arched(glyphs, lay["arch"])
            elif lay["follow"] == "edge":
                ref = lay["along"] if lay["along"] != i and lay["along"] < len(layers) else -1
                if ref >= 0 and not done[ref].is_empty():
                    edge = done[ref].translate((-lay["x"], -lay["y"])).rotate(-lay["turn"])    # (it is moved and turned below)
                    glyphs = vectors.along_edge(glyphs, edge, lay["gap"])
                    lay["_on_edge"] = True
            cs = union(*glyphs)
            lay["_glyphs"] = glyphs
        elif lay["what"] == "drawn":
            pts = vectors.read_points(lay["points"])
            cs = vectors.drawn(pts, bool(lay["smooth"]))
            lay["_crossings"] = vectors.crossings(vectors.smooth_closed(pts) if lay["smooth"] and len(pts) > 2 else pts) if len(pts) > 2 else []
        elif lay["what"] == "shape":
            cs = _shape(lay) if lay["shape"] == "laurel" else makers.centred(_shape(lay))
        elif lay["what"] in ("sweep", "texture"):                               # (C3) along / over another layer, where it already is
            from . import relief_more
            ref = (lay["along"] if lay["what"] == "sweep" else lay["of"])
            ref = ref if ref != i and ref < len(layers) else -1
            if ref >= 0 and not done[ref].is_empty():
                if lay["what"] == "sweep":
                    r2 = lay["rail2"] if 0 <= lay["rail2"] < len(layers) and lay["rail2"] not in (i, ref) else -1
                    cs, fn = relief_more.sweep(done[ref], lay["band"], lay["sprof"], lay["height"],
                                               done[r2] if r2 >= 0 else None)
                else:
                    cs = done[ref].offset(-lay["gap"], ROUND, 2.0, 48) if lay["gap"] > 0.5 else done[ref]
                    step, kind, H = lay["step"], lay["tex"], lay["height"]
                    fn = lambda X, Y, step=step, kind=kind, H=H: relief_more.texture(kind, X, Y, step) * H     # noqa: E731
                if fn is not None:
                    lay["_heights"] = fn
                    lay["_placed"] = True                                       # (already where it goes: not moved again)
        elif lay["what"] == "model" and lay["model"]:
            from . import models, relief_more
            try:
                cs, fn = relief_more.pressed(models.load(lay["model"], model_folder), lay["view"], lay["width"], lay["height"],
                                             lay["flat_below"], lay["detail"])
                if fn is not None:
                    lay["_heights"] = fn
            except Exception as e:                                              # noqa: BLE001 - a model that can't be read
                lay["_problem"] = str(e) if isinstance(e, ValueError) else "I couldn't read that model."
        elif lay["what"] == "picture" and picture_cs is not None and not picture_cs.is_empty():
            k = lay["width"] / max(makers.size_of(picture_cs))
            cs = makers.centred(picture_cs.scale((k, k)))
        elif lay["what"] == "border":
            ref = lay["of"] if lay["of"] != i and lay["of"] < len(layers) else next((j for j in range(len(layers)) if j != i), -1)
            if ref >= 0 and not done[ref].is_empty():
                base = done[ref]
                cs = base.offset(lay["gap"], ROUND, 2.0, 48)
                cs = _filled(cs)
                if lay["loop"] in ("left", "top", "right"):
                    cs = cs + _loop_tab(cs, lay["loop"], lay)
        if not cs.is_empty() and (lay["grow"] or lay["corners"]):           # bigger or smaller, rounded or cut corners
            cs = vectors.tidy(cs, lay["grow"], lay["corners"], lay["corner"])
            if "_glyphs" in lay:
                lay["_glyphs"] = [vectors.tidy(g, lay["grow"], lay["corners"], lay["corner"]) for g in lay["_glyphs"]]
        if not cs.is_empty() and lay["what"] != "border" and not lay.get("_placed"):
            if "_heights" in lay and (lay["turn"] or lay["x"] or lay["y"]):     # its own heights move and turn with it
                fn0, a, dx, dy = lay["_heights"], math.radians(lay["turn"]), lay["x"], lay["y"]
                lay["_heights"] = lambda X, Y, fn0=fn0, a=a, dx=dx, dy=dy: fn0((X - dx) * math.cos(a) + (Y - dy) * math.sin(a),   # noqa: E731
                                                                                -(X - dx) * math.sin(a) + (Y - dy) * math.cos(a))
            cs = cs.rotate(lay["turn"]).translate((lay["x"], lay["y"]))
            if "_glyphs" in lay:
                lay["_glyphs"] = [g.rotate(lay["turn"]).translate((lay["x"], lay["y"])) for g in lay["_glyphs"]]
        if not cs.is_empty() and lay["copies"] != "none":                    # copies: a grid, a ring, or along a layer's edge
            path = None
            if lay["copies"] == "path":
                ref = lay["along"] if lay["along"] != i and lay["along"] < len(layers) else -1
                path = vectors.outer_ring(done[ref]) if ref >= 0 and not done[ref].is_empty() else None
            if lay["copies"] != "path" or path is not None:
                b = cs.bounds()
                mid = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                places = vectors.placements(lay["copies"], lay["count"], lay["count2"], lay["step"], lay["step2"], lay["radius"], path=path,
                                            turn=bool(lay["face"]))
                parts = vectors.copied(cs, lay["copies"], places, mid)
                cs = union(*parts)
                if "_glyphs" in lay:
                    lay["_glyphs"] = [g2 for g in lay["_glyphs"] for g2 in vectors.copied(g, lay["copies"], places, mid)]
        done[i] = cs
        if lay["what"] == "text" and not cs.is_empty():   # words fit inside the shape they stand on, with a margin
            base = next((done[j] for j in range(i - 1, -1, -1)
                         if layers[j]["what"] in ("shape", "picture") and layers[j]["mode"] in ("raise", "blend") and not done[j].is_empty()), None)
            if base is not None:
                bw, bh = makers.size_of(base)
                tw, th = makers.size_of(cs)
                k = min(1.0, 0.84 * bw / max(tw, 1e-6), 0.62 * bh / max(th, 1e-6))
                if k < 0.999:
                    c = cs.bounds()
                    mid = ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2)
                    cs = cs.translate((-mid[0], -mid[1])).scale((k, k)).translate(mid)
                    if "_glyphs" in lay:
                        lay["_glyphs"] = [g.translate((-mid[0], -mid[1])).scale((k, k)).translate(mid) for g in lay["_glyphs"]]
                    lay["_shrunk"] = round(lay["size"] * k, 1)
                    done[i] = cs
    first = list(done)
    for i, lay in enumerate(layers):                   # join, cut or overlap with another layer (as that layer first stood)
        if lay["combine"] != "own" and lay["with"] != i and lay["with"] < len(layers) and not done[i].is_empty():
            done[i] = vectors.combine(done[i], first[lay["with"]], lay["combine"])
            if "_glyphs" in lay:
                lay["_glyphs"] = [g for g in (vectors.combine(g, first[lay["with"]], lay["combine"]) for g in lay["_glyphs"]) if not g.is_empty()] \
                    if lay["combine"] != "join" else [done[i]]
    return done


def _letters(cs):
    """Each letter of some words (a letter with its holes), or each separate stroke of single-line letters."""
    return [g for g in cs.decompose() if not g.is_empty()]


def _filled(cs):
    """A shape with its holes filled (a border round letters is solid inside)."""
    outers = [q for q in cs.to_polygons() if makers.poly(q).area() > 0 and _ccw(q)]
    return CS(outers, manifold3d.FillRule.NonZero) if outers else cs


def _ccw(q):
    q = np.asarray(q)
    return np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) > 0


LOOP_D, LOOP_HOLE = 12.0, 4.5       # a keyring tab and its hole: 3.75 mm of plastic round the hole (makers say keep 3 or more)


def _loop_tab(cs, where, lay):
    """A round tab for a keyring, joined onto the edge of a border; its hole is cut later."""
    b = cs.bounds()
    cy = (b[1] + b[3]) / 2
    if where == "left":
        c = (b[0] - LOOP_D * 0.18, cy)
    elif where == "right":
        c = (b[2] + LOOP_D * 0.18, cy)
    else:
        c = ((b[0] + b[2]) / 2, b[3] + LOOP_D * 0.18)
    lay["_loop_at"] = c
    return CS.circle(LOOP_D / 2, 64).translate(c)


# ----------------------------------------------------------------------------
# Profiles and the height map
# ----------------------------------------------------------------------------
def inflate(inside, pitch, most=90000):
    """A smooth puffy dome over a shape: the height is the square root of a soap-film (Poisson) surface, the way sketch
    "inflation" tools make balloon shapes (Baran 2009; Monster Mash 2020). It meets the edge straight up, has no creases
    down the middle, and a narrow stroke rises less than a wide one. Solved on a coarser grid for speed. Heights in mm,
    a circle of radius r rising r."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    n = int(inside.sum())
    f = max(1, int(math.ceil(math.sqrt(n / most))))
    small = ndimage.zoom(inside.astype(float), 1.0 / f, order=1) > 0.5 if f > 1 else inside
    ps = pitch * inside.shape[1] / small.shape[1]
    small = np.pad(small, 1)
    idx = -np.ones(small.shape, dtype=np.int64)
    pts = np.argwhere(small)
    if not len(pts):
        return np.zeros(inside.shape)
    idx[small] = np.arange(len(pts))
    rows, cols, vals = [np.arange(len(pts))], [np.arange(len(pts))], [np.full(len(pts), 4.0)]
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = idx[pts[:, 0] + dy, pts[:, 1] + dx]
        ok = nb >= 0
        rows.append(np.arange(len(pts))[ok])
        cols.append(nb[ok])
        vals.append(-np.ones(ok.sum()))
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(pts), len(pts))).tocsr()
    h = spsolve(A, np.full(len(pts), 4.0 * ps * ps))
    grid = np.zeros(small.shape)
    grid[small] = np.sqrt(np.maximum(h, 0.0))
    grid = grid[1:-1, 1:-1]
    if f > 1:
        yy = (np.arange(inside.shape[0]) + 0.5) * grid.shape[0] / inside.shape[0] - 0.5
        xx = (np.arange(inside.shape[1]) + 0.5) * grid.shape[1] / inside.shape[1] - 0.5
        Y, X = np.meshgrid(yy, xx, indexing="ij")
        grid = ndimage.map_coordinates(grid, [Y, X], order=1, mode="nearest")
    return grid * inside


def profile_heights(dist, lay):
    """Heights of one layer from each spot's distance to its edge (mm), before fade and tilt."""
    H, r = lay["height"], lay["edge"]
    kind = lay["profile"]
    d = np.maximum(dist, 0.0)
    if kind == "puffy":
        R = max(H, 0.5)                                            # a dome as round as it is tall
        t = np.clip(d / R, 0, 1)
        return H * np.sqrt(np.clip(t * (2 - t), 0, 1))
    if kind == "dished":                                           # a raised rim curving down into a shallow dish
        rim = max(min(r * 2, H * 2), 1.0)
        t = np.clip(d / rim, 0, 1)
        return H * (1 - 0.6 * np.sqrt(np.clip(t * (2 - t), 0, 1)))
    if kind == "rounded":
        r = min(r, H)
        t = np.clip(d / r, 0, 1)
        return (H - r) + r * np.sqrt(np.clip(t * (2 - t), 0, 1))
    if kind == "bevel":
        r = min(r, H)
        return (H - r) + np.minimum(d, r)
    if kind == "chiselled":
        return np.minimum(d * math.tan(math.radians(lay["angle"])), H)
    soft = min(0.6, H * 0.5)                                       # flat: the top edge just softened
    t = np.clip(d / soft, 0, 1)
    return (H - soft) + soft * np.sqrt(np.clip(t * (2 - t), 0, 1))


def layer_heights(inside, pitch, lay, xs=None, ys=None):
    """One layer's heights on the grid. Words are puffed letter by letter (the higher wins where they touch), so each
    letter stays a letter instead of melting into its neighbours."""
    if "_heights" in lay and xs is not None:                             # a moulding, a texture or a pressed model (C3)
        X, Y = np.meshgrid(xs, ys)
        return ndimage.gaussian_filter(np.asarray(lay["_heights"](X, Y), dtype=float), 0.8) * inside
    if lay["profile"] == "puffy":
        glyphs = lay.get("_glyphs")
        if glyphs and xs is not None and len(glyphs) > 1:
            z = np.zeros(inside.shape)
            for g in glyphs:
                m = makers._raster(g, xs, ys)
                if m.any():
                    z = np.maximum(z, inflate(m, pitch))
            z = z * inside
        else:
            z = inflate(inside, pitch)
        coarse = max(1.0, math.sqrt(inside.sum() / 90000.0))         # (how much coarser the dome was worked out)
        z = ndimage.gaussian_filter(z, max(2.0, 1.5 * coarse)) * inside   # (smooth away its grid ripples)
        top = z.max()
        return z * (lay["height"] / top) if top > 0 else z           # the widest part rises to the height asked for
    dist = ndimage.distance_transform_edt(inside) * pitch - pitch / 2
    return ndimage.gaussian_filter(profile_heights(dist, lay), 1.0) * inside


def build(layers, font, picture_cs=None, pitch=None, given=None, model_folder=None):
    """The relief: (solid, [(slot, colour part)], notes, outlines). Empty solid if nothing to make. `given`: each layer's
    outline already worked out (another tool's shapes), instead of making them from the layers."""
    outs = list(given) if given is not None else outlines(layers, font, picture_cs, model_folder)
    footprint = union(*[cs for cs, lay in zip(outs, layers) if lay["mode"] in ("raise", "blend") and not cs.is_empty()])
    if footprint.is_empty():
        return M(), [], [], outs
    b = footprint.bounds()
    span = max(b[2] - b[0], b[3] - b[1])
    if pitch is None:
        pitch = min(0.6, max(0.2, span / 600.0))                  # fine enough to be smooth (worked out 3x finer), quick enough
    pad = 2 * pitch
    xs = np.arange(b[0] - pad, b[2] + pad, pitch)
    ys = np.arange(b[1] - pad, b[3] + pad, pitch)
    X, Y = np.meshgrid(xs, ys)
    xs_f = (xs[:, None] + np.array([-1.0, 0.0, 1.0]) * pitch / 3).ravel()
    ys_f = (ys[:, None] + np.array([-1.0, 0.0, 1.0]) * pitch / 3).ravel()
    Z = np.zeros(X.shape)
    owner = np.full(X.shape, -1)                                   # which layer shows on top at each spot
    under_at = []                                                  # each layer's lowest standing height (for its colour part)
    pockets = []                                                   # inlays: (outline, floor height, depth)
    warn = []
    for i, (cs, lay) in enumerate(zip(outs, layers)):
        if cs.is_empty() or lay["mode"] == "hole":
            under_at.append(0.0)
            continue
        # worked out on a grid three times finer and averaged, so the edges are smooth instead of stepped
        fine_in = makers._raster(cs, xs_f, ys_f)
        if not fine_in.any():
            under_at.append(0.0)
            continue
        h = _pool(layer_heights(fine_in, pitch / 3, lay, xs_f, ys_f))
        cover = _pool(fine_in.astype(float))
        inside = cover > 0.5
        cx, cy = (np.mean(X[inside]), np.mean(Y[inside]))
        if lay["fade"] > 0:                                        # fades down towards one side
            a = math.radians(lay["fade_dir"])
            along = (X - cx) * math.cos(a) + (Y - cy) * math.sin(a)
            lo, hi = along[inside].min(), along[inside].max()
            t = (along - lo) / max(hi - lo, 1e-6)
            h = h * (1 - lay["fade"] * t)
        if lay["tilt"]:                                            # tips up towards one side
            a = math.radians(lay["tilt_dir"])
            along = (X - cx) * math.cos(a) + (Y - cy) * math.sin(a)
            h = h + np.where(inside, along * math.tan(math.radians(lay["tilt"])), 0)
            h = np.maximum(h, 0) * inside
        mode = lay["mode"]
        under_at.append(float(Z[inside].min()) + lay["lift"])
        if mode == "raise":
            new = Z + lay["lift"] * inside + h
            Z = np.where(cover > 0, np.maximum(new, Z), Z)
            owner = np.where(inside & (h > 0.02), i, owner)
        elif mode == "carve":
            Z = np.where(inside, np.maximum(Z - h - lay["lift"], 0.0), Z)
        elif mode == "inlay":                                      # a flat pocket, cut with its exact outline below
            here = float(Z[inside].min())                          # the pocket keeps 0.8 mm of floor under it, so it never cuts through
            if here - lay["height"] < 0.8:
                deep = round(max(0.4, here - 0.8), 2)
                if deep < lay["height"]:
                    warn.append(f"The inlay is {lay['height']:g} mm deep but there's only {here:.1f} mm under it, so its pocket is "
                                f"{deep:g} mm deep (it would cut right through). Its plug is made to match.")
                    lay["height"] = deep
            pockets.append((cs, float(Z[inside].max()) - lay["height"], lay["height"]))
        elif mode == "blend":
            new = lay["lift"] + h
            win = inside & (new > Z)
            Z = np.where(win, new, Z)
            owner = np.where(win, i, owner)
        elif mode == "lower":
            new = lay["lift"] + h
            Z = np.where(inside, np.minimum(Z, new), Z)
    top = float(Z.max())
    if top <= 0.05:
        return M(), [], [], outs
    # the solid: the height map (a block with a shaped top) cut to the exact outline
    floor = 0.05
    grid = np.maximum(Z, floor)
    field = _heightfield(grid[::-1], pitch).translate((xs[0], ys[0], 0.0))
    solid = field ^ extrude(footprint, top + 1.0)
    holes = union(*[cs for cs, lay in zip(outs, layers) if lay["mode"] == "hole" and not cs.is_empty()] +
                  [CS.circle(LOOP_HOLE / 2, 48).translate(lay["_loop_at"]) for lay in layers if "_loop_at" in lay])
    if not holes.is_empty():
        solid = solid - extrude(holes, top + 2.0, -1.0)
    for cs, floor_z, depth in pockets:                              # exact walls, so the plug's fit gap is what it says
        solid = solid - extrude(cs, top + 2.0 - max(floor_z, 0.0), max(floor_z, 0.0))
    solid = M.compose([p for p in solid.decompose() if p.volume() > 0.5]) if not solid.is_empty() else solid
    solid = solid.simplify(0.015)                                   # (flat areas need few triangles; the curves keep theirs)
    # colours: where each layer shows on top, from its lowest standing height upwards
    parts = []
    slots = [lay["slot"] for lay in layers]
    base_slot = next((lay["slot"] for lay in layers if lay["mode"] in ("raise", "blend")), 1)
    rest = solid
    by_slot = {}
    for i, lay in enumerate(layers):
        if lay["slot"] == base_slot or lay["mode"] not in ("raise", "blend"):
            continue
        region = _region(owner == i, xs, ys, pitch) ^ outs[i]
        if not region.is_empty():
            by_slot.setdefault(lay["slot"], []).append((region, max(under_at[i], 0.0) + 0.01))
    used = M()
    for slot, pieces in by_slot.items():
        block = M.batch_boolean([extrude(region, top + 2.0 - z0, z0) for region, z0 in pieces], manifold3d.OpType.Add) - used
        part = solid ^ block                                       # (each colour cut by its own block, and the rest by the
        part = M.compose([p for p in part.decompose() if p.volume() > 0.3]) if not part.is_empty() else part
        if part.is_empty():                                        #  same blocks, so no thin skins are left between them)
            continue
        parts.append((slot, part))
        used = used + block
    if not used.is_empty():
        rest = solid - used
    rest = M.compose([p for p in rest.decompose() if p.volume() > 0.3]) if not rest.is_empty() else rest   # (no slivers)
    parts.insert(0, (base_slot, rest))
    notes = warn
    del slots
    return solid, parts, notes, outs


def _pool(a):
    """Average each 3 x 3 block of a fine grid into one spot of the normal grid."""
    ny, nx = a.shape[0] // 3, a.shape[1] // 3
    return a[:ny * 3, :nx * 3].reshape(ny, 3, nx, 3).mean(axis=(1, 3))


def _region(mask, xs, ys, pitch):
    """A flat shape covering the grid spots in a mask (slightly grown, then cut to the layer's exact outline)."""
    from skimage import measure
    if not mask.any():
        return CS()
    padded = np.pad(mask.astype(float), 1)
    polys = []
    for c in measure.find_contours(padded, 0.5):
        pts = [(xs[0] + (cx - 1) * pitch, ys[0] + (cy - 1) * pitch) for cy, cx in c]
        if len(pts) >= 3:
            polys.append(pts)
    if not polys:
        return CS()
    cs = CS(polys, manifold3d.FillRule.EvenOdd)
    return cs.offset(pitch * 0.75, ROUND)


def _heightfield(heights, pitch):
    from .pictures import heightfield
    return heightfield(heights, pitch)


# ----------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------
def _L(**k):
    return {**LAYER_DEFAULT, **k}


PRESETS = {
    # sizes from makers' listings and guides: keychain ~60 mm long, 2 mm backer + ~2.5 mm letters, 4.5 mm hole in a tab
    # with 3+ mm round it; coin 40 mm, 3.5 mm, a 1.2 mm rim raised 0.6 mm; coaster 100 mm, 4 mm, a lip so a mug sits flat;
    # plaque 150 mm, 5 mm; signs a dark base with light raised letters (see research/relief-shapes.md)
    "puffy_keychain": {"name": "Puffy name keychain", "layers": [
        _L(what="border", of=1, gap=2.0, loop="left", profile="rounded", height=2.0, edge=0.8, slot=1),
        _L(what="text", text="Mia", font="Fredoka Bold", size=20.0, weight=0.7, spacing=-0.04, profile="puffy", height=2.6,
           mode="raise", slot=2)]},
    "chiselled_sign": {"name": "Sign with chiselled letters", "layers": [
        _L(what="shape", shape="sign", width=200.0, profile="bevel", height=6.0, edge=2.5, slot=3),
        _L(what="text", text="The Smiths", font="DM Serif Display", size=34.0, weight=0.9, profile="chiselled", height=3.0,
           angle=45.0, mode="raise", slot=1)]},
    "carved_sign": {"name": "Carved sign (V-carved)", "layers": [
        _L(what="shape", shape="sign", width=200.0, profile="bevel", height=8.0, edge=2.5, slot=3),
        _L(what="text", text="The Smiths", font="DM Serif Display", size=34.0, weight=0.7, profile="chiselled", height=3.0,
           angle=60.0, mode="carve", slot=3)]},
    "coin": {"name": "Coin or medallion", "layers": [
        _L(what="shape", shape="circle", width=40.0, profile="rounded", height=3.5, edge=0.6, slot=1),
        _L(what="shape", shape="circle", width=37.6, profile="flat", height=0.6, mode="carve", slot=1),
        _L(what="text", text="2026", font="Fredoka Bold", size=9.0, weight=0.3, profile="rounded", height=1.0, edge=0.5,
           y=1.0, mode="raise", slot=2),
        _L(what="shape", shape="star", width=6.0, profile="chiselled", height=0.9, angle=35.0, y=10.5, mode="raise", slot=1),
        _L(what="shape", shape="laurel", width=29.0, profile="rounded", height=1.0, edge=0.5, mode="raise", slot=1)]},
    "coaster": {"name": "Coaster", "layers": [
        _L(what="shape", shape="circle", width=100.0, profile="rounded", height=4.0, edge=1.2, slot=4),
        _L(what="shape", shape="circle", width=94.0, profile="flat", height=2.0, mode="carve", slot=4),
        _L(what="shape", shape="heart", width=42.0, profile="puffy", height=1.8, mode="raise", slot=5)]},
    "plaque": {"name": "Wall plaque", "layers": [
        _L(what="shape", shape="cloud", width=150.0, profile="rounded", height=5.0, edge=1.8, slot=1),
        _L(what="text", text="Welcome", font="Chewy", size=26.0, weight=0.6, profile="puffy", height=2.6, x=-10.0, mode="raise", slot=6),
        _L(what="shape", shape="sprig", width=36.0, profile="rounded", height=1.8, edge=0.7, x=58.0, y=0.0, turn=35.0,
           mode="raise", slot=6)]},
}


# ----------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------
def relief_maker(s, output, folder=None, bed=None):
    names = [n.strip() for n in str(s.get("names") or "").splitlines() if n.strip()][:30]
    if names:                                                      # a batch: one relief per name, each on its own plate (C5)
        return _batch(s, output, folder, bed, names)
    made = Made()
    layers = read_layers(s["layers"]) or read_layers(json.dumps(PRESETS["puffy_keychain"]["layers"]))
    if output == "laser":
        return _laser_layers(s, layers, folder, made)
    picture_cs = None
    if any(lay["what"] == "picture" for lay in layers) and folder is not None:
        picture_cs = _picture_outline(s, folder, made)
    solid, parts, notes, outs = build(layers, s["font"], picture_cs, model_folder=folder)
    for n, lay in enumerate(layers, 1):
        if lay.get("_problem"):
            made.warnings.append(f"Layer {n}: {lay['_problem']}")
        if lay["what"] in ("sweep", "texture") and "_heights" not in lay:
            made.warnings.append(f"Layer {n} goes {'along' if lay['what'] == 'sweep' else 'over'} another layer: choose which one.")
    if solid.is_empty():
        made.warnings.append("There's nothing to make yet: give the first layer some words or a shape.")
        return made
    b = solid.bounding_box()
    solid_xy = (-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, 0.0)
    for slot, part in parts:
        made.add(slot, part.translate(solid_xy), "relief" if slot == parts[0][0] else f"colour {slot}")
    _inlay_plugs(made, layers, outs, solid_xy, b)
    _back(made, s, layers, solid, solid_xy, b, folder)
    made.view = 0.5                                                # (seen from above and in front, so the domes and bevels show)
    made.notes.append(f"It's {b[3] - b[0]:.0f} x {b[4] - b[1]:.0f} mm and {b[5]:.1f} mm tall at its highest. Print it face up, flat "
                      "side down, with no supports: every edge rises from a straight wall.")
    if len(parts) > 1:
        lows = sorted({round(min(p.bounding_box()[2] for _, p in parts[1:]), 1)})
        made.notes.append("Each layer prints in its own colour. With one nozzle, swap filament at "
                          + ", ".join(f"{z:g} mm" for z in lows) + " (the colours that start higher simply begin there).")
    if any(lay["profile"] in ("puffy", "rounded") for lay in layers):
        made.notes.append("Domes look smoothest with fine layers: turn on your slicer's adaptive (variable) layer height, or use "
                          "0.12 mm layers. (Ironing only smooths flat tops.)")
    thin = [lay for lay, cs in zip(layers, outs) if lay["what"] == "text" and not lay["line"] and not cs.is_empty()
            and cs.offset(-0.8, ROUND).offset(0.8, ROUND).area() < 0.85 * cs.area()]
    if thin:
        made.warnings.append("Some letters have strokes thinner than 1.6 mm, which print weakly and can snap. Make the letters "
                             "bigger, choose a bolder font, or raise \"Letter weight\".")
    for n, lay in enumerate(layers, 1):
        if lay.get("_crossings"):
            made.warnings.append(f"Layer {n}'s drawn outline crosses itself ({len(lay['_crossings'])} place{'s' if len(lay['_crossings']) != 1 else ''}, "
                                 "shown in red in its drawing). Move a point so the lines don't cross.")
        if lay["what"] == "text" and lay["line"] and lay["pen"] < 0.8:
            made.warnings.append(f"Layer {n}'s single-line letters are drawn {lay['pen']:g} mm wide: under 0.8 mm they print poorly. Use 0.8 mm or more.")
    if any("_loop_at" in lay for lay in layers):
        made.notes.append(f"The keyring hole is {LOOP_HOLE:g} mm across, in a solid tab, so a split ring or clasp goes through.")
    made.notes += notes
    return made


INLAY_PROUD = 0.4          # a plug stands this much above the surface, to sand or file flush


def _inlay_plugs(made, layers, outs, shift, box):
    """Each inlay layer's plug, printed beside the relief: its outline less your push-fit gap, as deep as the pocket plus a
    little to sand flush."""
    from . import calibrate
    g = float(calibrate.current()["fit"])
    x = box[3] + shift[0] + 8.0
    n = 0
    for lay, cs in zip(layers, outs):
        if lay["mode"] != "inlay" or cs.is_empty():
            continue
        plug = cs.offset(-g, ROUND, 2.0, 48)
        if plug.is_empty():
            continue
        pb = plug.bounds()
        made.add(lay["slot"], extrude(plug.translate((x - pb[0], shift[1])), lay["height"] + INLAY_PROUD), "inlay plug")
        x += (pb[2] - pb[0]) + 6.0
        n += 1
    if n:
        made.notes.append(f"Each inlay prints as a plug beside the relief, {g:g} mm smaller all round than its pocket and {INLAY_PROUD:g} mm "
                          "taller, in its own colour. Press or glue it in, then sand it flush.")


PIN_D, PIN_HOLE, PIN_DEEP = 1.75, 1.95, 4.0      # filament as pins between the two halves of a medallion


def _back(made, s, layers, front, shift, box, folder):
    """A back for a two-sided medallion: the same relief again, or words on the back. Both halves print face up and are glued
    back to back on two short bits of filament. (The back isn't mirrored: it is turned over once to glue it on and once more
    to look at it, so it reads the way it printed.)"""
    how = s.get("back") or "plain"
    if how == "plain":
        return
    if how == "same":
        back = front
    else:                     # the front's own outline (so it matches, whatever layer 1 is), with the words raised on it
        foot = front.project()
        if foot.is_empty():
            return
        base = layers[0] if layers else {}
        base_h = float(base.get("height", 2.0)) + float(base.get("lift", 0.0)) if base.get("mode") in ("raise", "blend") else 2.0
        base_h = max(1.2, base_h)
        plate = extrude(foot, base_h)
        fb = foot.bounds()
        words = dict(LAYER_DEFAULT, what="text", text=str(s.get("back_text") or "Back")[:60],
                     size=max(5.0, min(float(base.get("size", 12)) * 0.6, (fb[3] - fb[1]) * 0.45)),
                     profile="rounded", height=1.2, slot=layers[-1]["slot"] if len(layers) > 1 else 2)
        said, _, _, _ = build(read_layers(json.dumps([words])), s["font"], None, model_folder=folder)
        back = plate
        if not said.is_empty():
            wb = said.bounding_box()
            room = 0.85 * (fb[2] - fb[0]) / max(wb[3] - wb[0], 1e-6)
            if room < 1:                                            # long words are narrowed to fit the back
                said = said.scale((room, room, 1.0))
                wb = said.bounding_box()
            said = said.translate(((fb[0] + fb[2]) / 2 - (wb[0] + wb[3]) / 2, (fb[1] + fb[3]) / 2 - (wb[1] + wb[4]) / 2, base_h - 0.01))
            back = plate + said
    if back.is_empty():
        return
    bb = back.bounding_box()
    back = back.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2 - (bb[4] - bb[1]) / 2 - (box[4] - box[1]) / 2 - 8.0, 0.0))
    base_h = layers[0]["height"] if layers and layers[0]["mode"] in ("raise", "blend") else 0.0
    if base_h >= PIN_DEEP + 1.0:                                    # two pin holes in each half, in the same places once turned over
        a = 0.28 * (box[3] - box[0])
        hole = lambda c: M.cylinder(PIN_DEEP + 0.01, PIN_HOLE / 2, PIN_HOLE / 2, 24).translate((c[0], c[1], -0.01))   # noqa: E731
        bb2 = back.bounding_box()
        cy_back = (bb2[1] + bb2[4]) / 2
        holes_front = [hole((shift[0] + sx * a + (box[0] + box[3]) / 2, shift[1] + (box[1] + box[4]) / 2)) for sx in (-1, 1)]
        holes_back = [hole((shift[0] + sx * a + (box[0] + box[3]) / 2, cy_back)) for sx in (-1, 1)]
        made.solids = [(sl, sol - holes_front[0] - holes_front[1] if name in ("relief",) else sol, name) for sl, sol, name in made.solids]
        back = back - holes_back[0] - holes_back[1]
        made.notes.append(f"Glue the two halves back to back. Push two {PIN_DEEP * 2 - 0.5:g} mm bits of {PIN_D:g} mm filament into the "
                          "holes as pins, so they line up.")
    else:
        made.notes.append("Glue the two halves back to back (the base is too thin for pin holes, so line them up by eye).")
    made.add(layers[0]["slot"] if layers else 1, back, "back")


def _laser_layers(s, layers, folder, made):
    """The relief cut from sheets (plywood, card, acrylic) and stacked: one sheet for every sheet-thickness of height, each
    with the next sheet's outline scored on it so the stack lines up. Inlays are cut out of the top and as loose plugs."""
    from . import text2d
    sheet = float(s.get("sheet") or 3.0)
    kerf = float(s.get("kerf") or 0.1)
    solid, _, _, outs = build(layers, s["font"], None, model_folder=folder)
    if solid.is_empty():
        made.warnings.append("There's nothing to cut yet: give the first layer some words or a shape.")
        return made
    top = solid.bounding_box()[5]
    want = int(math.ceil(top / sheet - 0.05))
    n = max(1, min(30, want))                                       # (a sheet takes whatever starts within it: thin words on top too)
    if want > 30:
        made.warnings.append(f"It is {top:.0f} mm tall, which is {want} sheets of {sheet:g} mm; I stop at 30, so the top "
                             f"{top - 30 * sheet:.0f} mm is left off. Use thicker sheets, or make it lower.")
    sections = []
    for k in range(n):
        cs = solid.slice(min(top - 0.05, k * sheet + 0.05))
        if not cs.is_empty():
            sections.append(cs.offset(kerf / 2, ROUND, 2.0, 48))            # (the laser burns away half the kerf on each side)
    x = 0.0
    for k, cs in enumerate(sections):
        b = cs.bounds()
        dx = x - b[0]
        made.cut(cs.translate((dx, -b[1])))
        if k + 1 < len(sections):
            made.cut(sections[k + 1].translate((dx, -b[1])), "score")
        num = text2d.text_shape(str(k + 1), "Arial", 4.0)
        if not num.is_empty():
            nb = num.bounds()
            made.cut(num.translate((dx + (b[0] + b[2]) / 2 - b[0] - (nb[0] + nb[2]) / 2, (b[3] - b[1]) / 2 - (nb[1] + nb[3]) / 2)), "engrave")
        x += (b[2] - b[0]) + 6.0
    plugs = [cs for lay, cs in zip(layers, outs) if lay["mode"] == "inlay" and not cs.is_empty()]
    for cs in plugs:
        b = cs.bounds()
        made.cut(cs.offset(kerf / 2, ROUND, 2.0, 48).translate((x - b[0], -b[1])))
        x += (b[2] - b[0]) + 6.0
    made.notes.append(f"{len(sections)} sheet{'s' if len(sections) != 1 else ''} of {sheet:g} mm, numbered from the bottom. Each has the "
                      "next one's outline scored on it: glue them in order, lining each up on its scored line.")
    if plugs:
        made.notes.append("Cut the inlay plugs from a different colour or wood and glue them into their holes in the top sheet.")
    made.notes.append("Smooth domes and bevels come out as steps on a laser; the more sheets (thinner material), the smoother.")
    return made


def _batch(s, output, folder, bed, names):
    """One relief per name: the first layer of words takes each name in turn. Each is its own plate (its own file)."""
    first = dict(s)
    first["names"] = ""
    layers = read_layers(s["layers"]) or read_layers(json.dumps(PRESETS["puffy_keychain"]["layers"]))
    which = next((k for k, lay in enumerate(layers) if lay["what"] == "text"), None)
    if which is None:
        made = relief_maker(first, output, folder, bed)
        made.warnings.append("A list of names needs a layer of words to put them in. Add one.")
        return made
    plates, made = [], None
    for n, name in enumerate(names):
        raw = json.loads(s["layers"]) if isinstance(s["layers"], str) and s["layers"].strip() else [{k: v for k, v in lay.items()} for lay in layers]
        raw[which]["text"] = name
        one = relief_maker({**first, "layers": json.dumps(raw)}, output, folder, bed)
        if made is None:
            made = one
        if output == "3d" and one.solids:
            plates.append({"id": f"name{n + 1}", "title": name, "objects": [{"name": name, "parts": list(one.solids)}]})
        elif output == "laser" and n:
            b = max((cs.bounds()[3] for _, cs in made.laser), default=0.0)
            for role, cs in one.laser:
                made.laser.append((role, cs.translate((0.0, b + 8.0))))
    if output == "3d" and plates:
        made.plates = plates
        made.notes.insert(0, f"{len(plates)} names, each on its own plate (its own file to print), like the first one shown here.")
    elif output == "laser":
        made.notes.insert(0, f"{len(names)} names, one row each.")
    return made


def _picture_outline(s, folder, made):
    """The outline of the chosen picture (everything that isn't background)."""
    from .pictures import picture_file
    from . import puzzle
    from . import cad_extras
    try:
        path = picture_file(s, folder, made)
        cs = puzzle.silhouette(path) if hasattr(puzzle, "silhouette") else cad_extras.picture_outline(path, 100)
    except Exception:
        made.warnings.append("I couldn't find an outline in that picture: use dark shapes on a light background.")
        cs = None
    return cs


def _more():
    from . import relief_more
    return relief_more


TEMPLATES = {
    "relief_maker": {
        "title": "Relief shapes", "group": GROUP, "outputs": ["3d", "laser"], "build": relief_maker,
        "needs_folder": True,
        "picture_style": "Create one instantly recognizable subject as a bold, solid, filled black silhouette, centered on a completely plain white background. Use chunky connected forms, smooth contours, and generous negative spaces that survive printing at 2 to 6 cm wide. Include no text, gray, shading, texture, outlines-only drawing, tiny details, thin parts, or detached islands; every stroke and gap should remain roughly 2 mm wide at a 5 cm print.",
        "about": "Turn names and shapes into raised 3D reliefs: puffy balloon letters, chiselled signs, coins, coasters and plaques. "
                 "Build it in layers (raise, carve, blend), each in its own colour, starting from a ready preset.",
        "fields": [F("layers", "Layers", "layers", json.dumps(PRESETS["puffy_keychain"]["layers"]),
                     presets={k: {"name": v["name"], "layers": v["layers"]} for k, v in PRESETS.items()},
                     options_extra={"what": WHATS, "profile": PROFILES, "mode": MODES, "shape": SHAPES, "follow": FOLLOWS, "copies": COPIES,
                                    "combine": COMBINES, "sprof": _more().SWEEPS, "tex": _more().TEXTURES, "view": _more().VIEWS}),
                   F("font", "Font (for words without their own)", "font", "Fredoka Bold"),
                   F("picture", "Picture (for a layer made from a picture's outline: its dark parts)", "picture", "sample:reindeer"),
                   F("names", "A list of names (one per line): one each, on its own plate", "lines", ""),
                   F("back", "The back", "choice", "plain", options={"plain": "Plain and flat", "same": "The same relief (glue two back to back)",
                                                                     "words": "Words on the back (glue two back to back)"}, only="3d"),
                   makers.when(F("back_text", "Words on the back", "text", "With love"), back=["words"]),
                   F("sheet", "Sheet thickness (laser)", "mm", 3.0, min=1.0, max=12.0, step=0.5, only="laser"),
                   F("kerf", "Laser kerf (how much it burns away)", "mm", 0.1, min=0.0, max=0.5, step=0.02, only="laser")]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
