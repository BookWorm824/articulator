"""The wrap-wing keychain (an idea tool: Build list item 22, from the bat keychain reel).

A small chunky character printed flat in one go, its wings (or petals, a cloak) made of flat panels joined by print-in-place
hinges, so they fold up round it like a cloak and fan out wide again; a keyring loop on its head.

  wing      a wing outline cut into panels at upright fold lines, a hinge on every fold
  hinges    six-sided knuckles lying on the bed (no supports), the pin held by the inner panel, your hinge gap all round;
            the knuckles stand a little proud of the panels, like the bones of a wing, in a second colour
  body      the character: a soft domed shape (from a built-in character or your own picture's outline) with its face in
            a second colour, and a loop for the keyring

Every hinge is wiggle-checked: how far the wing folds from that fold outwards, and that nothing printed stuck.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round


# ----------------------------------------------------------------------------
# Hinges along an upright fold line (along y), lying on the bed
# ----------------------------------------------------------------------------
def fold_hinge(x, y0, y1, knuckle=6.0, gap=0.35, thick=2.4, n=None):
    """A print-in-place hinge on the fold line x, from y0 to y1, with cone pins: each of the inner panel's knuckles has a
    45 degree cone on its end that sits in a matching socket in the next knuckle (so there is no pin to bridge and nothing
    overhangs). Returns (inner part: its knuckles, cones and strips; outer part: its knuckles and strips; clear; height)."""
    length = y1 - y0
    n = n or 3                                                # three knuckles: the inner panel holds both ends, the outer the middle
    Rk = knuckle / math.sqrt(3)
    zc = knuckle / 2
    rc = knuckle * 0.3                                        # the cone's base radius (it sticks out as far again: 45 degrees)
    s = (length - (n - 1) * gap) / n
    clear = Rk + gap
    hexa = CS.circle(Rk, 6)                                   # (points to the sides, flat sides top and bottom: it lies flat on the bed)
    grow = gap * math.sqrt(2)                                 # (a 45 degree cone's surface moved out by the gap)
    inner, outer = M(), M()
    for i in range(n):
        ya = y0 + i * (s + gap)
        k = hexa.extrude(s).rotate((-90, 0, 0)).translate((x, ya, zc))             # lying along +y
        if i % 2 == 0:
            strip = M.cube((clear + 1.2, s, thick)).translate((x - clear - 1.2, ya, 0))
            cones = M()
            if i + 1 < n:                                     # pointing on into the next knuckle
                cones = cones + M.cylinder(rc, rc, 0.0, 32).rotate((-90, 0, 0)).translate((x, ya + s, zc))
            if i > 0:                                         # and back into the one before
                cones = cones + M.cylinder(rc, rc, 0.0, 32).rotate((90, 0, 0)).translate((x, ya, zc))
            inner = inner + k + strip + cones
        else:
            strip = M.cube((clear + 1.2, s, thick)).translate((x, ya, 0))
            sockets = M.cylinder(rc + grow, rc + grow, 0.0, 32).rotate((-90, 0, 0)).translate((x, ya - gap, zc)) +                 M.cylinder(rc + grow, rc + grow, 0.0, 32).rotate((90, 0, 0)).translate((x, ya + s + gap, zc))
            outer = outer + ((k + strip) - sockets)
    return inner, outer, clear, zc


# ----------------------------------------------------------------------------
# Wings
# ----------------------------------------------------------------------------
def bat_wing(span, height, panels):
    """One bat wing (the right one), from x = 0 at the body outwards: finger tips poking up at every fold, scallops of wing
    skin between them along the bottom. Returns (outline, fold x positions)."""
    folds = [span * k / panels for k in range(panels)]
    top, bottom = [], []
    for k in range(panels + 1):
        x = span * k / panels
        h = height * (1 - 0.32 * (k / panels) ** 1.3)
        top.append((x, h / 2 + 3.0 * (k > 0)))                  # finger tips
    pts = [(0.0, height / 2 - 2)]
    for k in range(1, panels + 1):
        x0, x1 = span * (k - 1) / panels, span * k / panels
        y0, y1 = top[k - 1][1], top[k][1]
        mid = ((x0 + x1) / 2, (y0 + y1) / 2 - height * 0.08)   # a dip between finger tips
        pts += [mid, (x1, y1)]
    # the bottom: scallops curving up between the fingers
    bot_y = [-height / 2 * (1 - 0.45 * (k / panels)) for k in range(panels + 1)]
    for k in range(panels, 0, -1):
        x1, x0 = span * k / panels, span * (k - 1) / panels
        for t in np.linspace(0, 1, 9)[1:]:
            xx = x1 + (x0 - x1) * t
            yy = bot_y[k] + (bot_y[k - 1] - bot_y[k]) * t + math.sin(math.pi * t) * min((x1 - x0) * 0.42, height * 0.3)
            pts.append((xx, yy))
    return CS([pts], manifold3d.FillRule.NonZero), folds


def wing_panels(outline, folds, clear, thick=2.4):
    """The wing outline cut into panels between the fold lines (each fold line leaves room for its hinge), raised `thick`.
    Returns [(panel solid, (y0, y1) the fold's usable length on its inner side)]."""
    b = outline.bounds()
    edges = list(folds) + [b[2] + 50]
    out = []
    for k in range(len(folds)):
        x0 = edges[k] + clear
        x1 = edges[k + 1] - clear if k + 1 < len(folds) else edges[k + 1]
        strip = CS.square((x1 - x0, b[3] - b[1] + 40)).translate((x0, b[1] - 20))
        cs = outline ^ strip
        if cs.is_empty():
            continue
        bits = sorted(cs.decompose(), key=lambda q: -q.area())
        out.append(bits[0])                                   # (a loose crumb of a panel would print as a loose bit: left out)
    return out


def fold_span(a, b, x, clear, margin=1.5):
    """Where two neighbouring panels both reach the fold line x: the y range a hinge there can use."""
    def reach(cs, side):
        band = CS.square((1.0, 400)).translate((x + side * (clear + 0.2) - (1.0 if side < 0 else 0.0), -200))
        q = cs ^ band
        return None if q.is_empty() else q.bounds()
    ra, rb = reach(a, -1), reach(b, 1)
    if ra is None or rb is None:
        return None
    y0, y1 = max(ra[1], rb[1]) + margin, min(ra[3], rb[3]) - margin
    return (y0, y1) if y1 - y0 > 8 else None


def _ell(cx, cy, w, h, n=96):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return CS([[(float(cx + w / 2 * math.cos(x)), float(cy + h / 2 * math.sin(x))) for x in a]])


def _root(span, height, share=0.62):
    """A band along the body edge, so every style's first panel meets its fold along a good length."""
    return CS.square((span * 0.18, height * share)).translate((0.0, -height * share / 2))


def butterfly_wing(span, height, panels):
    """A butterfly's two wings on one side: a big upper wing and a smaller lower one."""
    cs = _ell(span * 0.5, height * 0.2, span * 1.0, height * 0.62) + _ell(span * 0.38, -height * 0.24, span * 0.74, height * 0.46)
    band = CS.square((span * 0.86, height * 0.3)).translate((0.0, -height * 0.12))      # (so every panel is one piece)
    cs = (cs + band + _root(span, height, 0.7)) ^ CS.square((span + 1, height * 2)).translate((0.0, -height))
    return cs, [span * k / panels for k in range(panels)]


def feather_wing(span, height, panels):
    """A bird's or an angel's wing: a rounded top, rows of feather scallops along the bottom, shorter towards the tip."""
    pts = []
    for k in range(41):
        x = span * k / 40
        pts.append((x, height / 2 * (1 - 0.35 * (x / span) ** 2) * (0.9 + 0.1 * math.cos(math.pi * x / span))))
    cs = CS([pts + [(span, -height * 0.05), (0.0, -height * 0.1)]], manifold3d.FillRule.NonZero)
    n = panels * 3
    for k in range(n):                                        # feather tips hanging below
        x = span * (k + 0.5) / n
        L = height * (0.62 - 0.32 * x / span)
        cs = cs + _ell(x, -L / 2 + height * 0.05, span / n * 1.15, L)
    return cs ^ CS.square((span + 1, height * 2)).translate((0.0, -height)), [span * k / panels for k in range(panels)]


def petal_wing(span, height, panels):
    """Petals: one rounded petal for every panel, joined along a band through their middles, longest nearest the body."""
    cs = _root(span, height, 0.4) + CS.square((span * 0.96, height * 0.28)).translate((0.0, -height * 0.14))
    for k in range(panels):
        x = span * (k + 0.5) / panels
        h = height * (1 - 0.18 * k / max(panels - 1, 1))
        cs = cs + _ell(x, 0.0, span / panels * 1.02, h)
    return cs, [span * k / panels for k in range(panels)]


def dragon_wing(span, height, panels):
    """A dragon's wing: like a bat's, with longer pointed finger tips and a spike at the wrist."""
    cs, folds = bat_wing(span, height, panels)
    for k in range(1, panels + 1):
        x = span * k / panels
        y = height * (1 - 0.32 * (k / panels) ** 1.3) / 2 + 3.0
        cs = cs + CS([[(x - 3.2, y - 3.0), (x + 1.2, y - 1.0), (x + 1.5, y + 6.0)]], manifold3d.FillRule.NonZero)
    return cs, folds


WINGS = {"bat": bat_wing, "butterfly": butterfly_wing, "feather": feather_wing, "petal": petal_wing, "dragon": dragon_wing}


def loop(at, outer=11.0, hole=4.5, thick=4.0):
    """A keyring loop: a round tab with a hole (3 mm of plastic round a 4.5 mm hole)."""
    ring = CS.circle(outer / 2, 64) - CS.circle(hole / 2, 48)
    return ring.translate(at).extrude(thick)


# ----------------------------------------------------------------------------
# The keychain
# ----------------------------------------------------------------------------
def keychain(body_cs, wing_outline, folds, thick=2.4, body_h=7.0, knuckle=6.0, gap=0.35):
    """The body (domed, `body_h` tall) and both wings, hinged on every fold (the first fold joins the wing to the body).
    Returns {"body", "skin": [panels], "bones": [hinge parts], "moves": [(name, fixed, moving, moves)]}."""
    from . import relief
    clear = knuckle / math.sqrt(3) + gap
    wb = wing_outline.bounds()
    band = CS.square((1000, wb[3] - wb[1])).translate((-500, wb[1]))
    at_wing = body_cs ^ band                                   # the body where the wing meets it
    bb = (at_wing if not at_wing.is_empty() else body_cs).bounds()
    half = max(bb[2], -bb[0])
    # the first fold goes where the body's side is tall enough for a hinge: moved in from its widest point until the body
    # reaches the fold over at least `need` mm (a pear-shaped body is only widest over a short stretch)
    need = max(12.0, 0.3 * (wb[3] - wb[1]))
    edge = half - 2.5
    while edge > 4.0:                                          # (tried for real: the hinge the body and the first panel would share)
        trial_root = edge + clear
        trial_body = body_cs ^ CS.square((2 * edge, 1000)).translate((-edge, -500))
        first = wing_panels(wing_outline.translate((trial_root, 0.0)), [trial_root + f for f in folds], clear, thick)
        span = fold_span(trial_body, first[0], trial_root, clear) if first else None
        if span is not None and span[1] - span[0] >= need:
            break
        edge -= 0.5
    root = edge + clear                                        # the first fold, at the body's side where the wing joins
    keep = CS.square((2 * (root - clear), 1000)).translate((-(root - clear), -500))
    body_cs = body_cs ^ keep                                   # (its sides trimmed clear of the first hinges)
    lay = relief.read_layers('[{"what": "shape", "profile": "puffy", "height": %f}]' % body_h)
    body, _, _, _ = relief.build(lay, "", given=[body_cs])
    outline = wing_outline.translate((root, 0.0))
    fx = [root + f for f in folds]
    panels = wing_panels(outline, fx, clear, thick)
    skin = [p.extrude(thick) for p in panels]
    rims = [(p - p.offset(-1.6, ROUND, 2.0, 32)).extrude(0.8).translate((0, 0, thick - 0.01)) for p in panels]   # raised edges, like wing bones
    inner_cs = [body_cs] + panels[:-1]
    chain = []
    for k, x in enumerate(fx[: len(panels)]):
        span = fold_span(inner_cs[k], panels[k], x, clear)
        if span is None:                                       # never a wing left loose: say so instead
            raise ValueError(f"The {'wing' if k == 0 else 'fold'} can't be hinged on at this size (the parts meet over too short a "
                             "stretch). Try another body size or wing style.")
        inner, outer, _, zc = fold_hinge(x, span[0], span[1], knuckle, gap, thick)
        chain.append((k, inner, outer, x, zc))
    parts = {"body": body, "body_cs": body_cs, "skin": [], "bones": [], "rims": [], "moves": []}
    for side in (1, -1):
        mir = (lambda m: m) if side > 0 else (lambda m: m.mirror((1, 0, 0)))          # noqa: E731
        s_skin = [mir(s) + mir(r) for s, r in zip(skin, rims)]
        parts["rims"] += [mir(r) for r in rims]
        s_chain = [(k, mir(i), mir(o), x * side, zc) for k, i, o, x, zc in chain]
        parts["skin"] += s_skin
        parts["bones"] += [i for _, i, _, _, _ in s_chain] + [o for _, _, o, _, _ in s_chain]
        for k, inner, outer, x, zc in s_chain:                # at each fold, the panels from there outwards turn together
            moving = M.batch_boolean(s_skin[k:] + [o for kk, _, o, _, _ in s_chain if kk >= k] + [i for kk, i, _, _, _ in s_chain if kk > k],
                                     manifold3d.OpType.Add)
            fixed = M.batch_boolean([body] + s_skin[:k] + [i for kk, i, _, _, _ in s_chain if kk <= k] + [o for kk, _, o, _, _ in s_chain if kk < k],
                                    manifold3d.OpType.Add)
            moves = {"kind": "turn", "axis": [0.0, -float(side), 0.0], "at": [round(x, 2), 0.0, round(zc, 2)], "lo": 0.0, "hi": 180.0}
            parts["moves"].append((f"{'right' if side > 0 else 'left'} wing, fold {k + 1}", fixed, moving, moves))
    return parts


# ----------------------------------------------------------------------------
# Characters and the maker
# ----------------------------------------------------------------------------
def _characters():
    """The characters ChatGPT designed (research/wrapwing-art-direction.json, copied into wrapwing_characters.json)."""
    import json
    from pathlib import Path
    return {c["id"]: c for c in json.loads(Path(__file__).with_name("wrapwing_characters.json").read_text(encoding="utf-8"))["characters"]}


def body_from_picture(path, height=40.0):
    """A body from a black silhouette: (the whole body outline, the face: the white shapes inside it). `height` mm tall."""
    from . import cad_extras, makers
    cs = cad_extras.picture_outline(path, 100.0)
    rings = cs.to_polygons()

    def area(r):
        r = np.asarray(r)
        return 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
    outers = [r for r in rings if area(r) > 0]
    full = CS(outers, manifold3d.FillRule.Positive)
    full = sorted(full.decompose(), key=lambda q: -q.area())[0]          # the body (any specks left out)
    face = full - cs
    face = makers.union(*[q for q in face.decompose() if q.area() > 4.0]) if not face.is_empty() else face
    b = full.bounds()
    k = height / max(b[3] - b[1], 1e-6)
    mid = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    fit = lambda q: q.translate((-mid[0], -mid[1])).scale((k, k))           # noqa: E731
    full, face = fit(full), fit(face) if not face.is_empty() else face
    full = full.offset(-0.8, ROUND, 2.0, 32).offset(0.8, ROUND, 2.0, 32)     # (tiny notches smoothed)
    if not face.is_empty():
        face = face.offset(-0.4, ROUND, 2.0, 32).offset(0.6, ROUND, 2.0, 32) ^ full.offset(-1.0, ROUND, 2.0, 32)
    return full, face


def wrapwing_maker(s, output, folder=None, bed=None):
    from pathlib import Path
    from . import cad_fits, calibrate, makers, relief
    made = makers.Made()
    chars = _characters()
    own = s["character"] == "own"
    ch = chars.get(s["character"]) or next(iter(chars.values()))
    height = float(s["size"])
    try:
        if own:
            from .pictures import picture_file
            body_cs, face_cs = body_from_picture(picture_file(s, folder, made), height)
        else:
            body_cs, face_cs = body_from_picture(Path(__file__).with_name("wrapwing_bodies") / f"{ch['id']}.png", height)
    except Exception:                                          # noqa: BLE001
        made.warnings.append("I couldn't find a body in that picture: use a black silhouette on white, its face cut out in white.")
        return made
    style = s["wings"] if s["wings"] != "auto" else ch["wings"]
    panels = int(s["panels"]) if s["panels"] != "auto" else int(ch["panels"])
    where = s["loop"] if s["loop"] != "auto" else ch["loop"]
    surprise = s["surprise"] if s["surprise"] != "auto" else ch["surprise"]
    gap = max(0.35, float(calibrate.current()["hinge"]) + 0.1)
    bw, bh = makers.size_of(body_cs)
    span = bw * 1.05 + 4.0                                           # open, about three times as wide as the body (ChatGPT's critique)
    clear = 6.0 / math.sqrt(3) + gap
    if panels == 3 and span / 3 - 2 * clear < 13.0:                  # three folds only if each panel keeps 13 mm of wing
        if s["panels"] == "3":
            made.notes.append("Three folds would leave the wing panels too narrow on a body this size, so it has two. Make the body "
                              "bigger (about 52 mm) for three.")
        panels = 2
    tall = height * (0.85 if style in ("bat", "dragon") else 1.0)
    wing_cs, folds = WINGS[style](span, tall, panels)
    wing_cs = wing_cs.translate((0.0, height * 0.04))                 # (a little above the middle, under the head)
    try:
        parts = keychain(body_cs, wing_cs, folds, gap=gap)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    # the body's face and surprise: raised flat shapes on its dome, in their own colours
    slots = {"body": 1, "wings": 2, "bones": 3, "face": 4}
    lay = [{"what": "shape", "profile": "puffy", "height": 7.0, "slot": slots["body"]}]
    given = [parts["body_cs"]]
    if not face_cs.is_empty():
        lay.append({"what": "shape", "profile": "flat", "height": 0.8, "mode": "raise", "slot": slots["face"]})
        given.append(face_cs ^ parts["body_cs"])
    if surprise and surprise != "none":
        from .dough_kit import motif
        sp = motif(surprise, min(bw, bh) * 0.3).translate((0.0, -bh * 0.27))
        sp = sp ^ parts["body_cs"].offset(-2.0, ROUND, 2.0, 32)
        if not sp.is_empty():
            lay.append({"what": "shape", "profile": "rounded", "height": 1.0, "edge": 0.5, "mode": "raise", "slot": slots["bones"]})
            given.append(sp)
    import json
    solid, colour_parts, _, _ = relief.build(relief.read_layers(json.dumps(lay)), "", given=given)
    one_colour = s["colours"] == "details"
    for slot, part in colour_parts:
        made.add(slot, part, "body" if slot == slots["body"] else "face" if slot == slots["face"] else "surprise")
    # the loop for the keyring: on the head, or at the feet so it hangs upside down
    mid = parts["body_cs"] ^ CS.square((6.0, 1000)).translate((-3.0, -500))     # the body straight above / below its middle
    b = (mid if not mid.is_empty() else parts["body_cs"]).bounds()
    at = (0.0, b[3] + 2.5) if where == "head" else (0.0, b[1] - 2.5)           # (overlapping it by 3 mm, so it holds)
    made.add(slots["body"], loop(at), "keyring loop")
    # the wings: the skin, and the knuckles' tops (proud of the skin) as the bones, so colour changes only near the top
    top = M.cube((1000, 1000, 50)).translate((-500, -500, 2.4))
    for sk in parts["skin"]:
        made.add(slots["body"] if one_colour else slots["wings"], sk - top, "wing")
        made.add(slots["bones"], sk ^ top, "wing bones")                 # (the raised rims)
    for bo in parts["bones"]:
        made.add(slots["body"] if one_colour else slots["wings"], bo - top, "wing")
        made.add(slots["bones"], bo ^ top, "wing bones")
    made.solids = [(sl, makers.drop_specks(sol, 0.05), name) for sl, sol, name in made.solids]   # (no slivers from the colour cuts)
    made.solids = [(sl, sol, name) for sl, sol, name in made.solids if not sol.is_empty()]
    made.moves = [(n, f, m_, mv) for n, f, m_, mv in parts["moves"]]
    made.palette = [ch["colours"][k]["hex"] for k in ("body", "wings", "bones", "face")]
    allp = M.batch_boolean([sol for _, sol, _ in made.solids], manifold3d.OpType.Add)
    bb = allp.bounding_box()
    made.view = 0.15
    made.notes.append(f"{ch['name'] if not own else 'Your character'}: {ch['hero'] if not own else 'your own picture as the body.'}")
    made.notes.append(f"It is {bb[3] - bb[0]:.0f} mm across with the wings open and {bh:.0f} mm tall; the wings fold round it on "
                      f"{2 * panels} hinges ({gap:g} mm gaps, your hinge number plus a little). Under the wings: a {surprise} to find.")
    made.notes.append("Print it flat as it is: no supports and no brim (a brim glues the hinges together). Check the first layer is "
                      "clean (no squashed-out edges), then bend every fold a few times straight off the plate to free it. Never "
                      "print it smaller than this: the gaps would shrink and fuse.")
    if one_colour:
        made.notes.append("Body and wings in one filament, with the face, the surprise and the wing bones in their own colours: they "
                          "only change near the top, so a multi-colour printer wastes very little.")
    else:
        made.notes.append("Body and wings are different colours from the first layer up, so a multi-colour printer swaps a lot "
                          "(more time and waste). Choose \"one colour plus details\" to save it.")
    made.notes.append("A keychain, not a toy for small children: it has small hinged parts.")
    return made


def _join():
    from . import makers
    from .makers import F, when
    chars = _characters()
    from . import relief
    surprises = {"auto": "The character's own", "none": "None"}
    surprises.update({k: k.capitalize() for k in ["heart", "star", "bow", "paw", "crown", "flower", "snowflake", "note"] + list(relief.PIECES)})
    opts = {k: c["name"] for k, c in chars.items()}
    opts["own"] = "My own character (from a picture)"
    makers.TEMPLATES["wrapwing"] = {
        "title": "Wrap-wing keychain", "group": "Ornaments, tags and gifts", "outputs": ["3d"], "build": wrapwing_maker, "needs_folder": True,
        "picture_style": "Draw ONLY the character's body (no wings) as one solid black silhouette facing front, centred on pure white: chunky, "
                         "rounded, symmetric, no part thinner than 4 mm at 4 cm tall, with the face (eyes, mouth, cheeks) as simple white "
                         "cut-out shapes inside the black. No outlines-only drawing, no grey, no text.",
        "about": "A chunky little character on a keyring whose wings fold round it like a cloak and fan out wide, printed in one go "
                 "with hinges that work straight off the plate. Open the wings to find a surprise.",
        "fields": [F("character", "Character", "choice", next(iter(chars)), options=opts),
                   when(F("picture", "Your character's body (a black silhouette, face cut out in white)", "picture", "sample:reindeer"), character=["own"]),
                   F("wings", "Wings", "choice", "auto", options={"auto": "The character's own", "bat": "Bat", "dragon": "Dragon",
                                                                  "butterfly": "Butterfly", "feather": "Feathers", "petal": "Petals"}),
                   F("panels", "Folds in each wing", "choice", "auto", options={"auto": "The character's own", "2": "Two", "3": "Three"}),
                   F("loop", "Keyring loop", "choice", "auto", options={"auto": "The character's own", "head": "On its head",
                                                                       "feet": "At its feet (it hangs upside down)"}),
                   F("surprise", "Surprise under the wings", "choice", "auto", options=surprises),
                   F("size", "Body height", "mm", 40.0, min=32.0, max=60.0, step=2.0),
                   F("colours", "Colours", "choice", "full", options={"full": "Body and wings in different colours",
                                                                      "details": "One colour plus details (less waste)"})]}


_join()
