"""Extras a figure wears: a hat that fits itself to the figure's head.

The figure is your own model (made in Tripo, or a built-in sample). Articulator finds its head (above the neck),
finds the crown of the skull between any ears, and makes a hat that sits there: its underside is the shape of that
head, with a little room, opening straight down so the hat lifts off and drops back on. Ears that stand up get
their own notches. It can stay on with two small magnets or a peg; then a copy of the figure with the matching hole in
its head is made too. Your own model is never changed.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers
from .makers import CHOICE, MM, SLOT, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ADD = manifold3d.OpType.Add
GROUP = "Workshop"
ROOM = 0.35                 # the room between the hat and the head, all round (mm)
SKULL = 0.3                 # the crown starts where a level slice of the head is at least this much of its widest slice
STYLES = {"santa": "Santa hat", "party": "Party hat", "top": "Top hat", "elf": "Elf hat",
          "model": "Your own hat (a model from a picture: a crown, a wizard hat...)"}
HOLDS = {"magnets": "Two small magnets (round, 6 x 3 mm): one in the hat, one in the head", "peg": "A peg into a hole in the head",
         "shape": "Just its shape (it rests on the head)"}
MAGNET = (6.0, 3.0)         # the magnets: round, this wide and this thick (mm); the commonest small size
PEG = (4.0, 4.0)            # the peg: this wide and this long (mm)
FIGURE_COLOUR = "#d9a066"


def head_of(figure):
    """The figure's head: everything above its neck (or, if no neck can be seen, the top third of it)."""
    from . import limbs
    neck = limbs.find_neck(figure)
    if neck is not None:
        axis, at = np.array(neck["axis"]), np.array(neck["at"])
        return figure.trim_by_plane(tuple(float(v) for v in axis), float(axis @ at)), True
    b = figure.bounding_box()
    return figure.trim_by_plane((0, 0, 1), b[2] + 0.65 * (b[5] - b[2])), False


def crown_of(head):
    """Where a hat sits: the top of the skull, not the tips of the ears. Going down from the top of the head, the first
    level slice whose biggest piece is a good part of the head's widest slice is the skull.
    Returns {"at": (x, y, z) the middle of the crown, "width": how wide the head is} or None."""
    from .limbs import _islands
    b = head.bounding_box()
    zs = np.arange(b[5] - 0.5, b[2] + 0.5, -0.5)
    rows = [(_islands(head, z, 1.0) or [None])[0] for z in zs]
    most = max((r[1] for r in rows if r), default=0.0)
    if most <= 0:
        return None
    for z, r in zip(zs, rows):
        if r and r[1] >= SKULL * most:
            return {"at": (float(r[0][0]), float(r[0][1]), float(z)), "width": math.sqrt(4 * most / math.pi)}
    return None


def _ring(inner, outer, low, high, soft):
    """A ring with rounded edges, standing on z = low."""
    profile = CS.square((outer - inner, high - low)).translate((inner, low)).offset(-soft, manifold3d.JoinType.Round).offset(
        soft, manifold3d.JoinType.Round, circular_segments=24)
    return profile.revolve(72)


def _chain(*balls):
    """A soft, bending shape: balls of the sizes and places given, joined each to the next."""
    made = [M.sphere(r, 48).translate(at) for r, at in balls]
    return M.batch_boolean([M.batch_hull([a, b]) for a, b in zip(made, made[1:])], ADD)


def hat_shape(style, r):
    """A hat standing on z = 0 with its middle over 0, 0, for a crown `r` mm in radius: (main part, trim), solid all
    through (the head's shape is cut out of it afterwards)."""
    if style == "santa":
        body = _chain((0.98 * r, (0, 0, 0.3 * r)), (0.66 * r, (0.1 * r, 0, 1.0 * r)), (0.36 * r, (0.55 * r, 0, 1.5 * r)), (0.2 * r, (0.98 * r, 0, 1.5 * r)))
        trim = _ring(0.55 * r, 1.14 * r, 0.0, 0.5 * r, 0.16 * r) + M.sphere(0.3 * r, 48).translate((1.16 * r, 0, 1.38 * r))
    elif style == "party":
        body = M.cylinder(2.3 * r, 0.98 * r, 0.06 * r, 72)
        trim = _ring(0.6 * r, 1.08 * r, 0.0, 0.3 * r, 0.1 * r) + M.sphere(0.22 * r, 48).translate((0, 0, 2.3 * r))
    elif style == "elf":                                      # a tall cone that flops over to one side, a bell on its tip, a zigzag cuff
        body = _chain((0.95 * r, (0, 0, 0.35 * r)), (0.55 * r, (0.05 * r, 0, 1.25 * r)), (0.3 * r, (0.35 * r, 0, 2.0 * r)),
                      (0.17 * r, (0.85 * r, 0, 2.3 * r)), (0.12 * r, (1.3 * r, 0, 2.2 * r)))
        cuff = _ring(0.55 * r, 1.12 * r, 0.0, 0.5 * r, 0.12 * r)
        for k in range(10):                                   # the cuff's top edge in points (they point up: nothing overhangs)
            a = 2 * math.pi * (k + 0.5) / 10
            notch = M.cylinder(0.32 * r, 0.0, 0.2 * r, 4).rotate((0, 0, 45)).scale((1.0, 0.5, 1.0)) \
                .translate((0, 0, 0.18 * r)).rotate((0, 0, math.degrees(a)))
            cuff = cuff - notch.translate((1.12 * r * math.cos(a), 1.12 * r * math.sin(a), 0.0))
        trim = cuff + M.sphere(0.26 * r, 48).translate((1.42 * r, 0, 2.05 * r))
    else:                                                     # a top hat
        body = M.cylinder(1.5 * r, 0.86 * r, 0.9 * r, 72).translate((0, 0, 0.1 * r)) + _ring(0.3 * r, 1.4 * r, 0.0, 0.2 * r, 0.07 * r)
        trim = _ring(0.8 * r, 0.93 * r, 0.2 * r, 0.52 * r, 0.03 * r)
    body = body.trim_by_plane((0, 0, 1), 0.0)
    trim = trim.trim_by_plane((0, 0, 1), 0.0)
    return body - trim, trim


def room_for(head, at, r, tall):
    """The space the head needs inside a hat: the head near the crown, measured from above, with ROOM all round, and
    everything below it, so the hat lifts straight off and drops straight on (no ledge can catch under an ear)."""
    from scipy import ndimage
    from . import pendant
    near = head ^ M.cylinder(tall + 6 * r, 1.8 * r, 1.8 * r, 48).translate((at[0], at[1], at[2] - 3 * r))
    if near.is_empty():
        return M()
    pitch = 0.35
    xs, ys, top = pendant.top_heights(near, pitch)
    top = ndimage.grey_dilation(top, footprint=np.ones((3, 3)))          # room to the sides: the head a grid spot wider all round
    return pendant.under(xs, ys, np.where(top > 0, top + ROOM, 0.0), pitch)


def figure_hat(s, output, folder=None, bed=None):
    from . import models, pendant
    made = Made()
    try:
        figure = models.load(s["figure"], folder)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    b = figure.bounding_box()
    k = float(s["tall"]) / max(b[5] - b[2], 1e-6)
    figure = figure.scale((k, k, k))
    head, has_neck = head_of(figure)
    crown = crown_of(head)
    if crown is None:
        made.warnings.append("I couldn't find the top of this figure's head. Try another model.")
        return made
    r = 0.36 * crown["width"] * float(s["size"]) / 100.0
    if r < 4.0:
        made.warnings.append("The head is too small for a hat at this size. Make the figure taller.")
        return made
    at = (crown["at"][0], crown["at"][1], crown["at"][2] - float(s["down"]) / 100.0 * r)       # the hat's rim sits a little below the crown
    if s["style"] == "model":                                 # your own hat from a picture: sized to the head, its underside fitted below
        from . import finishing
        try:
            body = finishing.model_piece(s["hat_model"], folder, 2.3 * r, flat=0.4)
        except Exception as e:                                # noqa: BLE001 - a model that can't be used is said plainly
            made.warnings.append(str(e))
            return made
        trim = M()
    else:
        body, trim = hat_shape(s["style"], r)
    turn = lambda part: part.rotate((0.0, 0.0, float(s["turn"]))).translate(at)      # noqa: E731
    body, trim = turn(body), turn(trim)
    tall = max(body.bounding_box()[5], trim.bounding_box()[5] if not trim.is_empty() else -1e9) - at[2]
    space = room_for(head, at, r, tall)
    body = pendant.whole(body - space, 2.0)
    trim = pendant.whole(trim - space, 2.0) if not trim.is_empty() else trim
    inside = (turn(M.cylinder(tall, 1.2 * r, 1.2 * r, 48)) ^ space).volume()
    if inside < 0.02 * (body.volume() + trim.volume()):
        made.warnings.append("The hat only just touches the head, so it will not sit well. Set it lower with 'How far down it sits'.")
    held = None
    if s["hold"] != "shape":                                  # where the hat touches the top of the head
        from . import calibrate
        fit = float(calibrate.current().get("fit", 0.15))
        cx, cy = crown["at"][0], crown["at"][1]
        core = head ^ M.cylinder(400.0, 1.0, 1.0, 16).translate((cx, cy, -200.0))
        top = core.bounding_box()[5] if not core.is_empty() else crown["at"][2]
        if s["hold"] == "magnets":
            d, deep = MAGNET[0] + 0.25 + fit, MAGNET[1] + 0.2
            body = body - M.cylinder(deep + 0.01, d / 2, d / 2, 48).translate((cx, cy, top + ROOM - 0.01))
            hole = M.cylinder(deep + 2.0, d / 2, d / 2, 48).translate((cx, cy, top - deep))
        else:
            d, long_ = PEG
            body = body + M.cylinder(long_ + ROOM + 0.5, d / 2, d / 2, 32).translate((cx, cy, top - long_))
            hole = M.cylinder(long_ + 1.0 + 2.0, d / 2 + fit + 0.1, d / 2 + fit + 0.1, 32).translate((cx, cy, top - long_ - 1.0))
        held = figure - hole
    worn = [(int(s["slot"]), body, "hat")] + ([(int(s["trim_slot"]), trim, "trim")] if not trim.is_empty() else [])
    low = min(part.bounding_box()[2] for _, part, _ in worn)
    mid = (-at[0], -at[1], -low)
    for slot, part, name in worn:
        made.add(slot, part.translate(mid), name)
    if held is not None:                                      # the figure's copy, with the hole, beside the hat
        fb = held.bounding_box()
        hb_ = np.array([part.bounding_box() for _, part, _ in made.solids])
        made.add(int(s["figure_slot"]), held.translate((hb_[:, 3].max() + 10.0 - fb[0], -(fb[1] + fb[4]) / 2, -fb[2])),
                 "your figure, with a magnet hole" if s["hold"] == "magnets" else "your figure, with a peg hole")
    made.preview = worn + [(8, held if held is not None else figure, "your figure" + (" (a copy with the hole)" if held is not None else " (not made here)"))]
    made.view = "front"
    hb = np.array([part.bounding_box() for _, part, _ in worn])
    made.notes.append(f"{'Your own hat' if s['style'] == 'model' else 'A ' + STYLES[s['style']].lower()} for a figure {float(s['tall']):g} mm tall: {hb[:, 3].max() - hb[:, 0].min():.0f} mm across and "
                      f"{hb[:, 5].max() - hb[:, 2].min():.0f} mm tall. Its underside is the shape of the figure's own head with {ROOM:g} mm of room, "
                      "so it sits where it should, lifts straight off and drops back on.")
    if not has_neck:
        made.notes.append("I couldn't see a neck on this figure, so I took the top of it as its head.")
    if hb[:, 3].max() - hb[:, 0].min() < 45:
        made.notes.append("It is a small loose piece: keep it away from children under 3.")
    if s["hold"] == "magnets":
        made.notes.append(f"It stays on with two round magnets {MAGNET[0]:g} mm across and {MAGNET[1]:g} mm thick (the commonest small kind): one "
                          "pushes into the pocket inside the hat, one into the hole in the top of the figure's head. Before you glue them in "
                          "with a drop of superglue, hold them together to see which way round they pull, and mark the sides.")
    elif s["hold"] == "peg":
        made.notes.append(f"It stays on with a peg {PEG[0]:g} mm across under the hat that plugs into the hole in the figure's head.")
    if held is not None:
        made.notes.append("A copy of your figure with the hole in its head is in the files: print it instead of the plain one. Your model file "
                          "isn't changed. Swap hats by making each one with the same setting.")
    made.notes.append("Print the hat as it sits, with supports under the hollow (tree supports come away cleanly)."
                      + ("" if held is not None else " The figure is shown so you can see the fit; it is not in these files, and your model isn't changed."))
    return made


TEMPLATES = {
    "figure_hat": {
        "title": "Hat for a figure", "group": GROUP, "outputs": ["3d"], "build": figure_hat, "needs_folder": True,
        "picture_style": __import__("app.chatgpt", fromlist=["STYLES"]).STYLES["hat_model"],
        "about": "A hat that fits itself to your figure's head (your own model from Tripo): a Santa hat, an elf hat, "
                 "a party hat or a top hat. "
                 "It sits on the crown between the ears and lifts off, so one figure can have several.",
        "fields": [F("figure", "The figure (your model from Tripo)", "model", "sample:pup"),
                   MM("tall", "The figure's height", 120, 30, 250, step=5),
                   CHOICE("style", "Hat", "santa", STYLES),
                   when(F("picture", "A picture of your hat (ChatGPT draws it; Tripo or Meshy makes the model)", "picture", "sample:bear",
                          subject="a golden king's crown with three round jewels"), style=["model"]),
                   when(F("hat_model", "Your hat (your model)", "model", "sample:pebble"), style=["model"]),
                   F("size", "Hat size (% of the usual fit)", "number", 100, min=60, max=160, step=5),
                   F("down", "How far down it sits (%)", "number", 35, min=0, max=90, step=5),
                   F("turn", "Turn the hat (degrees)", "number", 0, min=-180, max=180, step=15),
                   CHOICE("hold", "How it stays on", "magnets", HOLDS),
                   SLOT("slot", "Hat colour", 2), SLOT("trim_slot", "Trim colour", 1), SLOT("figure_slot", "Figure colour (its copy)", 4)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
