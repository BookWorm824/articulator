"""Scene for a figure: a piece of scenery finished so a figure can stand on it.

The scenery is your own model (made in Tripo from a picture, or a built-in sample): a rock, a stump, a snowy patch
of ground. Articulator works on a copy and adds what a scene needs that a sculpted model doesn't have:

  the right size beside the figure, and one flat underside so it sits without rocking;
  seats for the figure: shallow dents shaped to its feet, all at one level, so it stands where it should and
  lifts off to play;
  a hollow inside, to save filament and time (when the model's shape allows it);
  colour: the model's own colours (a Tripo model carries them), or a second colour on everything that faces up:
  snow, grass or moss.

The figure is not made here. It is its own model (see Make my model move); it is shown standing on the scene so
you can see it fits.
"""
from __future__ import annotations

import manifold3d
import numpy as np

from . import makers
from .makers import CHECK, CHOICE, MM, F, Made, when

M = manifold3d.Manifold
CS = manifold3d.CrossSection
ROUND = manifold3d.JoinType.Round
GROUP = "Workshop"
PITCH = 0.6                 # the scene is measured from above on a grid this fine (mm)
FOOT = 3.0                  # what counts as the figure's feet: everything within this height of its lowest point (mm)
LEFT_UNDER = 2.4            # the least scenery left under a seat (mm)
SEATS = {"dents": "Dents shaped to its feet", "magnets": "Dents, and a magnet under one foot (round, 6 x 3 mm)",
         "peg": "Dents, and a peg up into one foot (it can't turn)", "none": "It just stands there"}
PEG = (6.0, 4.0, 7.0)       # the peg: square, this wide at its foot and at its top, this tall (mm)
UNEVEN = 6.0                # ground that varies more than this under the feet is worth a warning (mm)
SLOPE = 0.9                 # the topping lies where the ground rises less steeply than this (about 42 degrees)
LOOKS = {"own": ("The model's own colours", "#8d9096", None, ""),
         "snow": ("Snow on brown rock", "#8a6a4a", "#f4f6f8", "snow"),
         "grass": ("Grass on grey stone", "#8d9096", "#4caf50", "grass"),
         "moss": ("Moss on brown rock", "#6b5a48", "#7f9c3b", "moss"),
         "sand": ("Sand on grey stone", "#8d9096", "#e3c98f", "sand"),
         "plain": ("One colour", "#8d9096", None, "")}
FIGURE_COLOUR = "#d9a066"
_own = {}                   # a model's own colours, worked out once: {(model, when changed, colours, depth): (pieces, palette)}


def sized(solid, longest, flat):
    """The scenery at its size (`longest` mm on its longest side seen from above), its middle over 0, 0, with `flat` mm
    cut off underneath so it sits flat. Returns (the scenery, the same move for anything that goes with it)."""
    b = solid.bounding_box()
    k = longest / max(b[3] - b[0], b[4] - b[1], 1e-6)
    shift = (-k * (b[0] + b[3]) / 2, -k * (b[1] + b[4]) / 2, -k * b[2] - flat)
    move = lambda part: part.scale((k, k, k)).translate(shift)      # noqa: E731
    solid = move(solid)
    if flat > 0:
        solid = solid.trim_by_plane((0, 0, 1), 0.0)
    return solid, move


def original_of(value, folder):
    """The file a model was made from, which may carry its colours (the repaired copy that gets used doesn't), or None."""
    from pathlib import Path
    from . import project
    v = str(value or "")
    if v.startswith("file:") and folder:
        where, stem = Path(folder) / "models" / "originals", Path(v[5:]).stem
    elif v.startswith("project:"):
        proj, _, name = v[8:].partition("/")
        where, stem = project.PROJECTS / proj, Path(name).stem[:-len("_repaired")]
    else:
        return None
    for ext in (".glb", ".obj", ".ply"):
        if (where / (stem + ext)).exists():
            return where / (stem + ext)
    return None


def own_colours(value, folder, solid, count, depth):
    """Split a model into its own colours, read from the file it was made from: ([(colour number from 0, solid)], the
    colours as hex, the biggest first). The pieces add up to exactly the model. Plain-English ValueError if the model
    has no colours, or they can't be lined up with it. Worked out once for each model and kept."""
    from scipy.spatial import cKDTree
    from . import colors, repair
    orig = original_of(value, folder)
    if orig is None:
        raise ValueError("This model has no colours of its own to use (a built-in sample never has). Pick another way to colour it.")
    key = (str(orig), orig.stat().st_mtime_ns, int(count), float(depth))
    if key in _own:
        return _own[key]
    try:
        points, rgb = colors.samples(orig, colors.find_picture(orig))
    except colors.NoColors as e:
        raise ValueError(f"{e} A GLB file from Tripo carries its colours inside it; an OBJ needs its picture beside it, which "
                         "only a model opened with 'Make my model move' has.") from None
    # the readings are in the file's own directions and size: turn them the way the model was turned, then fit them to it
    turned = points @ np.asarray(repair.orientation_matrix(*repair.default_up_front(orig))).T
    b = solid.bounding_box()
    lo, hi = turned.min(axis=0), turned.max(axis=0)
    ratio = (np.array(b[3:]) - np.array(b[:3])) / np.maximum(hi - lo, 1e-9)
    if ratio.max() > 1.12 * ratio.min():
        raise ValueError("I couldn't line the model's colours up with it (it has been turned or reshaped since it was made). "
                         "Pick another way to colour it.")
    k = float(ratio.mean())
    turned = (turned - (lo + hi) / 2) * k + (np.array(b[:3]) + np.array(b[3:])) / 2
    verts, faces = repair.from_manifold(solid)
    _, nearest = cKDTree(turned).query(verts[faces].mean(axis=1), k=3, workers=-1)
    face_rgb = rgb[nearest].astype(np.float64).mean(axis=1)
    areas = colors.face_areas(verts, faces)
    labels, palette = colors.reduce(face_rgb, areas, int(count))
    labels = colors.tidy(labels, verts, faces, areas)
    n = len(palette)
    base = int(np.argmax(np.bincount(labels, weights=areas, minlength=n)))
    bodies = colors.split(solid, colors.skins(verts, faces, labels, n, base, depth), n, base)
    _own.clear()
    _own[key] = ([(c, body) for c, body in enumerate(bodies) if body is not None], [colors.to_hex(c) for c in palette])
    return _own[key]


def placed(figure, tall, turn, at):
    """The figure at its height (`tall` mm), turned `turn` degrees, its middle over the spot `at` (x, y), feet on z = 0."""
    b = figure.bounding_box()
    k = tall / max(b[5] - b[2], 1e-6)
    figure = figure.scale((k, k, k)).rotate((0.0, 0.0, float(turn)))
    b = figure.bounding_box()
    return figure.translate((at[0] - (b[0] + b[3]) / 2, at[1] - (b[1] + b[4]) / 2, -b[2]))


def footprint(figure):
    """Where the figure touches down: the outline, seen from above, of everything within FOOT of its lowest point."""
    return figure.trim_by_plane((0, 0, -1), -FOOT).project()


def seats(scene, grid, feet, depth, clear):
    """Seats for a figure's feet: dents in the scene shaped to its footprint (with `clear` mm of room all round), their
    floors all at one level, `depth` mm below the lowest ground under the feet.
    Returns (the scene with the seats cut, the level the figure stands at, what was found: {"on": the share of its
    footprint that is over the scene, "uneven": how much the ground under it varies in mm, "thin": True if the scene
    is too thin there for the full depth})."""
    xs, ys, top = grid
    under = makers._raster(feet, xs, ys)
    over = under & (top > 0.2)
    found = {"on": float(over.sum()) / max(int(under.sum()), 1), "uneven": 0.0, "thin": False}
    if not over.any():
        return scene, 0.0, found
    ground = top[over]
    low, high = float(np.percentile(ground, 3)), float(np.percentile(ground, 97))
    found["uneven"] = high - low
    level = low - depth
    if level < LEFT_UNDER:
        level, found["thin"] = min(LEFT_UNDER, low), True
    if depth <= 0:
        return scene, high, found                             # no seats: it rests on the highest ground under its feet
    dent = feet.offset(clear, ROUND, circular_segments=32).extrude(float(top.max()) + 10.0).translate((0, 0, level))
    return scene - dent, level, found


def topping(scene, grid, skin, keep_clear=None):
    """Split the scene into its body and a second colour lying `skin` mm deep on everything that faces up and isn't
    steep. `keep_clear`: a flat shape (the seats) that stays the body's colour.
    Returns (body, topping)."""
    from scipy import ndimage
    from . import pendant
    xs, ys, top = grid
    gy, gx = np.gradient(top, PITCH)
    lies = (top > skin + 1.0) & (np.hypot(gx, gy) < SLOPE)
    if keep_clear is not None and not keep_clear.is_empty():
        lies &= ~makers._raster(keep_clear.offset(0.8, ROUND), xs, ys)
    lies = ndimage.binary_opening(lies, iterations=2)
    lies = ndimage.binary_closing(lies, iterations=2) & (top > skin + 1.0)
    if not lies.any():
        return scene, M()
    # its edge is drawn smoothly through the grid (not in the grid's little steps), and patches too small to print are left out
    from skimage import measure
    soft = ndimage.gaussian_filter(np.pad(lies.astype(np.float32), 2), 1.6)
    rings = [np.column_stack([xs[0] + (c[:, 1] - 2) * PITCH, ys[0] + (c[:, 0] - 2) * PITCH]) for c in measure.find_contours(soft, 0.5) if len(c) >= 8]
    if not rings:
        return scene, M()
    where = CS(rings, manifold3d.FillRule.EvenOdd).simplify(0.05)
    where = CS.compose([p for p in where.decompose() if p.area() > 12.0])
    if where.is_empty():
        return scene, M()
    tall = float(top.max()) + 5.0
    on_top = pendant.whole((scene ^ where.extrude(tall)) - pendant.under(xs, ys, top - skin, PITCH), 2.0)
    return pendant.whole(scene - on_top, 2.0), on_top


def display_scene(s, output, folder=None, bed=None):
    from . import models, pendant
    made = Made()
    who = [("", "The figure", "your figure")]
    if s["second"]:
        who.append(("2", "The second figure", "your second figure"))
        if s["third"]:
            who.append(("3", "The third figure", "your third figure"))
    try:
        scene = models.load(s["model"], folder)
        loaded = [models.load(s["figure" + tag], folder) for tag, _, _ in who]
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    look = LOOKS[s["look"]]
    mine = None
    if s["look"] == "own":                                    # the model's own colours, split while it is still as it was made
        from . import colour_worker
        try:                                                  # (split in its own process, on a lighter copy: see colour_worker)
            scene, parts, hexes = colour_worker.own_colours(s["model"], folder, int(s["colours"]), float(s["skin"]))
            mine = (parts, hexes)
        except ValueError as e:
            made.warnings.append(str(e))
    scene, move = sized(scene, float(s["size"]), float(s["flat"]))
    sb = scene.bounding_box()
    grid = pendant.top_heights(scene, PITCH)
    depth = float(s["depth"]) if s["seat"] in ("dents", "magnets", "peg") else 0.0
    figures, feet, uneven, magnets = [], CS(), 0.0, []
    for (tag, name, shown_as), figure in zip(who, loaded):   # each figure in its place, with its own seats
        at = (sb[0] + (sb[3] - sb[0]) * float(s["across" + tag]) / 100.0, sb[1] + (sb[4] - sb[1]) * float(s["back" + tag]) / 100.0)
        figure = placed(figure, float(s["tall" + tag]), float(s["turn" + tag]), at)
        its_feet = footprint(figure)
        scene, level, found = seats(scene, grid, its_feet, depth, float(s["clear"]))
        if found["on"] < 0.6:
            made.warnings.append(f"{name} isn't standing on the scene there: part of it is over the edge. Move it with 'Across' and "
                                 "'Front to back', or make the scene bigger.")
        elif found["uneven"] > UNEVEN:
            made.warnings.append(f"The ground under {name.lower()}'s feet goes up and down by {found['uneven']:.0f} mm, so some of its seats "
                                 "are deep. Move it to flatter ground for neater seats.")
        if found["thin"]:
            made.warnings.append(f"The scene is thin where {name.lower()} stands, so its seats are shallower than asked.")
        figures.append((name, shown_as, figure.translate((0, 0, level))))
        feet, uneven = feet + its_feet, max(uneven, found["uneven"])
        if s["seat"] in ("magnets", "peg"):                   # under the biggest foot, where there's room round it
            from . import cutters, extras
            biggest = max(its_feet.decompose(), key=lambda q: q.area())
            spot, room = cutters.deepest(biggest, 0.3)
            need = extras.MAGNET[0] / 2 + 1.0 if s["seat"] == "magnets" else PEG[0] * 0.71 + 1.0
            if room >= need:
                magnets.append((len(figures) - 1, spot, level))
            else:
                made.warnings.append(f"{name}'s feet are too small for " + ("a magnet" if s["seat"] == "magnets" else "a peg") + ", so it has dents only.")
    for i, (name, _, one) in enumerate(figures):
        for other, _, two in figures[i + 1:]:
            if (one ^ two).volume() > 1.0:
                made.warnings.append(f"{name} and {other.lower()} stand in each other's way. Move one of them.")
    found = {"uneven": uneven}
    if depth > 0:
        grid = pendant.top_heights(scene, PITCH)              # measured again, with the seats in it
    xs, ys, top = grid
    # --- hollow inside, where the shape allows it: a model with parts that overhang can't be hollowed from its top alone
    saved = 0.0
    if s["hollow"]:
        if scene.volume() > 0.9 * float(top.sum()) * PITCH * PITCH:
            scene, saved = pendant.hollowed(scene, float(s["wall"]) + (float(s["skin"]) if look[2] else 0.0), grid, PITCH)
        else:
            made.notes.append("It isn't hollowed: this model has parts that hang over others (branches, ledges), and hollowing works from "
                              "the top down. It prints solid, with your slicer's own infill.")
    # --- the magnets' pockets: in the seat (on a solid post, if it is hollow) and in a copy of the figure's foot
    copies = []
    if magnets and s["seat"] == "peg":                        # a tapered square peg on the seat, and its hole in the foot
        from . import calibrate
        fit = float(calibrate.current().get("fit", 0.15))
        lo, hi, tall = PEG

        def frustum(a, b, h, z0):
            return M.batch_hull([M.cube((a, a, 0.01), True).translate((0, 0, z0)), M.cube((b, b, 0.01), True).translate((0, 0, z0 + h))])
        for i, (x, y), level in magnets:
            peg = frustum(lo, hi, tall, level - 0.01).translate((x, y, 0))
            scene = scene + peg
            name, shown_as, fig = figures[i]
            low = fig.bounding_box()[2]
            hole = frustum(lo + 2 * (fit + 0.15), hi + 2 * (fit + 0.15), tall + 0.6, low - 0.01).translate((x, y, 0))
            copies.append((name, fig - hole))
    elif magnets:
        from . import calibrate, extras
        fit = float(calibrate.current().get("fit", 0.15))
        d, deep = extras.MAGNET[0] + 0.25 + fit, extras.MAGNET[1] + 0.2
        for i, (x, y), level in magnets:
            post = M.cylinder(level, d / 2 + 2.0, d / 2 + 2.0, 48).translate((x, y, 0.0))
            pocket = M.cylinder(deep + 0.01, d / 2, d / 2, 48).translate((x, y, level - deep))
            scene = (scene + post) - pocket
            name, shown_as, fig = figures[i]
            low = fig.bounding_box()[2]
            copies.append((name, fig - M.cylinder(deep + 0.01, d / 2, d / 2, 48).translate((x, y, low - 0.01))))
    # --- colours
    body, top_part = (topping(scene, grid, float(s["skin"]), feet.offset(float(s["clear"]), ROUND)) if look[2] else (scene, M()))
    if mine:
        # each colour is what is left of it once the scene has its flat underside, its seats and its hollow
        pieces, colours = mine
        made.palette = list(colours) + [FIGURE_COLOUR]
        for c, piece in pieces:
            made.add(c + 1, pendant.whole(move(piece) ^ scene, 2.0), "scene" if c == pieces[0][0] else f"scene colour {c + 1}")
    else:
        made.palette = [look[1], look[2] or look[1], FIGURE_COLOUR]
        made.add(1, body, "scene")
        made.add(2, top_part, look[3] or "topping")
    made.preview = list(made.solids) + [(len(made.palette), figure, f"{shown_as} (not made here)") for _, shown_as, figure in figures]
    if copies:                                                # the figures' copies, beside the scene, to print instead of the plain ones
        sb2 = scene.bounding_box()
        x = sb2[3] + 10.0
        for name, fig in copies:
            fb = fig.bounding_box()
            made.add(len(made.palette), fig.translate((x - fb[0], -(fb[1] + fb[4]) / 2, -fb[2])),
                     f"{name.lower().replace('the ', '')}, with a " + ("peg hole" if s["seat"] == "peg" else "magnet hole"))
            x += fb[3] - fb[0] + 10.0
    made.view = 0.8
    # --- what to say
    b = scene.bounding_box()
    made.notes.insert(0, f"The scene is {b[3] - b[0]:.0f} x {b[4] - b[1]:.0f} mm and {b[5] - b[2]:.0f} mm tall, with a flat underside. "
                      + (f"It is made for a figure {float(s['tall']):g} mm tall." if len(figures) == 1 else f"It is made for {len(figures)} figures.")
                      + " Your own model isn't changed: this works on a copy.")
    if depth > 0:
        deep = f"{depth:g} mm deep" if found["uneven"] < 0.8 else f"{depth:g} to {depth + found['uneven']:.0f} mm deep"
        made.notes.append(f"{'The figure' if len(figures) == 1 else 'Each figure'}'s seats are dents shaped to its feet, {deep}, with "
                          f"{float(s['clear']):g} mm of room all round, all at one level so it stands straight. It lifts straight out.")
    else:
        made.notes.append("No seats are cut: " + ("the figure just stands" if len(figures) == 1 else "the figures just stand") + " on the scene.")
    if copies and s["seat"] == "peg":
        made.notes.append(f"A square peg {PEG[0]:g} mm across at its foot, tapering to {PEG[1]:g} mm, stands {PEG[2]:g} mm up from "
                          + ("the seat" if len(copies) == 1 else "each seat") + " and fits a hole in the figure's foot, so it stands where it "
                          "should and can't turn. A copy of " + ("the figure" if len(copies) == 1 else "each figure") + " with the hole is in "
                          "the files: print it instead of the plain one. Your model isn't changed.")
    elif copies:
        from . import extras
        made.notes.append(f"Magnets hold {'the figure' if len(copies) == 1 else 'the figures'} on: round ones {extras.MAGNET[0]:g} mm across and "
                          f"{extras.MAGNET[1]:g} mm thick, one in the pocket in each seat and one in the pocket under that foot. Hold them together "
                          "first to see which way round they pull, then glue them in with a drop of superglue. A copy of "
                          + ("the figure" if len(copies) == 1 else "each figure") + " with the pocket is in the files: print it instead of the plain "
                          "one. Your model isn't changed.")
    if saved > 0:
        made.notes.append(f"It is hollow inside, which saves about {saved / 1000:.0f} cubic cm of filament. The hollow's roof slopes, so it "
                          "prints without supports inside.")
    if mine:
        from . import puzzle
        made.notes.append("It prints in the model's own colours: " + ", ".join(
            f"filament {slot} {puzzle.colour_name(tuple(int(made.palette[slot - 1][i:i + 2], 16) for i in (1, 3, 5)))}"
            for slot in sorted({slot for slot, _, _ in made.solids})) + f". Each colour goes {float(s['skin']):g} mm deep.")
    elif look[2]:
        if top_part.is_empty():
            made.notes.append(f"I found nowhere flat enough for the {look[3]}: the whole scene is the first colour.")
        else:
            made.notes.append(f"Two colours: filament 1 is the scene, filament 2 is the {look[3]}, {float(s['skin']):g} mm deep on everything "
                              "that faces up.")
    made.notes.append(("The figure is shown so you can see it fits. It is not in these files: it is its own model." if len(figures) == 1 else
                       "The figures are shown so you can see they fit. They are not in these files: each is its own model."))
    return made


TEMPLATES = {
    "display_scene": {
        "title": "Scene for a figure", "group": GROUP, "outputs": ["3d"], "build": display_scene, "needs_folder": True,
        "about": "A piece of scenery (a rock, a stump, snowy ground: your own model from Tripo) finished for a figure to stand on: "
                 "sized to the figure, flat underneath, with seats shaped to its feet, hollow inside, and snow, grass or moss on top.",
        "fields": [F("model", "The scenery (your model from Tripo)", "model", "sample:rocks"),
                   F("figure", "The figure that stands on it", "model", "sample:pup"),
                   MM("size", "Scene size (longest side)", 160, 60, 300, step=5),
                   MM("tall", "The figure's height", 120, 30, 250, step=5),
                   F("across", "Where it stands: across (% from the left)", "number", 50, min=0, max=100, step=1),
                   F("back", "Where it stands: front to back (% from the front)", "number", 36, min=0, max=100, step=1),
                   F("turn", "Turn the figure (degrees)", "number", 0, min=-180, max=180, step=5),
                   CHECK("second", "A second figure on the same scene", False),
                   when(F("figure2", "The second figure", "model", "sample:pup"), second=[True]),
                   when(MM("tall2", "Its height", 50, 30, 250, step=5), second=[True]),
                   when(F("across2", "Where it stands: across (%)", "number", 18, min=0, max=100, step=1), second=[True]),
                   when(F("back2", "Where it stands: front to back (%)", "number", 26, min=0, max=100, step=1), second=[True]),
                   when(F("turn2", "Turn it (degrees)", "number", 0, min=-180, max=180, step=5), second=[True]),
                   when(CHECK("third", "A third figure", False), second=[True]),
                   when(F("figure3", "The third figure", "model", "sample:pup"), second=[True], third=[True]),
                   when(MM("tall3", "Its height", 50, 30, 250, step=5), second=[True], third=[True]),
                   when(F("across3", "Where it stands: across (%)", "number", 74, min=0, max=100, step=1), second=[True], third=[True]),
                   when(F("back3", "Where it stands: front to back (%)", "number", 26, min=0, max=100, step=1), second=[True], third=[True]),
                   when(F("turn3", "Turn it (degrees)", "number", 0, min=-180, max=180, step=5), second=[True], third=[True]),
                   CHOICE("seat", "How the figure stays put", "dents", SEATS),
                   when(MM("depth", "How deep the seats are", 1.5, 0.6, 5, step=0.1), seat=["dents", "magnets", "peg"]),
                   when(MM("clear", "Room round its feet", 0.6, 0.2, 2, step=0.1), seat=["dents", "magnets", "peg"]),
                   MM("flat", "Cut off underneath, so it sits flat", 0.8, 0, 20, step=0.2),
                   CHECK("hollow", "Hollow inside (less filament, quicker to print)", True),
                   when(MM("wall", "Wall thickness", 2.4, 1.6, 6, step=0.2), hollow=[True]),
                   CHOICE("look", "Colours", "snow", {k: v[0] for k, v in LOOKS.items()}),
                   when(F("colours", "How many colours", "number", 4, min=2, max=6, step=1), look=["own"]),
                   when(MM("skin", "How deep the colours go", 1.2, 0.6, 3, step=0.2), look=["own", "snow", "grass", "moss", "sand"])]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
