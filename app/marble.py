"""Marble toys (the plan: articulator-plan-makers.md, Batch 11): a tilting marble maze and a marble spiral tower.

Paths are sized from the marble you type, with room to roll; nothing here scales the marble's gap with the toy's size.
"""
from __future__ import annotations

import math
import random

import manifold3d
import numpy as np

from . import makers
from .makers import CHOICE, CS, MM, SLOT, F, Made, extrude, union, when

GROUP = "Games and puzzles"
M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
ROLL_ROOM = 1.5          # mm more than the marble on each side of a path


# ----------------------------------------------------------------------------
# Marble maze
# ----------------------------------------------------------------------------
def flat_maze(cols, rows, seed):
    """A perfect maze: one way between any two cells. Returns the open passages, the start and the goal (the cell
    furthest along the maze from the start)."""
    rng = random.Random(seed)
    start = (0, 0)
    seen, stack, open_ = {start}, [start], set()
    while stack:
        c, r = stack[-1]
        nbrs = [(c + dc, r + dr) for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= c + dc < cols and 0 <= r + dr < rows and (c + dc, r + dr) not in seen]
        if not nbrs:
            stack.pop()
            continue
        n = rng.choice(nbrs)
        open_.add(frozenset(((c, r), n)))
        seen.add(n)
        stack.append(n)
    dist, todo = {start: 0}, [start]
    while todo:
        cur = todo.pop(0)
        for n in [(cur[0] + 1, cur[1]), (cur[0] - 1, cur[1]), (cur[0], cur[1] + 1), (cur[0], cur[1] - 1)]:
            if n not in dist and frozenset((cur, n)) in open_:
                dist[n] = dist[cur] + 1
                todo.append(n)
    goal = max(dist, key=lambda c: dist[c])
    return open_, start, goal, dist


def maze_layout(s):
    d, wall, cols, rows = s["marble_d"], s["wall"], int(s["cols"]), int(s["rows"])
    path = d + 2 * ROLL_ROOM
    pitch = path + wall
    border = wall + (6.0 if s["lid"] == "lid" else 0.0)
    W, H = cols * pitch - wall + 2 * border, rows * pitch - wall + 2 * border
    open_, start, goal, dist = flat_maze(cols, rows, int(s["seed"]))

    def cell(c, r):
        return (-W / 2 + border + c * pitch, -H / 2 + border + r * pitch)
    paths = []
    for c in range(cols):
        for r in range(rows):
            x, y = cell(c, r)
            paths.append(CS.square((path, path)).translate((x, y)))
            if frozenset(((c, r), (c + 1, r))) in open_:
                paths.append(CS.square((wall + 0.02, path)).translate((x + path - 0.01, y)))
            if frozenset(((c, r), (c, r + 1))) in open_:
                paths.append(CS.square((path, wall + 0.02)).translate((x, y + path - 0.01)))
    outline = makers.rounded_rect(W, H, min(6.0, border))
    walls = outline - union(*paths)
    centre = lambda c: (cell(*c)[0] + path / 2, cell(*c)[1] + path / 2)       # noqa: E731
    screws = [CS.circle(1.6, 32).translate((sx * (W / 2 - border / 2 - wall / 2), sy * (H / 2 - border / 2 - wall / 2)))
              for sx in (-1, 1) for sy in (-1, 1)] if s["lid"] == "lid" else []
    return {"W": W, "H": H, "walls": walls, "outline": outline, "start": centre(start), "goal": centre(goal), "path": path,
            "screws": union(*screws) if screws else CS(), "steps": dist[goal]}


def marble_maze(s, output):
    made = Made()
    L = maze_layout(s)
    d = s["marble_d"]
    hole = CS.circle(d / 2 + 0.8, 64).translate(L["goal"])
    tall = d + 0.8 if s["lid"] == "lid" else d * 0.7
    if output == "3d":
        floor = 2.4
        base = extrude(L["outline"] - hole - L["screws"], floor)
        dip = M.sphere(d / 2, 48).translate((L["start"][0], L["start"][1], floor + d / 2 - 0.8))
        made.add(s["slot"], base - dip, "maze floor")
        made.add(s["wall_slot"], makers.soft_extrude(L["walls"] - L["screws"], tall, floor, min(0.6, s["wall"] * 0.3)), "maze walls")
        made.notes.append(f"Paths are {L['path']:g} mm wide for a {d:g} mm marble. Start in the little dip and tilt it to steer the marble "
                          f"to the hole, {L['steps']} cells along the way; the marble drops out underneath at the end.")
        if s["lid"] == "lid":
            made.notes.append("Walls stand a little taller than the marble, for a clear lid: cut the lid file on the laser from 2 or 3 mm clear "
                              "acrylic, and fix it with four M3 screws or bolts through the corners.")
            made.extra_files.append(("lid.svg", lid_svg(L), "the clear lid, for the laser"))
        return made
    t = s["material"]
    layers = max(1, math.ceil((d + 0.8) / t))
    gap = 10.0
    x = 0.0
    pieces = [("base", L["outline"] - hole - L["screws"])] + [("maze", L["walls"] - L["screws"])] * layers
    if s["lid"] == "lid":
        pieces.append(("lid", L["outline"] - L["screws"]))
    for name, cs in pieces:
        made.cut(cs.translate((x, 0)))
        if name == "base":
            made.cut(CS.circle(d * 0.3, 48).translate((L["start"][0] + x, L["start"][1])), "engrave")
        x += L["W"] + gap
    made.notes.append(f"Glue up: the base, then {layers} maze layer{'s' if layers > 1 else ''} of {t:g} mm (so the walls are taller "
                      f"than the {d:g} mm marble), lined up by their edges{' and corner holes' if s['lid'] == 'lid' else ''}. "
                      "The engraved circle on the base is the start; the marble drops out through the hole at the end.")
    if s["lid"] == "lid":
        made.notes.append("Cut the last piece, the lid, from clear acrylic so you can see the marble.")
    elif d > t * 2:
        made.notes.append("Without a lid the marble can hop over the walls if you tip it hard.")
    return made


def lid_svg(L):
    """The lid on its own, as a LightBurn SVG (red cut lines, in mm)."""
    import tempfile
    from pathlib import Path
    lid = Made()
    lid.cut(L["outline"] - L["screws"])
    with tempfile.TemporaryDirectory() as tmp:
        svg, _ = makers.laser_files(lid, Path(tmp) / "lid")
        return Path(svg).read_bytes()


# ----------------------------------------------------------------------------
# Marble spiral tower
# ----------------------------------------------------------------------------
def teardrop(r):
    """A circle with a 45 degree point on top, so a channel of this shape prints without supports."""
    pts = [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(math.radians(-225), math.radians(45), 72)]
    return makers.poly(pts + [(0.0, r * math.sqrt(2))])


def spiral_tower(s, output):
    made = Made()
    d, turns = s["marble_d"], s["turns"]
    rr = d / 2 + 1.0
    R = s["width"] / 2
    pitch = max(s["pitch"], rr * (1 + math.sqrt(2)) + 3.0)
    Rc = R - rr * 0.45                                        # the marble rolls with its middle inside the tower, so it can't fall off
    if Rc - rr < 8:
        made.warnings.append("The tower is too thin for that marble. Make it wider.")
        return made
    floor, rim = 3.0, rr
    z_end = floor + rr                                        # where the marble's middle is when it rolls out onto the tray
    z_start = z_end + turns * pitch
    H = z_start + rr * math.sqrt(2) + 6
    slope = math.degrees(math.atan(pitch / (2 * math.pi * Rc)))
    total = turns * 2 * math.pi
    prof = teardrop(rr)
    n = max(64, int(turns * 180))
    back = 1.2 * rr / Rc                                      # the channel starts a little behind the way in, so the marble drops straight in
    bar = prof.extrude(total + back, n_divisions=n)

    def helix(v):
        v = np.asarray(v)
        a, b, th = v[:, 0], v[:, 1], back - v[:, 2]           # turning clockwise seen from above as it goes down
        return np.column_stack([(Rc + a) * np.cos(th), (Rc + a) * np.sin(th), z_start + b + pitch * th / (2 * math.pi)])
    groove = bar.warp_batch(helix)
    if groove.volume() < 0:
        groove = bar.mirror((1, 0, 0)).warp_batch(helix)
    # at the bottom the channel runs straight on, level, out of the tower, so the marble rolls out onto the tray
    th = total                                                # (the angle where the helix ends, turning clockwise)
    radial = np.array([math.cos(-th), math.sin(-th), 0.0])
    ahead = np.array([math.sin(-th), -math.cos(-th), 0.0])
    start = radial * Rc + np.array([0, 0, z_end])
    run = prof.extrude(R + d, n_divisions=8).translate((0, 0, -0.5))

    def straight(v):
        v = np.asarray(v)
        return start[None, :] + v[:, 0:1] * radial[None, :] + v[:, 1:2] * np.array([[0, 0, 1.0]]) + v[:, 2:3] * ahead[None, :]
    out = run.warp_batch(straight)
    if out.volume() < 0:
        out = run.mirror((1, 0, 0)).warp_batch(straight)
    groove = groove + out
    tower = M.cylinder(H, R, R, 128)
    # the way in: a cup on top and a hole straight down to where the groove starts
    entry = M.cylinder(H - z_start + 1, rr, rr, 48).translate((Rc, 0, z_start)) + \
        M.cylinder(rr * 1.6, rr, rr * 2.6, 48).translate((Rc * 0.8, 0, H - rr * 1.6 + 0.01))
    tower = tower - groove - entry
    TR = R + d * 1.6 + 3
    tray = M.cylinder(floor + rim, TR, TR, 128) - M.cylinder(rim + 1, TR - 2.4, TR - 2.4, 128).translate((0, 0, floor))
    made.add(s["slot"], tray + tower.trim_by_plane((0, 0, 1), floor - 0.01) + M.cylinder(floor, R, R, 128), "tower")
    made.notes.append(f"Drop a {d:g} mm marble in the cup on top: it spirals down {turns:g} times (a {slope:.0f} degree slope) and rolls out "
                      f"onto the tray. {H:.0f} mm tall. The channel has a pointed roof, so it prints without supports.")
    if slope < 3:
        made.notes.append("The slope is gentle, so the marble may stop on the way down. More height per turn makes it faster.")
    return made


MARBLES = {"marble_d": 16}
TEMPLATES = {
    "marble_maze": {
        "title": "Marble maze", "group": GROUP, "outputs": ["3d", "laser"], "build": marble_maze,
        "about": "A tilting maze for a marble or ball bearing: start in the dip, steer it to the hole. A new maze for every number.",
        "fields": [MM("marble_d", "Marble width", 16, 4, 30, step=0.5), F("cols", "Cells across", "number", 7, min=3, max=20, step=1),
                   F("rows", "Cells down", "number", 7, min=3, max=20, step=1),
                   F("seed", "Maze number (a different maze for each)", "number", 1, min=1, max=9999, step=1),
                   MM("wall", "Wall thickness", 2.4, 1.6, 6, step=0.2),
                   CHOICE("lid", "Lid", "none", {"none": "No lid", "lid": "A clear lid (cut on the laser, screwed on)"}),
                   makers.only(MM("material", "Material thickness", 3, 1.5, 10, step=0.5), "laser"),
                   SLOT("slot", "Floor colour", 4), SLOT("wall_slot", "Wall colour", 3)]},
    "marble_spiral": {
        "title": "Marble spiral tower", "group": GROUP, "outputs": ["3d"], "build": spiral_tower,
        "about": "Drop a marble in the top and watch it spiral down round the tower and roll out onto the tray. Prints in one piece.",
        "fields": [MM("marble_d", "Marble width", 16, 8, 25, step=0.5), F("turns", "Turns", "number", 3, min=1, max=8, step=0.5),
                   MM("width", "Tower width", 80, 40, 160), MM("pitch", "Height per turn", 30, 15, 60),
                   SLOT("slot", "Filament", 3)]},
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)


_join_library()
