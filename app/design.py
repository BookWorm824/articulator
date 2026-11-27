"""The shape board: build things from exact shapes dropped on the print bed (stage C1 of the CAD plan).

Each shape is a line in the recipe:
    shape: box | cylinder | ball | cone | ramp | tube | hexagon
    size:  [width, depth, height] in mm (a cylinder, cone, tube or hexagon is size[0] across; a ball is size[0] across)
    at:    [x, y, z] in mm: the middle of its footprint on the bed, and how high its bottom is off the bed
    turn:  degrees round the up direction
    hole:  yes = cut it out of every solid shape it touches
    wall:  a tube's wall in mm
    text, font: the words and font of a text shape (size[0] = how tall the capital letters are, size[2] = how thick)
    round: rounds the edges this many mm (edge: bevel cuts them off flat at 45 degrees instead)
    model: for shape: model, which model (one finished in an Articulator project, a file added to this board, a sample);
           it is sized by its height, size[2], and keeps its own shape
    apart: yes = print it as a separate part, in its own file, instead of joining it to the rest (holes cut it too, except
           holes that leave room to fit, so a peg can stand in the hole it is for)
    fit:   yes on a hole = leave your printer's push-fit gap all round it, so the thing it is for drops in
    points, mode: for shape: drawing, the outline drawn on the bed ([x, y] in mm round its middle) and what to do with it:
           pull (up by size[2]) or spin (round a middle line: the drawing's left edge is the middle, its front edge the bottom)
    extrude: for a pulled drawing, which way: out (up from where it was drawn), in (down into it) or both (half each way)
    top, top_scale, twist: a pulled drawing can change going up: its top is the same outline, a circle or a square,
           top_scale % of the size (100 = straight sides, smaller = tapering in), and turned twist degrees on the way
    angle: for a spun drawing, how far round it goes in degrees (360 = all the way)
    frame: a pulled drawing becomes just its outline, with walls this many mm thick (a frame, a cookie cutter edge)

    id:    a number that stays with the shape (holes that cut just one shape, rings round a shape, use it)
    off:   yes = left out for now (still in the list, not built)
    tilt:  [about x, about y] degrees, tipping it over (turn is round the up direction; tilt happens first)
    flip:  which ways it is mirrored round its own middle: any of x (left-right), y (front-back), z (upside down)
    free:  yes on a model = its width and depth are set too (stretched), not just its height
    repeat: {kind: row | grid | ring, n, m, gap, gap2, about}: copies in a row (gap mm apart, to the right), a grid
           (n across, m back) or a ring (n round the middle of the bed, or of shape `about`, turned to face out)
    overlap: yes = the solid shapes it touches keep only their part inside it (shapes it doesn't touch are left alone)
    only:  on a hole, the id of the one shape it cuts (otherwise it cuts every solid it touches)
    shell: hollow it, leaving walls this many mm thick; open: top | bottom | none (which face is left open)
    edges: which edges 'round' softens: all | top | bottom | upright
    use:   sizes from the sizes panel: {w|d|h|x|y|z|turn|wall|round: a size's name or a sum like "width/2 + wall"}
    shape: split = a cutting line: the whole thing is cut into two separate parts there (at[2] high, tilted by tilt)
    shape: screw = a hole for a screw, size[2] deep from its top: screw (M2 to M6) and head (plain, countersunk, cap,
           tapping = self-tapping pilot, insert = a heat-set insert)
    shape: thread = a printable screw thread size[0] across its tips and size[2] long, pitch mm per turn; as a hole it is
           the threaded hole the same thread screws into (with a gap so it turns)
    shape: picture = a picture's outline (picture: a file in this project) raised size[2] mm, size[0] mm across
    shape: snap = a snap hook: size [width, thickness of the springy part, length], its catch facing the front (turn it)
    lip:   on a cutting line, yes = a lip round the bottom half's edge that slots into a groove in the top half
    moves: {kind: turn | slide, axis, at, lo, hi}: this shape is part of a joint's moving part (every shape with the same
           moves moves together); the 'wiggle it' check turns or slides it to see how far it goes
    wrap:  on text or a picture, the id of a cylinder or tube it is bent round (it stands out size[2] mm from it, or is
           cut that deep into it as a hole; turn moves it round, at[2] up and down)

The board can keep named sizes ('sizes': width: 60, lid: width/2 ...), other size sets that change some of them
('sets': Small: {width: 40}) and which set is shown ('set'). Every set is saved as its own print file.

Shapes are built as exact CAD solids (build123d): solids are joined, then every hole is cut out of them. The page draws
the same shapes itself while you drag them, using the very same rules for where each one sits.
"""
from __future__ import annotations

import math

import numpy as np

KINDS = ("box", "cylinder", "ball", "cone", "ramp", "tube", "hexagon", "text", "model", "drawing", "split", "screw", "thread", "picture", "snap")
NAMES = {"box": "Box", "cylinder": "Cylinder", "ball": "Ball", "cone": "Cone", "ramp": "Ramp", "tube": "Tube", "hexagon": "Hexagon",
         "text": "Text", "model": "Model", "drawing": "Drawing", "split": "Cutting line", "screw": "Screw hole", "thread": "Thread",
         "picture": "Picture", "snap": "Snap hook"}
MOST_POINTS = 500
DEFAULT_SIZE = {"box": [20, 20, 20], "cylinder": [20, 20, 20], "ball": [20, 20, 20], "cone": [20, 20, 20],
                "ramp": [20, 30, 15], "tube": [20, 20, 20], "hexagon": [20, 20, 10], "text": [10, 10, 2], "drawing": [20, 20, 10],
                "screw": [6, 6, 10], "thread": [20, 20, 12], "picture": [30, 30, 2],
                "snap": [8, 1.6, 10]}
DEFAULT_TEXT, DEFAULT_FONT = "Hello", "Arial Black"
EDGES = ("round", "bevel")
NO_ROUNDING = ("ball", "text", "model", "screw", "thread", "picture", "snap")
NO_FIT = ("text", "model", "screw", "thread", "picture", "snap")   # holes that can't be grown by the gap (screws and threads have their own)
MESH_KINDS = ("model", "thread", "picture")     # made as meshes, not exact CAD (so no STEP file)


def needs_mesh(s):
    return s["shape"] in MESH_KINDS or (s["shape"] == "text" and s.get("wrap") is not None)
SMALLEST_MM, LARGEST_MM = 0.4, 400.0
WALL_MM = 2.0
USE_KEYS = ("w", "d", "h", "x", "y", "z", "turn", "wall", "round")
TOPS = ("same", "circle", "square")
PULLS = ("out", "in", "both")
LOFT_POINTS = 96
REPEATS = ("row", "grid", "ring")
MOST_COPIES = 200
EDGE_CHOICES = ("all", "top", "bottom", "upright")
OPENINGS = ("top", "bottom", "none")
MAIN_SET = "Standard"


# ----------------------------------------------------------------------------
# Named sizes and sums ("width/2 + wall")
# ----------------------------------------------------------------------------
def size_name(text):
    """A size's name as kept: lower case, spaces become underscores. '' if it can't be a name."""
    import re
    n = re.sub(r"\s+", "_", str(text).strip().lower())
    return n if re.fullmatch(r"[a-z_][a-z0-9_]{0,30}", n) else ""


def evaluate(text, values):
    """A number, or a sum of numbers and size names with + - * / and brackets (min and max too). ValueError, in plain
    words, if it can't be worked out."""
    import ast
    import operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    src = str(text).strip().lower().replace("×", "*").replace("÷", "/")
    if not src:
        raise ValueError("it's empty")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:
        raise ValueError(f"'{text}' isn't a number or a sum I can read") from None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in values:
                return float(values[n.id])
            raise ValueError(f"there's no size called '{n.id}'")
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Div) and abs(b) < 1e-12:
                raise ValueError("it divides by nothing")
            return ops[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max") and n.args and not n.keywords:
            return (min if n.func.id == "min" else max)(ev(a) for a in n.args)
        raise ValueError("only numbers, size names, + - * / and brackets can be used")
    return ev(tree)


def size_values(sizes, sets=None, active=None):
    """The named sizes worked out for one size set: ({name: mm}, [problems in plain words]). A sum may use any other
    size, in any order; a size that can't be worked out is left out (and said)."""
    texts = {k: str(v) for k, v in (sizes or {}).items()}
    if active and active != MAIN_SET and sets and active in sets:
        texts.update({k: str(v) for k, v in sets[active].items() if k in texts})
    values, problems, left = {}, [], dict(texts)
    for _ in range(len(texts) + 1):
        moved = False
        for k, v in list(left.items()):
            try:
                values[k] = evaluate(v, values)
            except ValueError as e:
                if "there's no size called" in str(e) and any(f"'{n}'" in str(e) for n in left if n != k):
                    continue                                # waits for a size not worked out yet
                if f"there's no size called '{k}'" in str(e):
                    problems.append(f"The size '{k}' ({v}) uses itself, so it can't be worked out.")
                else:
                    problems.append(f"The size '{k}' ({v}): {e}.")
                left.pop(k)
                continue
            left.pop(k)
            moved = True
        if not left or not moved:
            break
    for k, v in left.items():
        problems.append(f"The size '{k}' ({v}) goes round in a circle with another size, so it can't be worked out.")
    return values, problems


def with_sizes(shapes, values, notes=None):
    """The shapes with every linked number ('use') worked out from the sizes. A link that can't be worked out keeps
    the number it had, with a note."""
    out = []
    for n, s in enumerate(shapes, 1):
        use = s.get("use") or {}
        if not use:
            out.append(s)
            continue
        s = {**s, "size": list(s["size"]), "at": list(s["at"])}
        for key, text in use.items():
            try:
                v = evaluate(text, values)
            except ValueError as e:
                if notes is not None:
                    notes.append(f"{NAMES.get(s['shape'], 'Shape')} {n}: its {USE_WORDS.get(key, key)} uses '{text}', but {e}, so it kept {_now(s, key):g} mm.")
                continue
            if key in ("w", "d", "h"):
                s["size"]["wdh".index(key)] = min(LARGEST_MM, max(SMALLEST_MM, v))
            elif key in ("x", "y", "z"):
                s["at"]["xyz".index(key)] = v
            elif key == "turn":
                s["turn"] = v % 360
            elif key == "wall":
                s["wall"] = max(0.4, v)
            elif key == "round":
                s["round"] = max(0.0, v)
        if s["shape"] == "ball":
            s["size"] = [s["size"][0]] * 3
        elif s["shape"] in ("cylinder", "cone", "tube", "hexagon", "text", "screw", "thread", "picture"):
            s["size"][1] = s["size"][0]
        out.append(s)
    return out


USE_WORDS = {"w": "width", "d": "depth", "h": "height", "x": "place left to right", "y": "place front to back",
             "z": "height off the bed", "turn": "turn", "wall": "wall", "round": "softening"}


def _now(s, key):
    if key in ("w", "d", "h"):
        return float(s["size"]["wdh".index(key)])
    if key in ("x", "y", "z"):
        return float(s["at"]["xyz".index(key)])
    return float(s.get(key) or 0)


def shapes_for(part, set_name=None, notes=None):
    """The board's shapes as they are built for one size set (the one shown if none is given)."""
    values, problems = size_values(part.get("sizes"), part.get("sets"), set_name or part.get("set"))
    if notes is not None:
        notes.extend(problems)
    return with_sizes(part["shapes"], values, notes)


# ----------------------------------------------------------------------------
# Patterns (copies in a row, a grid or a ring) and shapes left out for now
# ----------------------------------------------------------------------------
def expand(shapes, notes=None):
    """Every shape that is built: shapes left out ('off') are dropped, and repeats become their copies."""
    out, by_id = [], {s.get("id"): s for s in shapes if s.get("id") is not None}
    for s in shapes:
        if s.get("off"):
            continue
        rp = s.get("repeat")
        if not rp:
            out.append(s)
            continue
        base = {k: v for k, v in s.items() if k != "repeat"}
        kind, n, m = rp.get("kind"), max(1, int(rp.get("n") or 1)), max(1, int(rp.get("m") or 1))
        gap, gap2 = float(rp.get("gap") or 0), float(rp.get("gap2") or rp.get("gap") or 0)
        copies = []
        if kind == "row":
            copies = [(i * gap, 0.0, 0.0) for i in range(n)]
        elif kind == "grid":
            copies = [(i * gap, j * gap2, 0.0) for j in range(m) for i in range(n)]
        elif kind == "ring":
            about = by_id.get(rp.get("about"))
            cx, cy = (float(about["at"][0]), float(about["at"][1])) if about else (0.0, 0.0)
            x0, y0 = float(s["at"][0]) - cx, float(s["at"][1]) - cy
            for k in range(n):
                a = 2 * math.pi * k / n
                copies.append((cx + x0 * math.cos(a) - y0 * math.sin(a) - float(s["at"][0]),
                               cy + x0 * math.sin(a) + y0 * math.cos(a) - float(s["at"][1]), 360.0 * k / n))
        else:
            copies = [(0.0, 0.0, 0.0)]
        if len(copies) > MOST_COPIES:
            if notes is not None:
                notes.append(f"{NAMES.get(s['shape'], 'Shape')}: only the first {MOST_COPIES} of its {len(copies)} copies are made.")
            copies = copies[:MOST_COPIES]
        for dx, dy, dturn in copies:
            out.append({**base, "at": [float(s["at"][0]) + dx, float(s["at"][1]) + dy, float(s["at"][2])],
                        "turn": (float(s.get("turn") or 0) + dturn) % 360})
    return out


def placed(part, s):
    """Tip (tilt), flip and turn a shape built round its own footprint's middle, then put it where it goes."""
    from build123d import Plane, Pos, Rot, mirror
    flip = str(s.get("flip") or "")
    if flip:
        bb = part.bounding_box()
        if "x" in flip:
            part = mirror(part, about=Plane.YZ)
        if "y" in flip:
            part = mirror(part, about=Plane.XZ)
        if "z" in flip:
            part = mirror(part, about=Plane.XY.offset((bb.min.Z + bb.max.Z) / 2))
    rx, ry = (float(v) for v in (s.get("tilt") or [0.0, 0.0]))
    if rx or ry:
        part = Rot(0, ry, 0) * Rot(rx, 0, 0) * part
    x, y, z = (float(v) for v in s["at"])
    return Pos(x, y, z) * Rot(0, 0, float(s.get("turn") or 0)) * part


def hollow(part, s, notes=None):
    """Hollow a shape out, leaving walls 'shell' mm thick, with its top or bottom face open (or closed all round)."""
    from build123d import Axis, offset
    wall = float(s.get("shell") or 0)
    if wall <= 0:
        return part
    w, d, h = (float(x) for x in s["size"])
    thinnest = min(w, h) if s["shape"] in ("cylinder", "cone", "hexagon", "ball") else min(w, d, h)
    if wall * 2 >= thinnest - 0.4:
        if notes is not None:
            notes.append(f"{NAMES[s['shape']]}: a {wall:g} mm wall leaves no room inside, so it was left solid.")
        return part
    side = s.get("open") or "top"
    try:
        faces = part.faces().sort_by(Axis.Z)
        opening = []
        if side in ("top", "bottom"):
            f = faces[-1] if side == "top" else faces[0]
            if f.geom_type.name != "PLANE":
                raise ValueError("that side isn't flat")
            opening = [f]
        if not opening:                                     # closed all round: take the shrunk inside away
            return part - offset(part, amount=-wall)
        return offset(part, amount=-wall, openings=opening)
    except Exception:
        if notes is not None:
            notes.append(f"{NAMES[s['shape']]}: it couldn't be hollowed {'with its ' + side + ' open' if side != 'none' else ''}, so it was left solid.")
        return part


def hex_corners(across):
    """A hexagon's corners: across = the distance between two flat sides (measured front to back)."""
    r = across / math.sqrt(3)
    return [(r * math.cos(k * math.pi / 3), r * math.sin(k * math.pi / 3)) for k in range(6)]


def text_sketch(text, font, letter_mm):
    """Words as an exact flat CAD shape, made from the same letter outlines the name templates use."""
    from build123d import Polygon
    from . import text2d
    cs = text2d.text_shape(text, font, letter_mm)
    if cs.is_empty():
        raise ValueError("The text has no letters in it. Type some words.")
    area = lambda p: 0.5 * sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))   # noqa: E731
    sketch = None
    for piece in cs.decompose():
        rings = sorted(piece.to_polygons(), key=lambda p: -abs(area(p)))
        face = Polygon(*[(float(x), float(y)) for x, y in rings[0]], align=None)
        for hole in rings[1:]:
            face = face - Polygon(*[(float(x), float(y)) for x, y in hole], align=None)
        sketch = face if sketch is None else sketch + face
    return sketch


def outline_of(s, grow=0.0):
    """A drawing's outline as points, checked: at least three, not crossing itself. Grown outwards by `grow` mm."""
    import manifold3d
    pts = [(float(x), float(y)) for x, y in (s.get("points") or [])][:MOST_POINTS]
    if len(pts) < 3:
        raise ValueError("A drawing needs at least three points. Draw it again.")
    shoelace = 0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    cs = manifold3d.CrossSection([pts], manifold3d.FillRule.EvenOdd)
    if abs(shoelace) < 0.5 or abs(cs.area() - abs(shoelace)) > 0.01 * abs(shoelace) + 0.05:
        raise ValueError("A drawing crosses over itself, so it has no clear inside. Draw it again without crossing a line.")
    if shoelace < 0:                                        # drawn clockwise: turned round, so it pulls up (not down into the bed)
        pts = pts[::-1]
    if grow:
        cs = cs.offset(grow, manifold3d.JoinType.Round, 2.0, 32)
        ring = max(cs.to_polygons(), key=lambda q: abs(0.5 * sum(q[i][0] * q[(i + 1) % len(q)][1] - q[(i + 1) % len(q)][0] * q[i][1] for i in range(len(q)))))
        pts = [(float(x), float(y)) for x, y in ring]
    return pts


def _ring(pts, n):
    """A closed outline as n points evenly spaced along it (going anticlockwise), starting at its first point."""
    pts = [tuple(map(float, q)) for q in pts]
    if 0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts))) < 0:
        pts = [pts[0]] + pts[:0:-1]
    seg = [math.dist(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    total = sum(seg)
    out, at, i, run = [], 0.0, 0, 0.0
    for k in range(n):
        want = total * k / n
        while run + seg[i] < want - 1e-12:
            run += seg[i]
            i = (i + 1) % len(pts)
        t = (want - run) / seg[i] if seg[i] > 1e-12 else 0.0
        a, b = pts[i], pts[(i + 1) % len(pts)]
        out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    del at
    return out


def _top_ring(base, s):
    """The top outline of a pulled drawing that changes going up: the same shape, a circle or a square, sized top_scale %."""
    n = len(base)
    area = abs(0.5 * sum(base[i][0] * base[(i + 1) % n][1] - base[(i + 1) % n][0] * base[i][1] for i in range(n)))
    cx, cy = sum(q[0] for q in base) / n, sum(q[1] for q in base) / n
    k = float(s.get("top_scale") or 100) / 100.0
    kind = s.get("top") or "same"
    if kind == "same":
        return [(cx + (x - cx) * k, cy + (y - cy) * k) for x, y in base], (cx, cy)
    a0 = math.atan2(base[0][1] - cy, base[0][0] - cx)
    if kind == "circle":
        r = math.sqrt(area / math.pi) * k
        return [(cx + r * math.cos(a0 + 2 * math.pi * i / n), cy + r * math.sin(a0 + 2 * math.pi * i / n)) for i in range(n)], (cx, cy)
    half = math.sqrt(area) * k / 2                         # a square with the same area, started where the outline starts
    out = []
    for i in range(n):
        a = a0 + 2 * math.pi * i / n
        c, sn = math.cos(a), math.sin(a)
        m = max(abs(c), abs(sn))
        out.append((cx + half * c / m, cy + half * sn / m))
    return out, (cx, cy)


def lofted(pts, h, s):
    """A pulled drawing that tapers, changes shape or twists going up: outlines stacked and joined smoothly."""
    from build123d import Polygon, Pos, loft
    base = _ring(pts, LOFT_POINTS)
    top, (cx, cy) = _top_ring(base, s)
    twist = float(s.get("twist") or 0)
    k = max(2, 1 + math.ceil(abs(twist) / 12))
    sections = []
    for j in range(k):
        t = j / (k - 1)
        a = math.radians(twist * t)
        ring = []
        for (x0, y0), (x1, y1) in zip(base, top):
            x, y = x0 + (x1 - x0) * t - cx, y0 + (y1 - y0) * t - cy
            ring.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
        sections.append(Pos(0, 0, h * t) * Polygon(*ring, align=None))
    return loft(sections, ruled=(k == 2))


def changes_going_up(s):
    return (s.get("top") or "same") != "same" or abs(float(s.get("top_scale") or 100) - 100) > 0.01 or abs(float(s.get("twist") or 0)) > 0.01


def drawing_part(s, notes=None):
    """A drawing pulled up into a solid (tapering, changing shape or twisting if asked, or just its outline as a frame),
    or spun round its left edge into a round thing (a vase, a wheel), all the way round or part of the way."""
    import manifold3d
    from build123d import Axis, Plane, Polygon, Pos, extrude, fillet, revolve
    grow = fit_gap() if s.get("hole") and s.get("fit") else 0.0
    pts = outline_of(s, grow)
    h = float(s["size"][2])
    if s.get("mode") == "spin":
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        prof = [(max(0.0, x - x0), y - y0) for x, y in pts]
        if max(p[0] for p in prof) < 0.2:
            raise ValueError("A drawing to spin needs some width away from its left edge.")
        angle = float(s.get("angle") or 360)
        return revolve(Plane.XZ * Polygon(*prof, align=None), Axis.Z, revolution_arc=min(360.0, max(1.0, angle)))
    if changes_going_up(s):
        if s.get("frame") and notes is not None:
            notes.append("Drawing: a frame can't also taper or twist, so it is made solid.")
        part = lofted(pts, h, s)
    else:
        face = Polygon(*pts, align=None)
        r = float(s.get("round") or 0)
        if r > 0:
            for k in (1.0, 0.6, 0.3):
                try:
                    face = fillet(face.vertices(), r * k)
                    if k < 1.0 and notes is not None:
                        notes.append(f"Drawing: its corners are rounded by {r * k:.1f} mm, the most its sharpest corner allows.")
                    break
                except Exception:
                    continue
            else:
                if notes is not None:
                    notes.append("Drawing: its corners couldn't be rounded that much, so they were left sharp.")
        wall = float(s.get("frame") or 0)
        if wall > 0:                                       # just the outline: take the inside away, leaving walls
            inner = manifold3d.CrossSection([pts], manifold3d.FillRule.EvenOdd).offset(-wall, manifold3d.JoinType.Round, 2.0, 32)
            if inner.is_empty():
                if notes is not None:
                    notes.append(f"Drawing: a {wall:g} mm wall leaves no room inside, so it is solid.")
            else:
                for ring in inner.to_polygons():
                    if len(ring) >= 3:
                        face = face - Polygon(*[(float(x), float(y)) for x, y in ring], align=None)
        part = extrude(face, h)
    way = s.get("extrude") or "out"
    if way == "in":
        part = Pos(0, 0, -h) * part
    elif way == "both":
        part = Pos(0, 0, -h / 2) * part
    return part


def soften(part, s, notes=None):
    """Round (or bevel) a shape's edges by its 'round' mm. Exact CAD rounding, not smoothing.
    Too much for the shape is cut down to what fits, with a note."""
    from build123d import GeomType, chamfer, fillet
    r = float(s.get("round") or 0)
    kind = s["shape"]
    if r <= 0 or kind in NO_ROUNDING:
        return part
    w, d, h = (float(x) for x in s["size"])
    thinnest = {"box": min(w, d, h), "ramp": min(w, d, h) * 0.5, "hexagon": min(w, h), "cylinder": min(w, h),
                "cone": min(w / 2, h), "tube": min(float(s.get("wall") or WALL_MM), h)}[kind]
    most = thinnest / 2 - 0.05
    if r > most:
        if notes is not None:
            notes.append(f"{NAMES[kind]}: rounded by {max(most, 0):.1f} mm, the most that fits; {r:g} mm is more than the shape allows.")
        r = most
    if r <= 0.05:
        return part
    from build123d import Axis
    edges = part.edges().filter_by(GeomType.CIRCLE) if kind in ("cylinder", "cone", "tube") else part.edges()
    which = s.get("edges") or "all"
    try:
        if which == "top":
            edges = part.edges().group_by(Axis.Z)[-1]
        elif which == "bottom":
            edges = part.edges().group_by(Axis.Z)[0]
        elif which == "upright":
            edges = part.edges().filter_by(Axis.Z)
    except Exception:
        edges = []
    if not len(edges):
        if notes is not None:
            notes.append(f"{NAMES[kind]}: it has no {which} edges to soften.")
        return part
    tool = chamfer if s.get("edge") == "bevel" else fillet
    for k in (1.0, 0.7, 0.45, 0.25):                       # sharp corners (a ramp's front edge) take less than flat sides
        try:
            return tool(edges, r * k) if tool is fillet else tool(edges, length=r * k)
        except Exception:
            continue
    if notes is not None:
        notes.append(f"{NAMES[kind]}: its edges couldn't be rounded at that size, so they were left sharp.")
    return part


def fit_gap():
    from . import calibrate
    return float(calibrate.current()["fit"])


def shape_part(s, notes=None):
    """One shape as an exact CAD solid, in place on the bed."""
    from build123d import Align, Box, Cone, Cylinder, Plane, Polygon, Pos, Rot, Sphere, extrude
    w, d, h = (float(x) for x in s["size"])
    if s.get("hole") and s.get("fit") and s["shape"] not in NO_FIT and s["shape"] != "drawing":      # room all round (not up and down) for the thing it holds
        g = fit_gap()
        w, d = w + 2 * g, d + 2 * g
        if s["shape"] == "tube":
            s = {**s, "wall": float(s.get("wall") or WALL_MM) + 2 * g}
    base = (Align.CENTER, Align.CENTER, Align.MIN)
    kind = s["shape"]
    if kind == "box":
        part = Box(w, d, h, align=base)
    elif kind == "cylinder":
        part = Cylinder(w / 2, h, align=base)
    elif kind == "ball":
        part = Pos(0, 0, w / 2) * Sphere(w / 2)
    elif kind == "cone":
        part = Cone(w / 2, 0, h, align=base)
    elif kind == "ramp":                                   # low at the front, rising to its full height at the back
        part = extrude(Plane.YZ * Polygon((-d / 2, 0), (d / 2, 0), (d / 2, h), align=None), amount=w / 2, both=True)
    elif kind == "tube":
        wall = min(float(s.get("wall") or WALL_MM), w / 2 - 0.2)
        part = Cylinder(w / 2, h, align=base) - Cylinder(w / 2 - wall, h, align=base)
    elif kind == "hexagon":
        part = extrude(Polygon(*hex_corners(w), align=None), h)
    elif kind == "text":
        part = extrude(text_sketch(s.get("text") or DEFAULT_TEXT, s.get("font") or DEFAULT_FONT, w), h)
    elif kind == "drawing":
        part = hollow(drawing_part(s, notes), s, notes)
        return placed(part, s)
    elif kind == "screw":
        from . import cad_extras
        return placed(cad_extras.screw_part(s), s)
    elif kind == "snap":
        from . import cad_fits
        return placed(cad_fits.snap_part(s), s)
    elif kind in ("thread", "picture"):
        raise ValueError("it is made as a mesh")
    else:
        raise ValueError(f"I don't know the shape '{kind}'.")
    part = hollow(soften(part, s, notes), s, notes)
    return placed(part, s)


def label(s, n=None):
    return f"{NAMES.get(s['shape'], 'Shape')}{' ' + str(n) if n else ''}"


def _made(shapes, make, notes):
    """Each shape made, or left out with a plain note if it can't be (the rest still build)."""
    out = []
    for s in shapes:
        try:
            out.append((s, make(s)))
        except Exception as e:                              # noqa: BLE001 - one bad shape mustn't stop the board
            if notes is not None:
                why = str(e) if isinstance(e, ValueError) and str(e) else "its sizes don't make a shape"
                notes.append(f"{label(s)} couldn't be made ({why.rstrip('.')}), so it was left out for now.")
    return out


def _is_solid(s):
    return not s.get("hole") and not s.get("overlap") and s["shape"] not in ("split", "screw")


def _trim_exact(p, o):
    """A solid trimmed to the part inside an overlap shape, if they touch (None if nothing is left)."""
    pb, ob = p.bounding_box(), o.bounding_box()
    if pb.max.X < ob.min.X or ob.max.X < pb.min.X or pb.max.Y < ob.min.Y or ob.max.Y < pb.min.Y or pb.max.Z < ob.min.Z or ob.max.Z < pb.min.Z:
        return p
    inside = p & o
    if inside is None or getattr(inside, "volume", 0) < 1e-6:
        return p                                            # it only grazes it: left alone
    return inside


def _trim_mesh(p, o):
    inside = p ^ o
    return p if inside.is_empty() or inside.volume() < 1e-6 else inside


def combine(shapes, notes=None):
    """Join the solid shapes, keep only what is inside any 'overlap' shapes, then cut the holes (a hole for one shape
    cuts just that shape first). Returns the exact CAD result, or None if nothing is solid."""
    made = _made([s for s in shapes if s["shape"] != "split"], lambda s: shape_part(s, notes), notes)
    solids = [(s, p) for s, p in made if _is_solid(s)]
    if not solids:
        return None
    for s, hole in made:
        if (s.get("hole") or s["shape"] == "screw") and s.get("only") is not None:
            solids = [(t, p - hole if t.get("id") == s["only"] else p) for t, p in solids]
    for s, o in made:
        if s.get("overlap"):
            solids = [(t, _trim_exact(p, o)) for t, p in solids]
    solids = [(t, p) for t, p in solids if p is not None]
    if not solids:
        return None
    result = solids[0][1]
    for _, p in solids[1:]:
        result = result + p
    for s, p in made:
        if (s.get("hole") or s["shape"] == "screw") and s.get("only") is None:
            result = result - p
    return result


def model_solid(s, folder=None):
    """Your model as a solid, sized by its height (or stretched to all three sizes), flipped, tipped, turned and put
    where it stands on the board."""
    from . import models
    m = models.load(s.get("model"), folder)
    b = m.bounding_box()
    k = float(s["size"][2]) / max(1e-6, b[5] - b[2])
    if s.get("free"):
        m = m.scale((float(s["size"][0]) / max(1e-6, b[3] - b[0]), float(s["size"][1]) / max(1e-6, b[4] - b[1]), k))
    else:
        m = m.scale((k, k, k))
    flip = str(s.get("flip") or "")
    for axis, normal in (("x", (1, 0, 0)), ("y", (0, 1, 0))):
        if axis in flip:
            m = m.mirror(normal)
    if "z" in flip:
        bb = m.bounding_box()
        m = m.mirror((0, 0, 1)).translate((0, 0, bb[2] + bb[5]))
    rx, ry = (float(v) for v in (s.get("tilt") or [0.0, 0.0]))
    if rx or ry:
        m = m.rotate((rx, 0.0, 0.0)).rotate((0.0, ry, 0.0))
    return m.rotate((0.0, 0.0, float(s.get("turn") or 0))).translate(tuple(float(x) for x in s["at"]))


def mesh_of(s, folder=None, notes=None, byid=None):
    from . import cad
    if s["shape"] == "model":
        return model_solid(s, folder)
    if needs_mesh(s) or (s["shape"] == "picture"):
        from . import cad_extras
        return cad_extras.mesh_part(s, folder, (byid or {}).get(s.get("wrap")))
    return cad.to_manifold(shape_part(s, notes))


def combine_meshes(shapes, folder=None, notes=None):
    """The same as combine(), done shape by shape on meshes: for a board with your model on it, and for the rare
    board whose exact result won't mesh into a sealed solid (two rounded shapes meeting at an awkward angle)."""
    import manifold3d
    byid = {t.get("id"): t for t in shapes if t.get("id") is not None}
    made = _made([s for s in shapes if s["shape"] != "split"], lambda s: mesh_of(s, folder, notes, byid), notes)
    solids = [(s, p) for s, p in made if _is_solid(s)]
    if not solids:
        return None
    for s, hole in made:
        if (s.get("hole") or s["shape"] == "screw") and s.get("only") is not None:
            solids = [(t, p - hole if t.get("id") == s["only"] else p) for t, p in solids]
    for s, o in made:
        if s.get("overlap"):
            solids = [(t, _trim_mesh(p, o)) for t, p in solids]
    parts = [p for _, p in solids]
    out = manifold3d.Manifold.batch_boolean(parts, manifold3d.OpType.Add) if len(parts) > 1 else parts[0]
    holes = [p for s, p in made if (s.get("hole") or s["shape"] == "screw") and s.get("only") is None]
    if holes:
        out = out - (manifold3d.Manifold.batch_boolean(holes, manifold3d.OpType.Add) if len(holes) > 1 else holes[0])
    return out


def M_add(parts):
    import manifold3d
    return manifold3d.Manifold.batch_boolean(parts, manifold3d.OpType.Add) if len(parts) > 1 else parts[0]


def make_group(shapes, folder=None, notes=None):
    """Some solid shapes with every hole cut out of them: (exact CAD result or None, sealed mesh or None).
    A board with your model on it is joined on meshes (a model has no exact CAD form)."""
    from . import cad
    if not any(_is_solid(s) for s in shapes):
        return None, None
    if any(needs_mesh(s) for s in shapes):
        return None, combine_meshes(shapes, folder, notes)
    exact = combine(shapes, notes)
    if exact is None:                                     # every solid shape on it couldn't be made (each has a note)
        return None, None
    try:
        return exact, cad.to_manifold(exact)
    except (ValueError, AttributeError):
        return exact, combine_meshes(shapes, folder, notes)


def describe(s) -> str:
    words = _describe(s)
    more = []
    if s.get("off"):
        more.append("left out for now")
    if s.get("overlap"):
        more.append("keeps only the overlap")
    if s.get("only") is not None and s.get("hole"):
        more.append("cuts one shape")
    rp = s.get("repeat")
    if rp:
        n = int(rp.get("n") or 1) * (int(rp.get("m") or 1) if rp.get("kind") == "grid" else 1)
        more.append(f"{n} copies in a {rp.get('kind')}")
    if s.get("tilt") and any(float(v) for v in s["tilt"]):
        more.append("tipped")
    if s.get("flip"):
        more.append("flipped")
    if s.get("shell"):
        more.append(f"hollow, {float(s['shell']):g} mm walls")
    if s.get("wrap") is not None:
        more.append("wrapped round a shape")
    if s.get("moves"):
        more.append("turns" if s["moves"]["kind"] == "turn" else "slides")
    if s["shape"] == "split" and s.get("lip"):
        more.append("with a lip and groove")
    return words + (f" ({', '.join(more)})" if more else "")


def _describe(s) -> str:
    w, d, h = s["size"]
    name = NAMES[s["shape"]]
    if s["shape"] == "split":
        return f"Cutting line, {float(s['at'][2]):g} mm up: cuts it into two parts"
    if s["shape"] == "model":
        from . import models
        return (f"Your model ({models.title_of(s.get('model'))}){' (hole)' if s.get('hole') else ''}"
                f"{' (separate part)' if s.get('apart') and not s.get('hole') else ''}, {h:g} mm tall")
    if s["shape"] == "drawing":
        n = len(s.get("points") or [])
        how = f"spun round, {h:g} mm tall" if s.get("mode") == "spin" else f"pulled up {h:g} mm"
        return f"Drawing{' (hole)' if s.get('hole') else ' (separate part)' if s.get('apart') else ''}, {n} points, {how}"
    if s["shape"] == "text":
        return f"Text \"{s.get('text') or DEFAULT_TEXT}\"{' (cut in)' if s.get('hole') else ''}, letters {w:g} mm tall, {h:g} mm thick"
    if s["shape"] == "snap":
        from . import cad_fits
        return cad_fits.describe_snap(s) + (" (separate part)" if s.get("apart") else "")
    if s["shape"] == "screw":
        from . import cad_extras
        return f"Screw hole, {s.get('screw') or 'M3'} {cad_extras.HEAD_WORDS.get(s.get('head') or 'plain')}, {h:g} mm deep"
    if s["shape"] == "thread":
        return (f"Thread{' (threaded hole)' if s.get('hole') else ' (separate part)' if s.get('apart') else ''}, {w:g} mm across, "
                f"{float(s.get('pitch') or 3):g} mm a turn, {h:g} mm long")
    if s["shape"] == "picture":
        return f"Picture '{s.get('picture') or '?'}'{' (cut in)' if s.get('hole') else ''}, {w:g} mm across, {h:g} mm thick"
    if s["shape"] == "ball":
        size = f"{w:g} mm across"
    elif s["shape"] in ("cylinder", "cone", "tube", "hexagon"):
        size = f"{w:g} mm across, {h:g} mm tall"
    else:
        size = f"{w:g} × {d:g} × {h:g} mm"
    extra = " (hole, with room to fit)" if s.get("hole") and s.get("fit") else " (hole)" if s.get("hole") else \
        " (separate part)" if s.get("apart") else ""
    return f"{name}{extra}, {size}"


def name_from(project_name: str) -> str:
    """A friendly name for a stand from a project's name: cute_dog_3d_model -> Cute Dog."""
    import re
    words = [w for w in re.split(r"[\s_\-]+", str(project_name)) if w and w.lower() not in
             ("3d", "model", "models", "tripo", "obj", "stl", "glb", "repaired", "final", "copy", "v1", "v2", "new")]
    return " ".join(w.capitalize() for w in words[:3]) or "My Model"


def stand_shapes(model_value, model_size, name, folder=None):
    """A ready-made start for 'put it on a stand': a rounded base, the model standing on it towards the back,
    and its name raised along the front. Every piece is an ordinary shape afterwards, to change as you like."""
    from . import text2d
    w, d, h = (float(x) for x in model_size)
    base_h, edge, front = 6.0, 8.0, 22.0
    bw, bd = round(w + 2 * edge, 1), round(d + edge + front, 1)
    cy = bd / 2 - edge - d / 2                                  # the model's middle, front to back
    letters = 9.0
    try:
        wide = lambda size: (lambda b: b[2] - b[0])(text2d.text_shape(name, DEFAULT_FONT, size).bounds())   # noqa: E731
        while letters > 4 and wide(letters) > bw - 10:
            letters -= 0.5
    except Exception:
        pass
    ty = (-bd / 2 + (cy - d / 2)) / 2                          # the middle of the strip in front of the model
    return [
        {"shape": "box", "size": [bw, bd, base_h], "at": [0.0, 0.0, 0.0], "turn": 0.0, "hole": False, "round": 2.0, "edge": "round"},
        {"shape": "model", "size": [round(w, 2), round(d, 2), round(h, 2)], "at": [0.0, round(cy, 2), base_h - 0.8], "turn": 0.0,
         "hole": False, "model": model_value},
        {"shape": "text", "size": [letters, letters, 2.0], "at": [0.0, round(ty, 2), base_h - 0.5], "turn": 0.0, "hole": False,
         "text": name, "font": DEFAULT_FONT},
    ]


def wiggle_checks(shapes, pieces, folder=None, found=None):
    """'Wiggle it': for each joint's moving part, how far it really turns or slides, and whether it would print stuck."""
    from . import cad_fits, checks
    out = []
    groups = {}
    for s in shapes:
        if s.get("moves") and not s.get("hole") and not s.get("off"):
            groups.setdefault(cad_fits.moves_key(s["moves"]), (s["moves"], []))[1].append(s)
    byid = {t.get("id"): t for t in shapes if t.get("id") is not None}
    for moves, members in groups.values():
        try:
            import manifold3d
            marks = [mesh_of(s, folder, None, byid) for s in members]
            mark = manifold3d.Manifold.batch_boolean(marks, manifold3d.OpType.Add) if len(marks) > 1 else marks[0]
            moving = [p for p in pieces if (p ^ mark).volume() > 0.5 * p.volume()]      # mostly made of the moving shapes
            fixed = [p for p in pieces if not any(p is q for q in moving)]
            if not moving or not fixed:
                continue
            mv = manifold3d.Manifold.batch_boolean(moving, manifold3d.OpType.Add) if len(moving) > 1 else moving[0]
            got = cad_fits.wiggle(fixed, mv, moves, max(0.25, float(fit_gap())))
        except Exception:                                   # noqa: BLE001 - a check must never stop the build
            continue
        out.append(checks._item("warn" if got["stuck"] else "pass", "Wiggle it (moving parts)", got["text"]))
        if found is not None:                               # the page wiggles it on the board within this range
            found[cad_fits.moves_key(moves)] = {"lo": got["lo"], "hi": got["hi"], "stuck": got["stuck"], "text": got["text"]}
    return out


def checks_for(result, resolved, pieces, shapes):
    from . import checks, repair
    item = checks._item
    out = []
    sealed = all(repair.manifold_ok(p) for p in pieces)
    out.append(item("pass" if sealed else "warn", "Sealed solid", "Every piece is a sealed solid." if sealed
                    else "A piece did not come out as a sealed solid. Tell Claude: this is a fault in the tool."))
    joined = result.get("joined_count", len(pieces))
    apart = len(pieces) - joined
    also = f" {apart} separate part{'s print' if apart != 1 else ' prints'} in {'their own files' if apart != 1 else 'its own file'}." if apart else ""
    if joined > 1:
        out.append(item("warn", "Pieces", f"It comes out as {joined} separate pieces, because some shapes don't touch. "
                                          "That's fine if you meant it; if not, move them until they overlap a little." + also))
    else:
        out.append(item("pass", "Pieces", ("Everything is joined into one piece." if joined else "") + also))
    floating = [i for i, p in enumerate(pieces[:joined]) if p.bounding_box()[2] > 0.05]
    sunk = [i for i, p in enumerate(pieces[:joined]) if p.bounding_box()[2] < -0.05]
    out.append(item("warn" if floating or sunk else "pass", "Sits on the bed",
                    f"{len(floating)} piece{'s' if len(floating) != 1 else ''} start{'s' if len(floating) == 1 else ''} above the bed, so it would print in mid-air. "
                    "Lower it to the bed, or join it to something that sits on the bed." if floating else
                    "Part of it goes below the bed, which can't print (the slicer would cut it off). Raise it, or press Down to the bed."
                    if sunk else "Everything starts on the bed."))
    cyl = f"the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across, {checks.SMALL_DEEP:g} mm deep)"
    small = [p for p in pieces if checks.fits_cylinder(repair.from_manifold(p)[0])["fits"]]
    out.append(item("warn" if small else "pass", "Small parts (choking hazard for under-3s)",
                    (f"{'It' if len(pieces) == 1 else str(len(small)) + ' of the pieces'} would fit completely inside {cyl}, the size used to judge "
                     "choking hazards for children under 3. Not for under-3s as a loose part." if small else f"Nothing fits inside {cyl}.")
                    + " This is a size check only, not a safety test or a certification."))
    bed = resolved["printer"]["bed"]
    lo = np.min([p.bounding_box()[:3] for p in pieces], axis=0)
    hi = np.max([p.bounding_box()[3:] for p in pieces], axis=0)
    off = lo[0] < -bed[0] / 2 - 1e-6 or hi[0] > bed[0] / 2 + 1e-6 or lo[1] < -bed[1] / 2 - 1e-6 or hi[1] > bed[1] / 2 + 1e-6 or hi[2] > bed[2] + 1e-6
    out.append(item("warn" if off else "pass", "Fits the printer",
                    f"Part of it hangs off the {bed[0]:g} x {bed[1]:g} mm bed or is taller than {bed[2]:g} mm. Move it inwards or make it smaller."
                    if off else f"It fits on the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer, where you put it."))
    return out


def build(resolved, part, folder, progress=lambda m: None, write_files=True) -> dict:
    from . import cad, checks, joints, repair
    progress(f"Building the shapes of '{part['id']}'…")
    result = {"kind": "design", "title": "Shape board", "part": part, "shapes": part["shapes"], "labels": [describe(s) for s in part["shapes"]],
              "checklist": [], "jointed": None, "after": {"size": [0.0, 0.0, 0.0]}, "notes": [],
              "outputs": {"print": None, "step": None, "prints": [], "card": None, "checks_file": None, "folder": folder / "output"}}
    shapes = expand(shapes_for(part, notes=result["notes"]), result["notes"])
    result["size_values"] = size_values(part.get("sizes"), part.get("sets"), part.get("set"))[0]
    splits = [s for s in shapes if s["shape"] == "split"]
    shapes = [s for s in shapes if s["shape"] != "split"]
    holes = [s for s in shapes if s.get("hole") or s.get("overlap")]
    together = [s for s in shapes if _is_solid(s) and not s.get("apart")]
    apart = [s for s in shapes if _is_solid(s) and s.get("apart")]
    if not together and not apart:
        result["notes"].append("The board is empty. Pick a shape to drop on it." if not shapes else
                               "Every shape is a hole, so there is nothing to print yet. Make one of them Solid.")
        return result
    groups = []                                    # (file name, exact or None, mesh) for the joined part, then each separate one
    try:
        if together:
            groups.append((part["id"], *make_group(together + holes, folder, result["notes"])))
            if splits and groups[0][2] is not None:
                groups[0:1] = cut_in_two(groups[0], splits[0], result["notes"])
                if len(splits) > 1:
                    result["notes"].append("Only the first cutting line is used; take the others away.")
        apart_exact = None
        if apart:                          # separate shapes that touch make one part (a lid and its lip); each part its own file
            mine = [h for h in holes if not h.get("fit")]           # a hole left room to fit is for a separate part to go in
            apart_exact, apart_mesh = make_group(apart + mine, folder, result["notes"])
            if apart_mesh is not None:
                bits = [b for b in apart_mesh.decompose() if b.volume() > 1e-3]
                bits.sort(key=lambda b: (round(b.bounding_box()[0], 1), b.bounding_box()[1]))
                for n, b in enumerate(bits, 1):
                    groups.append((f"{part['id']}_part{n}", None, b))
    except ValueError as e:
        result["notes"].append(str(e))
        return result
    joined_pieces = []
    n_joined = (2 if splits and len(groups) > 1 and groups[1][0].endswith("_top") else 1) if together else 0
    for g in groups[:n_joined]:
        if g[2] is not None:
            joined_pieces += [p for p in sorted(g[2].decompose(), key=lambda p: -p.volume()) if p.volume() > 1e-3]
    apart_pieces = [g[2] for g in groups[n_joined:] if g[2] is not None and g[2].volume() > 1e-3]
    pieces = joined_pieces + apart_pieces
    if not pieces:
        result["notes"].append("The holes take away everything. Make a hole smaller or move it.")
        return result
    if apart_pieces:
        result["notes"].append("Separate parts are saved in their own files, standing on the bed where they are on the board.")
    if any(s["shape"] == "model" for s in shapes):
        result["notes"].append("Your model is a mesh, not exact CAD, so anything joined to it comes as an STL only (no STEP file).")
    v, f, owner = joints.merged(pieces)
    lo = np.min([p.bounding_box()[:3] for p in pieces], axis=0)
    hi = np.max([p.bounding_box()[3:] for p in pieces], axis=0)
    size = [round(float(x), 1) for x in hi - lo]
    result.update({
        "jointed": {"verts": v, "faces": f, "owner": owner, "pieces": len(pieces), "piece_part": [0] * len(pieces),
                    "part_centres": [[0.0, 0.0, size[2] / 2]]},
        "after": {"size": size, "watertight": True, "volume_cm3": round(sum(p.volume() for p in pieces) / 1000, 1), "triangles": int(len(f))},
        "piece_solids": pieces, "plate_solids": pieces, "joined_count": len(joined_pieces),
    })
    result["checklist"] = checks_for(result, resolved, pieces, shapes)
    result["wiggles"] = {}
    result["checklist"] += wiggle_checks(shapes, pieces, folder, result["wiggles"])
    if write_files:
        import trimesh
        from build123d import export_step
        out = folder / "output"
        out.mkdir(parents=True, exist_ok=True)
        for old in list(out.glob(f"{part['id']}_part*.stl")) + list(out.glob(f"{part['id']}_part*.step")) + \
                [out / f"{part['id']}.stl", out / f"{part['id']}.step", out / f"{part['id']}_top.stl", out / f"{part['id']}_top.step"]:
            old.unlink(missing_ok=True)                # an earlier build's files, so none are left over
        for name, exact, meshed in groups:
            if meshed is None or meshed.is_empty():
                continue
            if name != part["id"] and not name.endswith("_top"):           # a separate part stands on the bed
                meshed = meshed.translate((0.0, 0.0, -meshed.bounding_box()[2]))
                if exact is not None:
                    from build123d import Pos
                    exact = Pos(0, 0, -exact.bounding_box().min.Z) * exact
            stl = out / f"{name}.stl"
            mv, mf = repair.from_manifold(meshed)
            trimesh.Trimesh(mv, mf, process=False).export(stl)
            step = None
            if exact is not None:
                step = out / f"{name}.step"
                export_step(exact, str(step))
            result["outputs"]["prints"].append(stl)
            if result["outputs"]["print"] is None:
                result["outputs"].update(print=stl, step=step)
        if apart_exact is not None:                    # every separate part, exact, in one CAD file
            export_step(apart_exact, str(out / f"{part['id']}_parts.step"))
        (out / f"{part['id']}_in_one.stl").unlink(missing_ok=True)
        if any(s.get("moves") for s in shapes) and len(pieces) > 1:
            # a joint that prints in one go: every part where it is, in one file, so a slicer can't arrange them apart
            whole = M_add(list(pieces))
            tv, tf = repair.from_manifold(whole.translate((0.0, 0.0, -whole.bounding_box()[2])))
            one = out / f"{part['id']}_in_one.stl"
            trimesh.Trimesh(tv, tf, process=False).export(one)
            result["outputs"]["prints"].insert(0, one)
            result["outputs"].update(print=one)
            result["notes"].append(f"It moves, so print {one.name}: every part in place, in one file (if your slicer splits it into "
                                   "objects, don't let it arrange them).")
        for old in out.glob(f"{part['id']}_size_*.stl"):
            old.unlink(missing_ok=True)
        if part.get("sets"):                             # every other size set, in its own file
            active = part.get("set") or MAIN_SET
            for set_name in [MAIN_SET, *part["sets"]]:
                if set_name == active:
                    continue
                progress(f"Making the {set_name} size…")
                extra = save_size_set(part, set_name, folder, out, result["notes"])
                if extra:
                    result["outputs"]["prints"].append(extra)
        result["outputs"]["checks_file"] = out / f"{part['id']}_checks.txt"
        result["outputs"]["checks_file"].write_text(checks.checks_text(resolved["project"], result["checklist"]), encoding="utf-8")
    return result


def cut_in_two(group, line, notes=None):
    """The joined part cut in two by a cutting line: [(bottom), (top)] groups, the top turned over so its cut face sits
    on the bed (when the line is level), each its own print file."""
    import manifold3d
    from build123d import Keep, Plane, Pos, Rot, split
    name, exact, mesh = group
    rx, ry = (float(v) for v in (line.get("tilt") or [0.0, 0.0]))
    turn = float(line.get("turn") or 0)
    rot = np.array(_rotation(rx, ry, turn))
    n = rot @ np.array([0.0, 0.0, 1.0])
    p = np.array([float(v) for v in line["at"]])
    off = float(np.dot(n, p))
    top_m, bottom_m = mesh.trim_by_plane(tuple(n), off), mesh.trim_by_plane(tuple(-n), -off)
    if top_m.is_empty() or bottom_m.is_empty():
        if notes is not None:
            notes.append("The cutting line doesn't pass through the shapes, so nothing was cut. Move it up or down.")
        return [group]
    top_x = bottom_x = None
    level = abs(rx) < 1e-6 and abs(ry) < 1e-6
    if line.get("lip"):                                    # a lip and groove so the halves line up (CAD studio A6)
        from . import cad_fits
        if level:
            bottom_m, top_m = cad_fits.lip_and_groove(bottom_m, top_m, off, fit_gap(), notes)
            exact = None                                   # the lip is made on the meshes, so these parts come as STL only
        elif notes is not None:
            notes.append("A lip and groove needs a level cutting line, so this cut is left plain.")
    if exact is not None:
        try:
            plane = Plane(origin=tuple(p), z_dir=tuple(n))
            top_x, bottom_x = split(exact, bisect_by=plane, keep=Keep.TOP), split(exact, bisect_by=plane, keep=Keep.BOTTOM)
        except Exception:
            top_x = bottom_x = None
    level = abs(rx) < 1e-6 and abs(ry) < 1e-6
    if level:                                              # turn the top over: its flat cut face goes on the bed
        zc = off
        top_m = top_m.rotate((180.0, 0.0, 0.0)).translate((0.0, 0.0, 0.0))
        top_m = top_m.translate((0.0, 0.0, -top_m.bounding_box()[2]))
        if top_x is not None:
            top_x = Rot(180, 0, 0) * top_x
            top_x = Pos(0, 0, -top_x.bounding_box().min.Z) * top_x
        del zc
    else:
        top_m = top_m.translate((0.0, 0.0, -top_m.bounding_box()[2]))
    # side by side, so the two parts don't sit on top of each other
    bb, tb = bottom_m.bounding_box(), top_m.bounding_box()
    shift = (bb[3] - tb[0]) + 8.0
    top_m = top_m.translate((shift, 0.0, 0.0))
    if top_x is not None:
        top_x = Pos(shift, 0, 0) * top_x
    if notes is not None:
        notes.append("Cut into two parts at the cutting line: the bottom, and the top" + (" turned over so its cut face sits on the bed." if level else "."))
    del manifold3d
    return [(name, bottom_x, bottom_m), (f"{name}_top", top_x, top_m)]


def _rotation(rx, ry, rz):
    """Tilt round x, then y, then turn round z (the same order the shapes use)."""
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    X = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    Y = [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
    Z = [[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]
    return np.array(Z) @ np.array(Y) @ np.array(X)


def save_size_set(part, set_name, folder, out, notes=None):
    """One size set's print file (the joined part only): <id>_size_<set>.stl. None if it can't be made."""
    import trimesh
    from . import repair
    quiet = []
    shapes = expand(shapes_for(part, set_name, quiet), quiet)
    shapes = [s for s in shapes if s["shape"] != "split" and not s.get("apart")]
    try:
        _, mesh = make_group(shapes, folder, quiet)
    except ValueError:
        mesh = None
    if mesh is None or mesh.is_empty():
        if notes is not None:
            notes.append(f"The {set_name} size couldn't be made.")
        return None
    safe = "".join(ch if ch.isalnum() else "_" for ch in set_name)[:30]
    stl = out / f"{part['id']}_size_{safe}.stl"
    v, f = repair.from_manifold(mesh)
    trimesh.Trimesh(v, f, process=False).export(stl)
    return stl
