"""The one edge connector every panel shares, and the panels built with it."""
from __future__ import annotations

import math

KEYWORD = "edge"          # the word used in a recipe

NOTE = """\
EDGE CONNECTOR. One profile for every edge of every panel: a row of square fingers with
finger-sized notches between them, like the corner of a wooden box. Where two panels meet at a
right angle, one panel's fingers fill the other's notches, and a small air gap (the push-fit
number, 0.15 mm) makes them go together with a firm push and stay. The pattern always runs the
same way round each panel - clockwise, looking at its outside face - which is what makes one
profile enough: any two edges of the same length fit each other. If two panels ever meet
finger to finger, turn one of them over. Panels are flat and print lying down with no supports.
Use it for walls, floors, ceilings and base plates.
"""

# Every number the connector is built from.
DEFAULTS = {
    "finger": 8.0,          # the width fingers aim for, mm (each edge adjusts it slightly so a whole number fit)
    "clearance": 0.15,      # air gap each side of a finger in its notch, mm
    "tab_w": 8.0,           # width of the tabs on a sloped gable edge that hold a roof panel, mm
}
EDGES = ("top", "right", "bottom", "left")       # the order they come in, going clockwise seen from the outside
MIN_EDGE = 16.0             # an edge shorter than this has no room for a finger and a notch


def layout(length, finger=DEFAULTS["finger"]):
    """How an edge of this length is divided: (number of finger-and-notch pairs, width of each finger or notch)."""
    if length < MIN_EDGE:
        raise ValueError(f"An edge {length:g} mm long is too short for the connector. Edges need to be at least {MIN_EDGE:g} mm.")
    pairs = max(1, int(round(length / (2 * finger))))
    return pairs, length / (2 * pairs)


def notches(length, thickness, clearance=DEFAULTS["clearance"], finger=DEFAULTS["finger"]):
    """The notches along one edge, going clockwise: a list of (start, end, depth), measured along the edge from its
    beginning and inwards from the panel's outline. The edge starts with a finger and ends with a notch."""
    pairs, w = layout(length, finger)
    return [((2 * j + 1) * w - clearance / 2, (2 * j + 2) * w + clearance / 2, thickness + clearance) for j in range(pairs)]


def fingers(length, thickness, clearance=DEFAULTS["clearance"], finger=DEFAULTS["finger"]):
    """The fingers along one edge, going clockwise: a list of (start, end). The first finger starts a little way in,
    because the notch at the end of the edge before it takes the corner."""
    pairs, w = layout(length, finger)
    out = []
    for j in range(pairs):
        start = 2 * j * w + clearance / 2
        if j == 0:
            start = thickness + clearance
        out.append((start, (2 * j + 1) * w - clearance / 2))
    return out


def _to_panel(edge, width, height):
    """A function turning (distance along the edge, distance in from it) into a place on the panel, for one edge.
    The panel lies in X and Y with its outside face up; (0, 0) is its bottom-left corner seen from outside."""
    return {"top": lambda s, d: (s, height - d), "right": lambda s, d: (width - d, height - s),
            "bottom": lambda s, d: (width - s, d), "left": lambda s, d: (d, s)}[edge]


def _box(x0, y0, x1, y1, z0, z1):
    from build123d import Align, Box, Pos
    xa, xb, ya, yb = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    return Pos(xa, ya, z0) * Box(xb - xa, yb - ya, z1 - z0, align=(Align.MIN, Align.MIN, Align.MIN))


def gable_tabs(width, pitch, thickness, tab_w=DEFAULTS["tab_w"]):
    """Where the roof-holding tabs sit on a gable: (slope length, how far up each slope the two tabs are centred)."""
    slope = (width / 2) / math.cos(math.radians(pitch))
    if slope < 3 * tab_w:
        raise ValueError("The gable is too small for roof tabs. Make the wall wider.")
    return slope, [0.3 * slope, 0.7 * slope]


def opening_cutter(kind, x, y, w, h, thickness):
    """The shape cut out of a wall for one opening. A door, half-door or arch starts at the floor; a window does not."""
    from build123d import Align, Cylinder, Pos
    if kind == "arch":                                       # a rectangle with a half-round top
        r = w / 2
        if h < r + 1:
            raise ValueError("An arch must be at least as tall as half its width.")
        return _box(x, y - 1 if y <= 0 else y, x + w, y + h - r, -1, thickness + 1) + \
            Pos(x + r, y + h - r, -1) * Cylinder(r, thickness + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return _box(x, y - 1 if y <= 0 else y, x + w, y + h, -1, thickness + 1)


def panel(width, height, thickness=4.0, clearance=DEFAULTS["clearance"], finger=DEFAULTS["finger"], plain=(), openings=(),
          gable=None, tab_w=DEFAULTS["tab_w"]):
    """A flat panel with the connector on its edges, lying on the bed with its outside face up.
    plain     edges to leave straight: any of top, right, bottom, left
    openings  cut-outs: (kind, x from the left, y from the bottom, width, height) with kind door, half_door, window or arch
    gable     a roof pitch in degrees: the top becomes a peak with tabs for two roof panels, instead of a connector edge
    Returns (solid, dims)."""
    from build123d import Plane, Polygon, Pos, extrude
    if thickness < 1.6:
        raise ValueError("Panels thinner than 1.6 mm are too flimsy for the connector.")
    if width < MIN_EDGE or height < MIN_EDGE:
        raise ValueError(f"A panel needs to be at least {MIN_EDGE:g} mm each way.")
    plain = set(plain) | ({"top"} if gable else set())
    body = _box(0, 0, width, height, 0, thickness)
    dims = {"width": width, "height": height, "thickness": thickness, "clearance": clearance, "edges": {}, "peak": height}
    for n, edge in enumerate(EDGES):
        length = width if edge in ("top", "bottom") else height
        place = _to_panel(edge, width, height)
        if edge in plain:
            dims["edges"][edge] = {"length": length, "plain": True}
            if EDGES[(n + 1) % 4] not in plain and not (gable and edge == "top"):
                # the corner at the end of every edge is left empty, straight edge or not, so that the fingers of the
                # edge after it always start in the same place (a gable keeps its corner: its slope sits on it)
                (x0, y0), (x1, y1) = place(length - thickness - clearance, -1.0), place(length + 1.0, thickness + clearance)
                body = body - _box(x0, y0, x1, y1, -1, thickness + 1)
            continue
        for s0, s1, depth in notches(length, thickness, clearance, finger):
            (x0, y0), (x1, y1) = place(s0, -1.0), place(min(s1, length + 1.0), depth)
            body = body - _box(x0, y0, x1, y1, -1, thickness + 1)
        pairs, w = layout(length, finger)
        dims["edges"][edge] = {"length": length, "plain": False, "fingers": pairs, "finger_w": round(w - clearance, 3)}
    if gable:
        if not 10 <= gable <= 60:
            raise ValueError("A roof pitch should be between 10 and 60 degrees.")
        rise = (width / 2) * math.tan(math.radians(gable))
        slope, at = gable_tabs(width, gable, thickness, tab_w)
        peak = extrude(Plane.XY * Polygon((0, height), (width, height), (width / 2, height + rise), align=None), amount=thickness)
        body = body + peak
        a = math.radians(gable)
        for side in (-1, 1):                                 # tabs standing square off each slope, to go through the roof panel
            eave = (0.0, height) if side < 0 else (width, height)
            along = (math.cos(a), math.sin(a)) if side < 0 else (-math.cos(a), math.sin(a))
            out = (-math.sin(a), math.cos(a)) if side < 0 else (math.sin(a), math.cos(a))
            for u in at:
                cx, cy = eave[0] + along[0] * u, eave[1] + along[1] * u
                corners = [(cx + along[0] * k * tab_w / 2 + out[0] * m, cy + along[1] * k * tab_w / 2 + out[1] * m)
                           for k, m in ((-1, -0.5), (1, -0.5), (1, thickness), (-1, thickness))]
                if side > 0:
                    corners.reverse()                        # keep the outline anticlockwise, so it is built upwards from the bed
                body = body + extrude(Plane.XY * Polygon(*corners, align=None), amount=thickness)
        dims.update(peak=height + rise, gable=gable, slope=slope, tabs=at, tab_w=tab_w)
    for kind, x, y, w, h in openings:
        if w < 6 or h < 6:
            raise ValueError("An opening needs to be at least 6 mm each way.")
        if x < thickness + 2 or x + w > width - thickness - 2:
            raise ValueError(f"The {kind.replace('_', ' ')} opening is too close to the side of the wall. Leave at least {thickness + 2:g} mm of wall each side.")
        if kind == "window" and y < thickness + 2:
            raise ValueError(f"A window needs at least {thickness + 2:g} mm of wall under it. For an opening that reaches the floor use a door.")
        if y + h > height - (0 if gable else thickness + 2):
            raise ValueError(f"The {kind.replace('_', ' ')} opening is too tall for the wall. Leave at least {thickness + 2:g} mm of wall above it.")
        body = body - opening_cutter(kind, x, 0.0 if kind != "window" else y, w, h + (y if kind != "window" else 0.0), thickness)
    solids = body.solids()
    if len(solids) != 1:
        raise ValueError("The openings cut the panel into separate pieces. Move them apart or make them smaller.")
    return body, dims


build = panel


def stood_front(solid, thickness):
    """A panel stood up as the front wall of a box: its outside face towards -Y, its bottom edge on the ground."""
    from build123d import Pos, Rot
    return Pos(0, thickness, 0) * (Rot(90, 0, 0) * solid)


def stood_right(solid, thickness, at_x):
    """A panel stood up as the right-hand wall of a box whose front wall is `at_x` wide: outside face towards +X."""
    from build123d import Pos, Rot
    return Pos(at_x - thickness, 0, 0) * (Rot(0, 0, 90) * (Rot(90, 0, 0) * solid))      # stood up, then turned a quarter round


def laid_floor(solid, thickness, depth):
    """A panel laid as the floor of a box `depth` deep: its outside face downwards."""
    from build123d import Pos, Rot
    return Pos(0, depth, thickness) * (Rot(180, 0, 0) * solid)


def self_test():
    """Build panels and push them together in the computer: two walls at a corner, and a wall on a floor."""
    wall, d = panel(64.0, 48.0)
    assert wall.is_valid and len(wall.solids()) == 1
    assert abs(wall.bounding_box().max.X - 64) < 1e-6 and abs(wall.bounding_box().max.Z - 4) < 1e-6 and abs(wall.bounding_box().min.Z) < 1e-6
    assert d["edges"]["top"]["fingers"] == 4 and d["edges"]["left"]["fingers"] == 3
    side, _ = panel(48.0, 48.0)                              # a different width, the same height: its edges must fit the wall's
    front = stood_front(wall, 4.0)
    right = stood_right(side, 4.0, 64.0)
    hit = front & right
    assert hit is None or hit.volume < 1e-6, "two walls overlap at the corner: the connector does not fit itself"
    air = front.distance_to(right)
    assert abs(air - d["clearance"]) < 0.02, f"air gap at the corner is {air:.3f} mm, expected {d['clearance']}"
    floor, _ = panel(64.0, 48.0)
    under = laid_floor(floor, 4.0, 48.0)
    for name, standing in (("front wall", front), ("side wall", right)):
        hit = standing & under
        assert hit is None or hit.volume < 1e-6, f"the {name} overlaps the floor"
        assert abs(standing.distance_to(under) - d["clearance"]) < 0.02, f"the {name} does not sit snugly on the floor"
    gabled, g = panel(64.0, 40.0, gable=35.0, openings=[("arch", 22.0, 0.0, 20.0, 30.0), ("window", 8.0, 14.0, 8.0, 10.0)])
    assert gabled.is_valid and len(gabled.solids()) == 1 and g["peak"] > 60 and len(g["tabs"]) == 2
    plain, p = panel(64.0, 48.0, plain=("top",))
    assert plain.volume > wall.volume and p["edges"]["top"]["plain"]
    for bad in ({"width": 10.0, "height": 48.0}, {"width": 64.0, "height": 48.0, "openings": [("window", 2.0, 20.0, 10.0, 10.0)]},
                {"width": 64.0, "height": 48.0, "thickness": 1.0}):
        try:
            panel(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} should have been refused")
    return f"64 x 48 mm wall: {d['edges']['top']['fingers']} fingers along the top, each {d['edges']['top']['finger_w']:g} mm wide; walls meet with {air:.2f} mm of air"
