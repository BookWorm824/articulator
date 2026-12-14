"""The maker library, Batch 3: boxes and storage (the plan: articulator-plan-makers.md).

Every template here is one you change: type the inside sizes, the number of compartments, the wall thickness, and a name.
Fits use your printer's calibrated push-fit gap; laser joints use your material thickness and kerf.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np

from . import makers, text2d
M = manifold3d.Manifold
from .makers import CS, CHECK, CHOICE, FONT, MM, SLOT, TEXT, F, Made, centred, extrude, only, rounded_rect, size_of, union

GROUP = "Boxes and storage"
ROUND = manifold3d.JoinType.Round
MITER = manifold3d.JoinType.Miter


def fit_gap(extra=0.1):
    """The gap between parts that slide or lift apart: your calibrated push-fit gap plus a little."""
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15)) + extra


def label(text, font, area, biggest):
    """Words fitted inside a flat area (a box front, a lid), no line taller than `biggest` mm."""
    from .gifts import fit_inside, line_count
    cs = makers.stacked(text, font, 20.0, 2.4) if str(text).strip() else CS()
    if cs.is_empty():
        return cs
    b = area.bounds()
    w, h = size_of(area)
    return fit_inside(cs, area, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, w, h), 1.5, biggest, line_count(text))


# ----------------------------------------------------------------------------
# Dividers you place: shared by the Storage tray and the Box with a hinged lid (Build list 57)
# ----------------------------------------------------------------------------
EVENLY = "evenly"


def divider_spots(text, count, span, thick, smallest=5.0):
    """Where the dividers go across an inside span, as the distance of each divider's middle from the inside wall (mm).
    `text` is "evenly" (or anything with no numbers in it): `count` compartments, all the same size. Otherwise it holds
    the positions, like "40, 85": those are used (in order, kept inside the box, and at least `smallest` mm of room
    between them). Returns (spots, warnings)."""
    import re
    said = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(text or ""))]
    lo, hi = smallest + thick / 2, span - smallest - thick / 2
    if hi < lo - 1e-9:
        return [], ([f"There's no room for dividers: the inside is only {span:g} mm."] if said or int(count) > 1 else [])
    warn = []
    if not said:
        n = max(1, int(count))
        most = max(1, int((span + thick) // (smallest + thick)))
        if n > most:
            warn.append(f"{n} compartments won't fit in {span:g} mm (each at least {smallest:g} mm), so there are {most} that way.")
            n = most
        cell = (span - (n - 1) * thick) / n
        return [round(i * (cell + thick) - thick / 2, 2) for i in range(1, n)], warn
    out = []
    for p in sorted(said):
        p = min(max(p, lo), hi)
        if out and p - out[-1] < smallest + thick - 0.15:      # (a little give, for positions written to 0.1 mm)
            if not warn:
                warn.append(f"Two dividers were closer than {smallest + thick:g} mm, so one was left out.")
            continue
        out.append(round(p, 2))
    return out, warn


def spots_text(spots):
    """Divider positions written for the settings box: "40, 85" (to the nearest half millimetre)."""
    return ", ".join(f"{round(p * 2) / 2:g}" for p in spots) if spots else EVENLY


def divider_fields(cols_label="Compartments across", rows_label="Compartments front to back", cols=3, rows=2, most=12):
    """The divider settings both tools share: how many compartments each way, and where the dividers go (typed, or set
    by dragging them on the model in the page, which writes the positions here)."""
    return [F("cols", cols_label, "number", cols, min=1, max=most, step=1),
            F("dividers_x", "Where the dividers go, left to right (mm from the inside left, or evenly)", "text", EVENLY),
            F("rows", rows_label, "number", rows, min=1, max=most, step=1),
            F("dividers_y", "Where the dividers go, front to back (mm from the inside front, or evenly)", "text", EVENLY)]


def cells_between(spots, span, thick):
    """The compartments' (start, end) along a span, between the walls and the dividers."""
    edges = [0.0] + [e for p in spots for e in (p - thick / 2, p + thick / 2)] + [span]
    return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]


def divider_handles(made, lines, output="3d"):
    """A small hint for the page, so it can draw a handle on each divider that you drag along the model. `lines` are
    in the template's own coordinates: [{"key": "dividers_x", "count_key": "cols", "axis": 0 (x) or 1 (y),
    "zero": where 0 mm is (the inside wall), "span", "thick", "smallest", "spots", "across": (from, to) along the other
    axis, "top": the dividers' top}]. "lo"/"hi" are the corners of everything shown, so the page can match the hint to
    the model wherever the model was moved to on the bed."""
    if output != "3d":
        return
    shown = [sol for _, sol, _ in (made.preview if made.preview is not None else made.solids) if not sol.is_empty()]
    if not shown:
        return
    lo = np.min([sol.bounding_box()[:3] for sol in shown], axis=0)
    hi = np.max([sol.bounding_box()[3:] for sol in shown], axis=0)
    r = lambda v: round(float(v), 3)                    # noqa: E731
    made.handles = {"what": "dividers", "say": "Drag the dividers on the model, or type where they go.",
                    "lo": [r(v) for v in lo], "hi": [r(v) for v in hi],
                    "lines": [{"key": ln["key"], "count_key": ln["count_key"], "axis": int(ln["axis"]), "zero": r(ln["zero"]),
                               "span": r(ln["span"]), "thick": r(ln["thick"]), "smallest": r(ln["smallest"]),
                               "spots": [r(p) for p in ln["spots"]], "across": [r(ln["across"][0]), r(ln["across"][1])],
                               "top": r(ln["top"])} for ln in lines]}


# ----------------------------------------------------------------------------
# Finger-joint box (laser): panels that slot together at every edge
# ----------------------------------------------------------------------------
def odd_count(span, finger):
    n = max(3, int(round(span / max(finger, 1.0))))
    return n if n % 2 else n + 1


def panel(A, B, t, finger, edges):
    """One flat panel A x B mm (x along A, y along B). `edges` gives, for bottom, right, top and left in turn, either None
    (a plain edge) or True / False: the panel keeps the even-numbered fingers (True) or the odd ones (False) along that
    joint. Where two joints meet, the corner square belongs to the panel that keeps it ("keep_corners")."""
    out = CS.square((A, B))
    bottom, right, top, left = edges["sides"]
    keep_corners = edges.get("keep_corners", False)
    # each edge: where it runs, which way is inwards, and whether a joint is at each end
    specs = [(bottom, (0, 0), (1, 0), (0, 1), A, left, right),
             (right, (A, 0), (0, 1), (-1, 0), B, bottom, top),
             (top, (A, B), (-1, 0), (0, -1), A, right, left),
             (left, (0, B), (0, -1), (1, 0), B, top, bottom)]
    for own_even, start, along, inward, length, before, after in specs:
        if own_even is None:
            continue
        s0 = t if before is not None else 0.0                 # a joint along the next edge takes the corner square
        s1 = length - (t if after is not None else 0.0)
        span = s1 - s0
        n = odd_count(span, finger)
        seg = span / n
        for k in range(n):
            if (k % 2 == 0) == own_even:
                continue
            a = s0 + k * seg
            p0 = np.array(start) + np.array(along) * a
            p1 = p0 + np.array(along) * seg + np.array(inward) * t
            lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
            out = out - CS.square((hi[0] - lo[0] + 2e-3, hi[1] - lo[1] + 2e-3)).translate((lo[0] - 1e-3, lo[1] - 1e-3))
    if not keep_corners:
        for (cx, cy), (e1, e2) in (((0, 0), (left, bottom)), ((A - t, 0), (bottom, right)), ((A - t, B - t), (right, top)), ((0, B - t), (top, left))):
            if e1 is not None and e2 is not None:
                out = out - CS.square((t + 2e-3, t + 2e-3)).translate((cx - 1e-3, cy - 1e-3))
    return out


def finger_box(s, output):
    made = Made()
    t, kerf, f = s["material"], s["kerf"], s["finger"]
    W, D, H = s["inside_w"] + 2 * t, s["inside_d"] + 2 * t, s["height"] + (t if s["lid"] else 0.0) + t
    lid = bool(s["lid"])
    top_edge = True if lid else None
    panels = {
        "bottom": panel(W, D, t, f, {"sides": (False, False, False, False)}),
        "front": panel(W, H, t, f, {"sides": (True, True, top_edge, True), "keep_corners": True}),
        "back": panel(W, H, t, f, {"sides": (True, True, top_edge, True), "keep_corners": True}),
        "left": panel(D, H, t, f, {"sides": (True, False, top_edge, False)}),
        "right": panel(D, H, t, f, {"sides": (True, False, top_edge, False)}),
    }
    if lid:
        panels["lid"] = panel(W, D, t, f, {"sides": (False, False, False, False)})
    # dividers: slot into the bottom and the front and back walls
    n_div = int(s["dividers"])
    dividers = []
    if n_div:
        inner_w = W - 2 * t
        tab = min(f, (D - 2 * t) / 4)
        for i in range(1, n_div + 1):
            x = t + inner_w * i / (n_div + 1)
            dl, dh = D - 2 * t, H - t - (t if lid else 0.0) - 1.0
            div = CS.square((dl, dh))
            for yy in (dl * 0.25, dl * 0.75):                 # two tabs into the bottom
                div = union(div, CS.square((tab, t)).translate((yy - tab / 2, -t)))
            for xx in (-t, dl):                               # a tab into the front and back walls, half way up
                div = union(div, CS.square((t, tab)).translate((xx, dh / 2 - tab / 2)))
            dividers.append(div)
            for yy in (dl * 0.25, dl * 0.75):
                panels["bottom"] = panels["bottom"] - CS.square((t, tab)).translate((x - t / 2, t + yy - tab / 2))
            for name in ("front", "back"):
                px = x if name == "front" else W - x
                panels[name] = panels[name] - CS.square((t, tab)).translate((px - t / 2, t + dh / 2 - tab / 2))
    words = CS()
    if s["text"].strip():
        face = CS.square((W - 4 * t, H - 4 * t)).translate((2 * t, 2 * t))
        words = label(s["text"], s["font"], face, s["letter_mm"])
    order = ["bottom", "front", "back", "left", "right"] + (["lid"] if lid else [])
    x = 0.0
    gap = 4.0
    row_y = 0.0
    for name in order:
        pc = panels[name].offset(kerf / 2, MITER) if kerf else panels[name]
        w, h = size_of(panels[name])
        made.cut(pc.translate((x, row_y)))
        if name == "front" and not words.is_empty():
            made.cut(words.translate((x, row_y)), "engrave")
        x += w + gap
    for i, div in enumerate(dividers):
        pc = div.offset(kerf / 2, MITER) if kerf else div
        b = pc.bounds()
        made.cut(pc.translate((x - b[0], row_y - b[1])))
        x += size_of(pc)[0] + gap
    made.notes.append(f"Box {s['inside_w']:g} x {s['inside_d']:g} mm inside, {s['height']:g} mm tall, from {t:g} mm material"
                      + (f", with {n_div} divider{'s' if n_div != 1 else ''}" if n_div else "") + (", and a lid" if lid else "") + ".")
    made.notes.append(f"The fingers are grown by half your {kerf:g} mm kerf so they fit snugly. Cut a corner first to test the fit; "
                      "if it's too tight, lower the kerf, too loose, raise it.")
    return made


# ----------------------------------------------------------------------------
# 3D-printed box with a lid (lift-off or sliding), in a shape
# ----------------------------------------------------------------------------
BOX_SHAPES = {"rounded": "Rounded rectangle", "rectangle": "Rectangle", "circle": "Circle", "hexagon": "Hexagon", "heart": "Heart", "star": "Star"}


def box_outline(kind, w, d, r):
    if kind == "rectangle":
        return CS.square((w, d), True)
    if kind == "circle":
        return makers.oval(w, d)
    if kind == "hexagon":
        hexa = centred(CS.circle(1.0, 6).rotate(30))
        bw, bh = size_of(hexa)
        return hexa.scale((w / bw, d / bh))
    if kind == "heart":
        return makers.heart(w, d)
    if kind == "star":
        return makers.star(w, d, 5, 0.55).offset(-2, ROUND).offset(2, ROUND, circular_segments=32)
    return rounded_rect(w, d, min(r, w / 2 - 0.1, d / 2 - 0.1))


def lidded_box(s, output):
    made = Made()
    wall, floor = s["wall"], s["floor"]
    kind = s["shape"]
    W, D, H = s["inside_w"] + 2 * wall, s["inside_d"] + 2 * wall, s["height"]
    outer = box_outline(kind, W, D, s["corner"])
    inner = outer.offset(-wall, ROUND)
    if inner.is_empty():
        made.warnings.append("The walls are too thick for a box this small.")
        return made
    gap = fit_gap(0.1)
    lid_t, lip = s["lid_t"], s["lip_h"]
    style = s["lid"] if kind in ("rectangle", "rounded") or s["lid"] == "pivot" else "lift"
    if s["lid"] == "slide" and style != "slide":
        made.notes.append("A sliding lid needs a rectangular box, so this one has a lift-off lid.")
    body = extrude(outer, H) - extrude(inner, H, floor)
    if style != "slide":                                          # (a sliding lid needs the rim's square edges)
        body = makers.round_top(body, outer - inner, H, min(0.8, wall * 0.35))
    dx = W + 10
    words = label(s["text"], s["font"], inner.offset(-2, ROUND), s["letter_mm"]) if s["text"].strip() else CS()
    if style == "pivot":
        return pivot_lid(made, s, outer, inner, body, H, dx, words)
    if style == "lift":
        # the lid prints top-down: its top face is on the bed, the lip that drops inside the box points up
        plate = extrude(outer, lid_t)
        ring = inner.offset(-gap, ROUND) - inner.offset(-gap - max(1.2, wall * 0.8), ROUND)
        lid = plate + extrude(ring, lip, lid_t)
        made.add(s["box_slot"], body, "box")
        if not words.is_empty():                              # the name sits flush in the lid's top, in its own colour
            mirrored = words.mirror((1, 0))
            lid = lid - extrude(mirrored, 0.6 + 0.01, -0.01)
            made.add(s["lid_slot"], lid.translate((dx, 0, 0)), "lid")
            made.add(s["text_slot"], extrude(mirrored, 0.6).translate((dx, 0, 0)), "name")
            # the 3D view shows the lid turned over, the way it's used, so the name reads; the files keep it as it prints
            used = lambda sol: sol.rotate((0, 180, 0)).translate((dx, 0, lid_t + lip))     # noqa: E731
            made.preview = [(s["box_slot"], body, "box"), (s["lid_slot"], used(lid), "lid"),
                            (s["text_slot"], used(extrude(mirrored, 0.6)), "name")]
        else:
            made.add(s["lid_slot"], lid.translate((dx, 0, 0)), "lid")
        made.notes.append(f"The lid prints upside down (its lip pointing up) and drops into the box with a {gap:.2f} mm gap all round. "
                          "The name is in the lid's top face, in its own colour.")
    else:
        # grooves near the top of the two long walls and the back wall; the front wall is cut down so the lid slides in
        groove = min(1.2, wall * 0.5)
        gz = H - lid_t - 1.2
        slide_cs = CS.square((s["inside_w"] + 2 * groove, D)).translate((-(s["inside_w"] + 2 * groove) / 2, -D / 2 + wall - groove))
        body = body - extrude(slide_cs, lid_t + 2 * gap, gz)
        front = CS.square((s["inside_w"], wall + 1)).translate((-s["inside_w"] / 2, D / 2 - wall - 0.5))
        body = body - extrude(front, H - gz + 1, gz)
        lid_w = s["inside_w"] + 2 * groove - 2 * gap
        lid_d = D - wall + groove - gap
        lid_cs = CS.square((lid_w, lid_d)).translate((-lid_w / 2, -D / 2 + wall - groove + gap))
        grip = CS.circle(6, 48).translate((0, lid_cs.bounds()[3] - 2))
        lid = extrude(lid_cs, lid_t) - extrude(grip, 0.8, lid_t - 0.8)
        made.add(s["box_slot"], body, "box")
        made.add(s["lid_slot"], lid.translate((dx, 0, 0)), "lid")
        if not words.is_empty():
            made.add(s["text_slot"], extrude(words, 0.8, lid_t).translate((dx, 0, 0)), "name")
        made.notes.append(f"The lid slides in from the front along grooves in the walls, with a {gap:.2f} mm gap.")
    return made


PIN_R = 2.0           # the swivel pin: 4 mm, the same whatever size the box


def pivot_spot(inner):
    """Where the lid swivels: in the back left corner, just inside the wall."""
    pts = [p for poly in inner.offset(-3.0, ROUND).to_polygons() for p in poly]
    return max(pts, key=lambda p: -p[0] + p[1])


def pivot_lid(made, s, outer, inner, body, H, dx, words):
    """A flat lid that swings sideways round a pin in one corner, to open."""
    from .fidgets import moving_gap
    fit = fit_gap(0.0)
    g = moving_gap()
    lid_t = max(s["lid_t"], 2.4)
    px, py = pivot_spot(inner)
    words = words - CS.circle(PIN_R + 5.0, 48).translate((px, py)) if not words.is_empty() else words
    boss = CS.circle(5.0, 48).translate((px, py)) ^ outer
    depth = min(10.0, H - s["floor"] - 1.0)
    body = body + extrude(boss, H) - M.cylinder(depth + 1, PIN_R + fit, PIN_R + fit, 32).translate((px, py, H - depth))
    # a little tab opposite the pin to push it open with a thumb
    far = max((p for poly in outer.to_polygons() for p in poly), key=lambda p: (p[0] - px) ** 2 + (p[1] - py) ** 2)
    lid_cs = union(outer, CS.circle(6.0, 48).translate(far))
    lid = makers.soft_extrude(lid_cs, lid_t, 0.0, makers.soft_under(lid_cs, words, soft=0.8)) - M.cylinder(lid_t + 2, PIN_R + g, PIN_R + g, 32).translate((px, py, -1))
    if not words.is_empty():
        lid = lid - extrude(words, 0.6 + 0.01, lid_t - 0.6)
    pin_len = lid_t + depth - 0.5
    pin = M.cylinder(1.6, PIN_R + 2.2, PIN_R + 2.2, 32) + M.cylinder(pin_len - 0.6, PIN_R, PIN_R, 32).translate((0, 0, 1.6)) +         M.cylinder(0.6, PIN_R, PIN_R - 0.5, 32).translate((0, 0, 1.6 + pin_len - 0.6))
    made.add(s["box_slot"], body, "box")
    made.add(s["lid_slot"], lid.translate((dx, 0, 0)), "lid")
    if not words.is_empty():
        made.add(s["text_slot"], extrude(words, 0.6, lid_t - 0.6).translate((dx, 0, 0)), "name")
    lb = lid_cs.bounds()
    made.add(s["lid_slot"], pin.translate((dx + lb[2] + 10, 0, 0)), "pin")
    made.notes.append(f"The lid swings sideways round a pin in the back corner: put the lid on, push the pin through its hole into the box "
                      f"(a snug {fit:.2f} mm push fit), and push the little tab to open it. The lid turns on the pin with a {g:.2f} mm gap.")
    return made


# ----------------------------------------------------------------------------
# Storage tray: a grid of compartments
# ----------------------------------------------------------------------------
def tray(s, output):
    made = Made()
    cols, rows = int(s["cols"]), int(s["rows"])
    W, D, H = s["width"], s["depth"], s["height"]
    if output == "laser":
        laser = makers.clean_settings("finger_box", {"inside_w": W, "inside_d": D, "height": H, "dividers": cols - 1, "lid": False,
                                                    "text": s["text"], "font": s["font"], "material": s["material"], "kerf": s["kerf"]})
        return finger_box(laser, "laser")
    wall, floor, div = s["wall"], s["floor"], s["divider"]
    outer = rounded_rect(W, D, s["corner"])
    span_x, span_y = W - 2 * wall, D - 2 * wall
    if min(span_x, span_y) < 5:
        made.warnings.append("The compartments would be smaller than 5 mm. Make the tray bigger.")
        return made
    xs, wx = divider_spots(s["dividers_x"], cols, span_x, div)
    ys, wy = divider_spots(s["dividers_y"], rows, span_y, div)
    made.warnings += wx + wy
    cx, cy = cells_between(xs, span_x, div), cells_between(ys, span_y, div)
    cell_w, cell_d = min(b - a for a, b in cx), min(b - a for a, b in cy)
    r = min(s["inner_r"], cell_w / 2 - 0.1, cell_d / 2 - 0.1)
    cells = []
    for a, b in cx:
        for c, d in cy:
            cells.append(rounded_rect(b - a, d - c, r).translate((-W / 2 + wall + (a + b) / 2, -D / 2 + wall + (c + d) / 2)))
    body = extrude(outer, H) - extrude(union(*cells), H, floor)
    low = H * s["div_h"] / 100
    if low < H - 0.01:                                        # lower dividers: cut the tops of the walls between cells down
        inside = outer.offset(-wall, ROUND)
        body = body - extrude(inside, H - low + 1, low)
        body = makers.round_top(body, outer - inside, H, min(0.8, wall * 0.35))
    else:
        body = makers.round_top(body, outer - union(*cells), H, min(0.8, wall * 0.35))
    made.add(s["slot"], body, "tray")
    if s["text"].strip():
        words = label(s["text"], s["font"], CS.square((W * 0.8, H * 0.6), True), min(s["letter_mm"], H * 0.5))
        if not words.is_empty():
            # raised on the front face: drawn flat, then stood up on the front of the tray
            raised = extrude(words, 0.8).rotate((90, 0, 0)).translate((0, -D / 2, H / 2))
            made.add(s["text_slot"], raised, "name")
    made.notes.append(compartment_words(cx, cy))
    top = min(low, H)
    divider_handles(made, [
        {"key": "dividers_x", "count_key": "cols", "axis": 0, "zero": -W / 2 + wall, "span": span_x, "thick": div, "smallest": 5.0,
         "spots": xs, "across": (-D / 2 + wall, D / 2 - wall), "top": top},
        {"key": "dividers_y", "count_key": "rows", "axis": 1, "zero": -D / 2 + wall, "span": span_y, "thick": div, "smallest": 5.0,
         "spots": ys, "across": (-W / 2 + wall, W / 2 - wall), "top": top}])
    return made


def compartment_words(cx, cy):
    """"6 compartments, each 45 x 47 mm inside." (or from the smallest to the biggest, when they differ)."""
    n = len(cx) * len(cy)
    ws, ds = [b - a for a, b in cx], [b - a for a, b in cy]
    if max(ws) - min(ws) < 0.5 and max(ds) - min(ds) < 0.5:
        return f"{n} compartment{'s' if n != 1 else ''}, each {ws[0]:.0f} x {ds[0]:.0f} mm inside."
    return f"{n} compartments, from {min(ws):.0f} x {min(ds):.0f} mm to {max(ws):.0f} x {max(ds):.0f} mm inside."


# ----------------------------------------------------------------------------
# Display riser: steps to stand things on (figures, candles, sale items)
# ----------------------------------------------------------------------------
def riser(s, output):
    made = Made()
    n, sd, sh, w = int(s["steps"]), s["step_d"], s["step_h"], s["width"]
    profile = union(*[CS.square((sd * (n - i), sh)).translate((0, sh * i)) for i in range(n)])     # the side view, steps going up to the back
    if output == "3d":
        # printed standing up as it's used; hollow underneath (open at the bottom) so it's quick to print
        wall = s["wall"]
        inner = profile.offset(-wall, MITER)
        if not inner.is_empty():
            inner = union(inner, CS.square((size_of(inner)[0], wall + 1)).translate((inner.bounds()[0], -1)))
        solid = extrude(profile, w)
        if s["hollow"] and not inner.is_empty():
            solid = solid - extrude(makers.printable_hollow(inner), w - 2 * wall, wall)
        solid = solid.rotate((90, 0, 0)).rotate((0, 0, -90))       # steps facing the front, rising to the back, width side to side
        b = solid.bounding_box()
        solid = solid.translate((-b[0], -b[1], -b[2]))
        made.add(s["slot"], solid, "riser")
        made.notes.append("It prints standing up, the way it's used." + (" It's hollow underneath, open at the bottom; the step tops "
                          "bridge over the hollow." if s["hollow"] else ""))
    else:
        t = s["material"]
        side = profile
        slots = []
        for i in range(n):                                  # each step board sits in slots in the two sides
            y = sh * (i + 1) - t
            for x in (sd * (n - i - 1) + sd * 0.25, sd * (n - i - 1) + sd * 0.65):
                slots.append(CS.square((sd * 0.15, t)).translate((x, y)))
        side = side - union(*slots)
        made.cut(side)
        made.cut(side.translate((sd * n + 6, 0)))
        boards_y = -10.0
        for i in range(n):
            board = CS.square((w, sd))
            for x in (sd * 0.25, sd * 0.65):
                board = union(board, CS.square((t, sd * 0.15)).translate((-t, x)), CS.square((t, sd * 0.15)).translate((w, x)))
            made.cut(board.translate((t, boards_y - (sd + 6) * (i + 1))))
        made.notes.append(f"Two sides and {n} step boards; each board's tabs push into the slots in the sides.")
    return made


# ----------------------------------------------------------------------------
# Sign stand: a base with a slot a sign, a card or a tile stands in
# ----------------------------------------------------------------------------
def sign_stand(s, output):
    made = Made()
    L, sign_t, lean = s["length"], s["sign_t"], s["lean"]
    gap = fit_gap(0.05)
    slot_w = sign_t + 2 * gap
    depth, height = max(slot_w + 16, s["depth"]), s["height"]
    if output == "3d":
        base = rounded_rect(L, depth, 4)
        body = makers.soft_extrude(base, height, 0.0, 1.0)
        floor = min(3.0, height * 0.3)                       # the slot stops this far above the bed
        cut = manifold3d.Manifold.cube((L + 2, slot_w, height * 3), True).rotate((-lean, 0, 0)).translate((0, 0, floor + height * 1.5))
        body = body - cut
        made.add(s["slot"], body, "stand")
        # the 3D view shows a sign in the slot, to show how it's used (the files hold just the stand)
        sign_h = max(60.0, L * 0.6)
        sign = manifold3d.Manifold.cube((L - 4, sign_t, sign_h), True).translate((0, 0, sign_h / 2)).rotate((-lean, 0, 0)).translate((0, 0, floor))
        made.preview = [(s["slot"], body, "stand"), (8, sign, "your sign (not printed)")]
        made.notes.append(f"The slot is {slot_w:.2f} mm wide for a {sign_t:g} mm sign (your push-fit gap on each side), leaning back {lean:g} degrees. "
                          "The 3D view shows a sign in it; only the stand is printed.")
    else:
        t = s["material"]
        foot = rounded_rect(L, height * 2, 4)
        slot = CS.square((t + 0.1, height)).translate((-(t + 0.1) / 2, 0))
        made.cut(foot - slot.translate((-L * 0.3, 0)) - slot.translate((L * 0.3, 0)))
        made.notes.append("Cut two of these feet and push them onto the bottom of your sign, which needs two matching slots cut up from its bottom edge.")
    return made


# ----------------------------------------------------------------------------
# Organiser: a row of compartments of the sizes you choose, with a name; drain holes for the bathroom
# ----------------------------------------------------------------------------
def organiser(s, output):
    made = Made()
    try:
        parts = [float(x) for x in str(s["sizes"]).replace("%", "").replace(";", ",").split(",") if x.strip()]
    except ValueError:
        parts = []
    parts = [x for x in parts if x > 0][:12] or [1, 1, 1]
    D, H, wall, floor = s["depth"], s["height"], s["wall"], s["floor"]
    total = sum(parts)
    W = s["width"]
    inner_w = W - 2 * wall - (len(parts) - 1) * wall
    outer = rounded_rect(W, D, s["corner"])
    body = makers.round_top(extrude(outer, H), outer, H, min(0.8, wall * 0.35))
    x = -W / 2 + wall
    holes = []
    for i, part in enumerate(parts):
        cw = inner_w * part / total
        cell = rounded_rect(cw, D - 2 * wall, min(4, cw / 2 - 0.1))
        body = body - extrude(cell.translate((x + cw / 2, 0)), H, floor)
        if s["drain"]:
            for j in range(max(1, int(cw // 14))):
                for k in range(max(1, int((D - 2 * wall) // 14))):
                    hx = x + cw * (j + 0.5) / max(1, int(cw // 14))
                    hy = -(D - 2 * wall) / 2 + (D - 2 * wall) * (k + 0.5) / max(1, int((D - 2 * wall) // 14))
                    holes.append(CS.circle(2.5, 32).translate((hx, hy)))
        x += cw + wall
    if holes:
        body = body - extrude(union(*holes), floor + 2, -1)
    if s["front"] < 100:                                    # a lower front so things are easy to grab
        low = H * s["front"] / 100
        body = body - extrude(CS.square((W - 2 * wall, wall + 2)).translate((-(W - 2 * wall) / 2, -D / 2 - 1)), H, low)
    made.add(s["slot"], body, "organiser")
    if s["text"].strip():
        words = label(s["text"], s["font"], CS.square((W * 0.8, H * 0.5), True), min(s["letter_mm"], H * 0.45))
        if not words.is_empty():
            z = (H * s["front"] / 100) / 2 if s["front"] < 100 else H / 2
            made.add(s["text_slot"], extrude(words, 0.8).rotate((90, 0, 0)).translate((0, -D / 2, z)), "name")
    made.notes.append(f"{len(parts)} compartments" + (", with drain holes in the floor" if s["drain"] else "") + ".")
    return made


# ----------------------------------------------------------------------------
# Drawer cabinet: drawers that slide into a case (the case prints lying on its back, so nothing needs supports)
# ----------------------------------------------------------------------------
def drawers(s, output):
    made = Made()
    n, W, D, H = int(s["drawers"]), s["width"], s["depth"], s["height"]
    wall = s["wall"]
    gap = fit_gap(0.15)
    open_h = (H - wall * (n + 1)) / n
    if open_h < 10:
        made.warnings.append("The drawers would be shallower than 10 mm. Use fewer drawers or a taller case.")
        return made
    # the case, upright: x across, y from the front (0) to the back, z up
    case = M.cube((W, D, H))
    for i in range(n):
        z0 = wall + i * (open_h + wall)
        case = case - M.cube((W - 2 * wall, D - wall + 1, open_h)).translate((wall, -1, z0))
    # each drawer in its own place in the case: a box a gap smaller than its opening, a front plate and a pull
    dw, dh, dd, dwall = W - 2 * wall - 2 * gap, open_h - 2 * gap, D - wall - 1.0, s["drawer_wall"]
    front_t = 2.0
    names = [ln.strip() for ln in str(s["text"]).replace("\r", "").split("\n") if ln.strip()]
    pieces = []                                            # [(drawer body, label or None)] in drawer coordinates, front plate at y < 0
    for i in range(n):
        body = makers.round_top_auto(M.cube((dw, dd, dh)) - M.cube((dw - 2 * dwall, dd - 2 * dwall, dh)).translate((dwall, dwall, dwall)), min(0.6, dwall * 0.35))
        # the front covers the edges of its opening (and stops it going in too far). Its bottom is level with the drawer's
        # floor, so the drawer stands flat on the printer's bed; it reaches up over the shelf above instead, 0.6 mm short
        # of the next front.
        pw, ph = W - 1.0, open_h + wall - 0.6
        body = body + M.cube((pw, front_t, ph)).translate(((dw - pw) / 2, -front_t, 0.0))
        if s["pull"] == "knob":
            # a teardrop knob: round on top, coming to a 45 degree point underneath, so it prints sticking out sideways
            drop = CS.batch_hull([CS.circle(4.5, 48), CS.square((0.4, 0.4), True).translate((0, -4.5 * 2 ** 0.5 + 0.2))])
            body = body + drop.extrude(6.0).rotate((90, 0, 0)).translate((dw / 2, -front_t, dh / 2))
        else:                                                # a finger scoop cut into the top of the front
            body = body - M.cube((dw * 0.3, front_t + 4, ph - dh + 7.0)).translate((dw * 0.35, -front_t - 2, dh - 5.0))
        words = None
        top_down = n - 1 - i                                  # drawer 1 is the bottom one; the labels are typed top to bottom
        if top_down < len(names):
            zc = dh * 0.78 if s["pull"] == "knob" else dh * 0.45
            room = CS.square((dw * 0.7, min(dh * 0.38, 16)), True)
            cs = label(names[top_down], s["font"], room, min(s["letter_mm"], dh * 0.32))
            if not cs.is_empty():
                standing = extrude(cs, 0.8).rotate((90, 0, 0))        # the words stand on the front, 0.2 mm sunk into it
                wb = standing.bounding_box()
                words = standing.translate((dw / 2 - (wb[0] + wb[3]) / 2, -front_t + 0.2 - wb[4], zc - (wb[2] + wb[5]) / 2))
        pieces.append((body, words))
    # what you see: the cabinet with its drawers in
    made.add(s["case_slot"], case, "case")
    for i, (body, words) in enumerate(pieces):
        place = (wall + gap, front_t * 0 + 0.0, wall + i * (open_h + wall) + gap)
        made.add(s["drawer_slot"], body.translate(place), f"drawer {i + 1}")
        if words is not None:
            made.add(s["text_slot"], words.translate(place), f"label {i + 1}")
    # what you print: the case on its back (openings up, so its shelves need no supports), and the drawers in rows
    case_print = case.rotate((-90, 0, 0)).translate((0, 0, D))
    cb = case_print.bounding_box()
    case_print = case_print.translate((-(cb[0] + cb[3]) / 2, -(cb[1] + cb[4]) / 2, -cb[2]))
    bed = s.get("_bed") or (256.0, 256.0, 256.0)
    sample = pieces[0][0].bounding_box()
    pdw, pdd = sample[3] - sample[0], sample[4] - sample[1]
    per_row = max(1, int((bed[0] - 10 + 6) // (pdw + 6)))
    rows_fit = max(1, int((bed[1] - 10 + 6) // (pdd + 6)))
    per_plate = per_row * rows_fit
    plates = [{"id": "case", "title": "Case", "objects": [{"name": "Case", "parts": [(s["case_slot"], case_print, "case")]}]}]
    for start in range(0, n, per_plate):
        chunk = list(enumerate(pieces))[start:start + per_plate]
        rows = (len(chunk) + per_row - 1) // per_row
        cols = min(per_row, len(chunk))
        all_w, all_d = cols * (pdw + 6) - 6, rows * (pdd + 6) - 6
        objects = []
        for k, (i, (body, words)) in enumerate(chunk):
            col, row = k % per_row, k // per_row
            bb = body.bounding_box()
            move = (col * (pdw + 6) - bb[0] - all_w / 2, row * (pdd + 6) - bb[1] - all_d / 2, -bb[2])
            parts = [(s["drawer_slot"], body.translate(move), f"drawer {i + 1}")]
            if words is not None:
                parts.append((s["text_slot"], words.translate(move), f"label {i + 1}"))
            objects.append({"name": f"Drawer {i + 1}", "parts": parts})
        many = n > per_plate
        title = "Drawers" if not many else f"Drawers {chunk[0][0] + 1} to {chunk[-1][0] + 1}" if len(chunk) > 1 else f"Drawer {chunk[0][0] + 1}"
        plates.append({"id": "drawers" if not many else f"drawers_{start // per_plate + 1}", "title": title, "objects": objects})
    made.plates = plates
    made.notes.append(f"{n} drawers. The case prints lying on its back (openings up) so its shelves need no supports; "
                      f"each drawer is {gap:.2f} mm smaller all round than its opening so it slides easily. "
                      "Print the case and the drawers from their own files.")
    return made


def drawers_with_bed(s, output, folder=None, bed=None):
    return drawers({**s, "_bed": bed}, output)


# ----------------------------------------------------------------------------
# Pegboard: bins and hooks for standard pegboard (holes 1 inch apart)
# ----------------------------------------------------------------------------
def _teardrop_y(d, length):
    """A rod along y (from y = 0 to `length`), round on top and coming to a 45 degree point underneath, so a peg sticking out
    of an upright back prints with nothing hanging in the air."""
    r = d / 2
    cs = union(makers.circle(d), makers.poly([(-r * 0.7071, r * 0.7071), (0.0, r * 1.6), (r * 0.7071, r * 0.7071)]))   # (a touch steeper than 45)
    return cs.extrude(length).rotate((-90, 0, 0))     # (a peg sticking out: the 45 degree point ends up underneath)


def peg(length, d, up):
    """A pegboard hook peg: a round stub with a pointed underside (prints sideways without supports) that turns up behind the
    board, with a 45 degree fillet in the bend (where pegs snap)."""
    stub = _teardrop_y(d, length)
    hook = M.cylinder(up, d / 2, d / 2, 32).translate((0, length - d / 2, 0))
    fillet = M.hull(M.batch_boolean([M.cylinder(0.01, d / 2, d / 2, 24).translate((0, length - d * 1.5, 0)),
                                     M.cylinder(0.01, d / 2, d / 2, 24).translate((0, length - d / 2, d))], manifold3d.OpType.Add))
    return stub + hook + fillet


def pegboard(s, output):
    made = Made()
    pitch, hole, board_t = s["pitch"], s["hole"], s["board_t"]
    d = hole - 0.6
    if s["item"] == "bin":
        from . import hanging
        W, D, H, wall = s["width"], s["depth"], s["height"], s["wall"]
        body, low = hanging.bin_body(W, D, H, wall, 8.0, s["front"], 25.0)
        back_t = 4.0
        plate_h = H + pitch * 0.6
        y_b = D / 2 - wall
        back = makers.extrude(makers.rounded_rect(W, back_t, 1.5), plate_h).translate((0, y_b + back_t / 2, 0))
        back = makers.round_top(back, makers.rounded_rect(W, back_t, 1.5).translate((0, y_b + back_t / 2)), plate_h, 1.2)
        thing = body + back
        cols = max(1, int((W - 6) // pitch) + 1) if W >= pitch else 1
        cols = min(cols, 3)
        span = (cols - 1) * pitch
        top = plate_h - d
        y_r = y_b + back_t
        pins = top - pitch >= d                         # straight pins in the row of holes below, so it can't tip forward
        for k in range(cols):
            x = -span / 2 + k * pitch
            thing = thing + peg(board_t + d + 1, d, d * 1.8).translate((x, y_r - 0.5, top))
            if pins:
                thing = thing + _teardrop_y(d, min(board_t * 0.8, 3.5) + 0.5).translate((x, y_r - 0.5, top - pitch))
        made.add(s["slot"], thing, "pegboard bin")
        if low > 14:
            made.add(s.get("tab_slot", 3), hanging.label_tab(W, D, low - 4.0, height=min(12.0, low * 0.3)), "label tab")
        made.view = 0.45
        made.notes.append(f"Hooks fit holes {hole:g} mm wide, {pitch:g} mm apart, in a board up to {board_t:g} mm thick"
                          + (", and the pins in the row below stop it tipping forward" if pins else "") +
                          ". It prints standing up as it hangs; the pegs' pointed undersides need no supports.")
    else:
        L = s["hook_len"]
        plate = M.cube((d * 2.2, 4.0, pitch + d * 2)).translate((-d * 1.1, 0, 0))
        arm = M.cube((d, L, d)).translate((-d / 2, -L, 0))
        tip = M.cube((d, d, d * 2.2)).translate((-d / 2, -L, 0))
        thing = plate + arm + tip + peg(board_t + d + 1, d, d * 1.8).translate((0, 4.0, pitch + d)) + \
            _teardrop_y(d, board_t * 0.8).translate((0, 4.0, d))
        made.add(s["slot"], thing.translate((0, 0, 0)), "pegboard hook")
        made.notes.append(f"A {L:g} mm hook. The top peg hooks into one hole and the lower pin sits in the hole {pitch:g} mm below.")
    return made


# ----------------------------------------------------------------------------
# Stackable bin: bins that stack on each other, with an open scoop front
# ----------------------------------------------------------------------------
def stack_bin(s, output):
    made = Made()
    W, D, H, wall, floor = s["width"], s["depth"], s["height"], s["wall"], s["floor"]
    gap = fit_gap(0.15)
    r = s["corner"]
    outer = rounded_rect(W, D, r)
    inner = outer.offset(-wall, ROUND)
    # a foot underneath, smaller than the bin's opening by the gap, so the bin above sits down into the one below
    foot_h = min(4.0, H * 0.15)
    foot = inner.offset(-gap, ROUND)
    body = extrude(outer, H - foot_h, foot_h) + extrude(foot, foot_h + 0.01)
    body = body - extrude(inner, H - foot_h + 1, foot_h) - extrude(foot.offset(-wall, ROUND), foot_h - floor + 0.02, floor)
    body = makers.round_top(body, outer - inner, H, min(0.8, wall * 0.35))
    # the open scoop front: the front wall cut down in a smooth curve
    scoop_h = H * s["scoop"] / 100
    if scoop_h > 0:
        cut = union(CS.square((W - 2 * r, scoop_h)).translate((-(W - 2 * r) / 2, H - scoop_h)),
                    CS.circle(scoop_h, 64).scale(((W - 2 * r) / 2 / scoop_h, 1)).translate((0, H)))
        cut = cut ^ CS.square((W, H)).translate((-W / 2, 0))
        body = body - extrude(cut, wall + 2).rotate((90, 0, 0)).translate((0, -D / 2 + wall + 1, 0))
    made.add(s["slot"], body, "bin")
    if s["text"].strip():
        words = label(s["text"], s["font"], CS.square((W * 0.7, min(H - scoop_h, H) * 0.5), True), s["letter_mm"])
        if not words.is_empty():
            zc = (H - scoop_h) / 2 + foot_h / 2
            made.add(s["text_slot"], extrude(words, 0.8).rotate((90, 0, 0)).translate((0, -D / 2, zc)), "label")
    made.notes.append(f"The bottom steps in by {wall + gap:.1f} mm so each bin sits into the top of the one below.")
    return made


TEMPLATES = {
    "finger_box": {
        "title": "Finger-joint box", "group": GROUP, "outputs": ["laser"], "build": finger_box,
        "about": "A box whose panels slot together with finger joints: open or with a lid, with dividers if you like, and a name on the front.",
        "fields": [MM("inside_w", "Inside width", 100, 20, 600), MM("inside_d", "Inside depth", 70, 20, 600), MM("height", "Inside height", 50, 10, 400),
                   MM("material", "Material thickness", 3, 1, 12, step=0.1), MM("kerf", "Kerf (laser cut width)", 0.1, 0, 0.5, step=0.01),
                   MM("finger", "Finger width", 10, 4, 40), CHECK("lid", "A lid on top", False), F("dividers", "Dividers across", "number", 0, min=0, max=8, step=1),
                   TEXT("", label="Name on the front (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letters", 14, 4, 60)]},
    "lidded_box": {
        "title": "Box with a lid", "group": GROUP, "outputs": ["3d"], "build": lidded_box,
        "about": "A printed box with a lift-off, sliding or swing-open lid, in a rectangle, circle, hexagon, heart or star, with a name on the lid. The fit uses your printer's calibrated gap.",
        "fields": [CHOICE("shape", "Shape", "rounded", BOX_SHAPES), MM("inside_w", "Inside width", 80, 15, 250), MM("inside_d", "Inside depth", 60, 15, 250),
                   MM("height", "Box height", 40, 10, 200), CHOICE("lid", "Lid", "lift", {"lift": "Lifts off", "slide": "Slides in (rectangles)", "pivot": "Swings open on a pin"}),
                   MM("wall", "Wall thickness", 2, 1.2, 6, step=0.1), MM("floor", "Floor thickness", 1.6, 0.8, 6, step=0.1),
                   MM("corner", "Corner rounding", 6, 0, 40), MM("lid_t", "Lid thickness", 2, 1.2, 6, step=0.1), makers.when(MM("lip_h", "Lid lip depth", 4, 2, 15), lid=["lift"]),
                   TEXT("Treasures", label="Name on the lid (optional)"), FONT("Pacifico"), MM("letter_mm", "Biggest letters", 14, 4, 60),
                   SLOT("box_slot", "Box colour", 2), SLOT("lid_slot", "Lid colour", 2), SLOT("text_slot", "Name colour", 1)]},
    "tray": {
        "title": "Storage tray", "group": GROUP, "outputs": ["3d", "laser"], "build": tray,
        "about": "A tray split into a grid of compartments: type the size and how many across and down. For drawers, desks, beads and screws.",
        "fields": [MM("width", "Width", 150, 30, 400), MM("depth", "Depth", 100, 30, 400), MM("height", "Height", 30, 8, 150),
                   *[only(f, "3d") if f["key"].startswith("dividers_") else f for f in divider_fields("Compartments across", "Compartments down", 3, 2)],
                   only(MM("wall", "Outside wall", 2, 1.2, 6, step=0.1), "3d"), only(MM("divider", "Divider thickness", 1.6, 0.8, 5, step=0.1), "3d"),
                   only(MM("floor", "Floor thickness", 1.6, 0.8, 5, step=0.1), "3d"), only(MM("corner", "Outside corner rounding", 6, 0, 30), "3d"),
                   only(MM("inner_r", "Inside corner rounding (easy to scoop)", 4, 0, 20), "3d"),
                   only(F("div_h", "Dividers' height (% of the tray)", "number", 100, min=30, max=100, step=5), "3d"),
                   TEXT("", label="Name on the front (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letters", 12, 4, 40),
                   only(MM("material", "Material thickness", 3, 1, 12, step=0.1), "laser"), only(MM("kerf", "Kerf (laser cut width)", 0.1, 0, 0.5, step=0.01), "laser"),
                   SLOT("slot", "Tray colour", 2), SLOT("text_slot", "Name colour", 1)]},
    "riser": {
        "title": "Display riser", "group": GROUP, "outputs": ["3d", "laser"], "build": riser,
        "about": "Steps to stand things on: figures, candles, perfume, or things for sale. Choose how many steps and how big.",
        "fields": [F("steps", "Steps", "number", 3, min=2, max=8, step=1), MM("step_d", "Each step's depth", 40, 15, 150), MM("step_h", "Each step's height", 30, 8, 120),
                   MM("width", "Width", 200, 40, 600), only(CHECK("hollow", "Hollow inside (quicker to print)", True), "3d"),
                   only(MM("wall", "Wall thickness", 2.4, 1.2, 8, step=0.2), "3d"), only(MM("material", "Material thickness", 3, 1, 12, step=0.1), "laser"),
                   SLOT("slot", "Filament", 6)]},
    "sign_stand": {
        "title": "Sign stand", "group": GROUP, "outputs": ["3d", "laser"], "build": sign_stand,
        "about": "A base with a slot that holds a sign, a card, a photo or a tile upright, leaning back a little. Type how thick the sign is.",
        "fields": [MM("length", "Length", 80, 20, 400), MM("sign_t", "Sign thickness", 3, 0.5, 20, step=0.1), F("lean", "Lean back (degrees)", "number", 10, min=0, max=30, step=1),
                   MM("depth", "Depth", 30, 10, 120), MM("height", "Height", 15, 6, 60), only(MM("material", "Material thickness", 3, 1, 12, step=0.1), "laser"),
                   SLOT("slot", "Filament", 3)]},
    "organiser": {
        "title": "Organiser", "group": GROUP, "outputs": ["3d"], "build": organiser,
        "about": "A row of compartments in the sizes you choose (like 2, 1, 1), with a name on the front. Drain holes make it a bathroom or sink caddy.",
        "fields": [F("sizes", "Compartment sizes, left to right", "text", "2, 1, 1"), MM("width", "Width", 180, 40, 400), MM("depth", "Depth", 70, 20, 250),
                   MM("height", "Height", 60, 15, 200), F("front", "Front height (% of the back)", "number", 70, min=30, max=100, step=5),
                   MM("wall", "Wall thickness", 2, 1.2, 6, step=0.1), MM("floor", "Floor thickness", 2, 1, 6, step=0.1), MM("corner", "Corner rounding", 6, 0, 30),
                   CHECK("drain", "Drain holes in the floor (bathroom, sink)", False), TEXT("", label="Name on the front (optional)"), FONT("Fredoka Bold"),
                   MM("letter_mm", "Biggest letters", 14, 4, 50), SLOT("slot", "Filament", 2), SLOT("text_slot", "Name colour", 1)]},
    "drawers": {
        "title": "Drawer cabinet", "group": GROUP, "outputs": ["3d"], "build": drawers_with_bed, "needs_folder": True,
        "about": "A little cabinet of drawers that slide in and out, with a knob or a finger scoop and a label on each.",
        "fields": [F("drawers", "Drawers", "number", 3, min=1, max=8, step=1), MM("width", "Width", 120, 40, 250), MM("depth", "Depth", 100, 30, 250),
                   MM("height", "Height", 110, 30, 250), MM("wall", "Case wall", 2, 1.2, 5, step=0.1), MM("drawer_wall", "Drawer wall", 1.4, 0.8, 4, step=0.1),
                   CHOICE("pull", "Pull", "knob", {"knob": "A knob", "scoop": "A finger scoop"}),
                   TEXT("Beads\nThreads\nButtons", label="Labels, one per drawer (optional)", lines=True), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letters", 8, 3, 30),
                   SLOT("case_slot", "Case colour", 1), SLOT("drawer_slot", "Drawer colour", 2), SLOT("text_slot", "Label colour", 1)]},
    "pegboard": {
        "title": "Pegboard bins and hooks", "group": GROUP, "outputs": ["3d"], "build": pegboard,
        "about": "Bins and hooks for pegboard. Holes 1 inch (25.4 mm) apart is the usual board; type yours if it's different.",
        "fields": [CHOICE("item", "Make", "bin", {"bin": "A bin", "hook": "A hook"}), MM("pitch", "Hole spacing", 25.4, 10, 60, step=0.1),
                   MM("hole", "Hole width", 6.35, 3, 12, step=0.05), MM("board_t", "Board thickness", 5, 2, 20, step=0.1),
                   MM("width", "Bin width", 100, 20, 250), MM("depth", "Bin depth", 65, 15, 150), MM("height", "Bin height", 60, 15, 200),
                   F("front", "Bin front height (%)", "number", 60, min=20, max=100, step=5), MM("wall", "Wall thickness", 2, 1.2, 5, step=0.1),
                   MM("hook_len", "Hook length", 60, 15, 200), SLOT("slot", "Filament", 5), SLOT("tab_slot", "Label tab colour", 3)]},
    "stack_bin": {
        "title": "Stackable bin", "group": GROUP, "outputs": ["3d"], "build": stack_bin,
        "about": "Bins that stack on top of each other, with a scooped front so you can reach in, and a label.",
        "fields": [MM("width", "Width", 100, 30, 250), MM("depth", "Depth", 120, 30, 250), MM("height", "Height", 70, 20, 200),
                   F("scoop", "Scoop (% of the front cut away)", "number", 40, min=0, max=80, step=5), MM("wall", "Wall thickness", 1.8, 1.2, 5, step=0.1),
                   MM("floor", "Floor thickness", 1.6, 0.8, 5, step=0.1), MM("corner", "Corner rounding", 6, 1, 30),
                   TEXT("", label="Label (optional)"), FONT("Fredoka Bold"), MM("letter_mm", "Biggest letters", 12, 4, 40),
                   SLOT("slot", "Filament", 2), SLOT("text_slot", "Label colour", 1)]},
}


def _join_library():
    """Add these templates to the maker library (whichever file is loaded first)."""
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        makers.GROUPS.insert(makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS), GROUP)


_join_library()
