"""Articulator - the checks run before printing, and the print settings card.

Every check gives a plain pass or warning. Warnings never stop anything being saved:
they are there so the decision is made knowingly.

The small-parts check is a size check only. It is not a safety test and nothing here
certifies a toy as safe or compliant.
"""
from __future__ import annotations

import time

import numpy as np

SMALL_ACROSS = 31.7          # mm - the small-parts cylinder is 1.25 inches across...
SMALL_DEEP = 57.2            # mm - ...and 2.25 inches deep (the test for toys for under-3s)
NEARLY = 3.0                 # mm - a part this close to fitting is worth mentioning
MIN_WALL_MM = 1.6            # wall needed each side of a socket
STEEP = 45.0                 # degrees - an overhang leaning further than this sags without support
BRIDGE_MM = 8.0              # the widest unsupported roof a printer usually copes with (a setting: printer > bridge)


# ----------------------------------------------------------------------------
# Would a part fit inside the small-parts cylinder?
# ----------------------------------------------------------------------------
def _circle_through(a, b, c):
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-12:
        return None
    ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
    uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
    centre = np.array([ux, uy])
    return centre, float(np.linalg.norm(a - centre))


def _outline(pts):
    """The corners of the smallest convex outline round flat points (the monotone chain), in plain numpy: scipy's
    version opens a temporary file every time, which adds up over the thousands of times the small-parts check asks."""
    pts = np.unique(np.round(pts, 9), axis=0)
    if len(pts) <= 3:
        return pts

    def half(ps):
        out = []
        for p in ps:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(p)
        return out
    ps = pts.tolist()
    lower, upper = half(ps), half(ps[::-1])
    return np.array(lower[:-1] + upper[:-1])


def smallest_circle(points):
    """Radius of the smallest circle that holds every one of these flat (2D) points. Exact. (Plain Python numbers in the
    loops: numpy's per-call cost made this the slowest part of a build's checks.)"""
    from math import hypot
    pts = np.asarray(points, dtype=float)
    if len(pts) > 2000:
        pts = _outline(pts)                                 # only the outline matters (worth finding for many points)
    P = pts[np.random.default_rng(0).permutation(len(pts))].tolist()
    cx, cy, r = P[0][0], P[0][1], 0.0
    for i in range(len(P)):
        ix, iy = P[i]
        if hypot(ix - cx, iy - cy) <= r + 1e-9:
            continue
        cx, cy, r = ix, iy, 0.0
        for j in range(i):
            jx, jy = P[j]
            if hypot(jx - cx, jy - cy) <= r + 1e-9:
                continue
            cx, cy, r = (ix + jx) / 2, (iy + jy) / 2, hypot(ix - jx, iy - jy) / 2
            for k in range(j):
                kx, ky = P[k]
                if hypot(kx - cx, ky - cy) <= r + 1e-9:
                    continue
                d = 2 * (ix * (jy - ky) + jx * (ky - iy) + kx * (iy - jy))
                if abs(d) < 1e-12:
                    continue
                a2, b2, c2 = ix * ix + iy * iy, jx * jx + jy * jy, kx * kx + ky * ky
                cx = (a2 * (jy - ky) + b2 * (ky - iy) + c2 * (iy - jy)) / d
                cy = (a2 * (kx - jx) + b2 * (ix - kx) + c2 * (jx - ix)) / d
                r = hypot(ix - cx, iy - cy)
    return float(r)


def _directions(n):
    i = np.arange(n) + 0.5
    z = 1 - i / n
    r = np.sqrt(np.clip(1 - z * z, 0, 1))
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _across(points, axis):
    """Width of the narrowest cylinder, pointing along `axis`, that holds the points."""
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(helper, axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return 2 * smallest_circle(np.column_stack([points @ u, points @ v]))


def fits_cylinder(points, across=SMALL_ACROSS, deep=SMALL_DEEP):
    """Could this part be turned some way round and dropped completely inside a cylinder `across` wide and `deep` deep?
    Returns {"fits", "across": the narrowest cylinder it needs (mm), "deep": how deep that one must be, "nearly"}."""
    from scipy.spatial import ConvexHull
    pts = np.asarray(points, dtype=float)
    try:
        pts = pts[ConvexHull(pts).vertices]
    except Exception:
        pass
    if len(pts) > 600:                                      # the outermost points in 600 directions are plenty
        pts = pts[np.unique(np.argmax(pts @ _directions(300).T, axis=0).tolist() + np.argmin(pts @ _directions(300).T, axis=0).tolist())]
    best = {"fits": False, "across": float("inf"), "deep": float("inf"), "nearly": False}

    def search(dirs, keep, limit):
        along = pts @ dirs.T
        length = along.max(axis=0) - along.min(axis=0)
        short = np.where(length <= limit)[0]
        if not len(short):
            return None
        # a quick upper estimate of each direction's width, to pick the few worth measuring exactly
        rough = []
        for c in range(0, len(short), 128):                  # (many directions at once)
            A = dirs[short[c:c + 128]]                      # k x 3
            flat = pts[None, :, :] - (pts @ A.T).T[:, :, None] * A[:, None, :]     # k x n x 3
            mid = (flat.max(axis=1) + flat.min(axis=1)) / 2
            rough.extend(np.sqrt(((flat - mid[:, None, :]) ** 2).sum(axis=2)).max(axis=1).tolist())
        found = None
        for k in np.argsort(rough)[:keep]:
            i = short[k]
            width = _across(pts, dirs[i])
            ok = width <= across and length[i] <= deep
            # prefer a way round that fits; otherwise the one that comes closest
            score = (0 if ok else 1, max(width - across, 0) + max(length[i] - deep, 0), width)
            if found is None or score < found[0]:
                found = (score, dirs[i], width, float(length[i]))
        return found

    # first only the ways round that are short enough to go in; if none of those is narrow enough, the near misses
    first = search(_directions(1500), 24, deep)
    if first is None or first[0][0] == 1:
        relaxed = search(_directions(1500), 24, deep + NEARLY)
        if relaxed is not None and (first is None or relaxed[0] < first[0]):
            first = relaxed
    if first is None:
        shortest = float(np.min((pts @ _directions(1500).T).max(axis=0) - (pts @ _directions(1500).T).min(axis=0)))
        best["deep"] = shortest
        return best
    _, axis, width, length = first
    # look more closely around the best way round
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(helper, axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    cone = _directions(4000)
    cone = cone[cone[:, 2] > np.cos(np.radians(7))][:160]
    near = cone[:, [0]] * u + cone[:, [1]] * v + cone[:, [2]] * axis
    second = search(near, 12, deep if first[0][0] == 0 else deep + NEARLY)
    if second is not None and second[0] < first[0]:
        _, axis, width, length = second
    best.update(across=float(width), deep=float(length))
    best["fits"] = bool(width <= across and length <= deep)
    best["nearly"] = bool(not best["fits"] and width <= across + NEARLY and length <= deep + NEARLY)
    return best


# ----------------------------------------------------------------------------
# The list
# ----------------------------------------------------------------------------
def _item(level, title, text, details=()):
    return {"level": level, "title": title, "text": text, "details": list(details)}


def _plural(n, word, many=None):
    return f"{n} {word if n == 1 else (many or word + 's')}"


def _joint_name(j):
    name = (f"the {j['label'].lower()} joint" if j.get("label") else f"automatic joint {j['number']}") if j.get("auto") else f"'{j['id']}'"
    return f"{name} ({j['belt']} edge)" if j.get("belt") else name


def run(result, resolved, pieces, groups) -> list:
    """Every check for one model, as a list of {"level": "pass" | "warn", "title", "text", "details"}."""
    out = []
    before, after = result["before"], result["after"]
    joints = result.get("joints", [])
    built = [j for j in joints if j["ok"]]
    parts = result.get("parts") or []
    separate = len(groups) > 1
    bridge = float(resolved["printer"].get("bridge", BRIDGE_MM))

    # 1. sealed
    from . import repair
    leaky = [i for i, p in enumerate(pieces) if not repair.manifold_ok(p)]
    fixed = []
    if before.get("open_edges"):
        fixed.append(_plural(before["open_edges"], "open edge") + " (holes)")
    if before.get("tangled_edges"):
        fixed.append(_plural(before["tangled_edges"], "tangled edge"))
    if before.get("flipped"):
        fixed.append(_plural(before["flipped"], "flipped face"))
    if before.get("crossings"):
        fixed.append(_plural(before["crossings"], "spot") + " where the skin passed through itself")
    if before.get("shells", 1) > 1:
        fixed.append(_plural(before["shells"] - 1, "loose shell"))
    arrived = ("It was not when it arrived: I repaired " + ", ".join(fixed) + "." if fixed
               else "It arrived sealed, so nothing needed repairing.")
    if after["watertight"] and not leaky:
        what = f"The model and all {len(pieces)} of its pieces are sealed solids." if len(pieces) > 1 else "The model is a sealed solid."
        out.append(_item("pass", "Sealed solid", f"{what} {arrived}"))
    else:
        out.append(_item("warn", "Sealed solid", "The model is not fully sealed even after repair, so the slicer may leave gaps or fill the wrong places. "
                                                 "Try 'Heavy rebuild: always' in the repair settings."))

    # 2. walls and stuck-together areas (measured during repair)
    thin = result.get("thin_spots", 0)
    wall = result["part"]["repair"]["thin_wall"]
    if thin:
        out.append(_item("warn", "Wall thickness", f"{_plural(thin, 'area')} of the model {'has' if thin == 1 else 'have'} walls thinner than {wall:g} mm "
                                                    "(orange in the 'After repair' view). They may print weak or not at all."))
    else:
        out.append(_item("pass", "Wall thickness", f"No walls thinner than {wall:g} mm."))
    stuck = result.get("fused_spots", 0) + result.get("touch_spots", 0)
    if stuck:
        out.append(_item("warn", "Parts stuck together", f"{_plural(stuck, 'place')} where separate parts of the model touch or run into each other "
                                                          "(red in the 'After repair' view). The printer will weld them, and a joint can't be cut cleanly there."))
    else:
        out.append(_item("pass", "Parts stuck together", "No limbs or other parts are fused to each other."))

    # 3. joints: did they all build, and is the body thick enough around each
    if joints:
        failed = [j for j in joints if not j["ok"]]
        if failed:
            out.append(_item("warn", "Joints built", f"{_plural(len(failed), 'joint')} could not be built and {'is' if len(failed) == 1 else 'are'} missing from the print.",
                             [f"{_joint_name(j)}: {j['notes'][0] if j['notes'] else 'no reason recorded'}" for j in failed]))
        else:
            out.append(_item("pass", "Joints built", f"All {_plural(len(joints), 'joint')} built."))
        tight = []
        for j in built:
            need = j["ball_d"] + 2 * j["clearance"] + 2 * MIN_WALL_MM
            if j.get("snap") and j.get("groove"):
                continue                                     # a grooved snap socket is sized to fit, or it warned already
            if j.get("type") in ("hinge", "spring", "bobble"):   # these measure their own room and refuse a body too slim
                continue
            if j.get("type") == "flexi":                     # a flexi joint measures its own hood walls and roof
                if j.get("roof", 9) < 1.2 - 0.05:
                    tight.append(f"{_joint_name(j)}: the body is only {j['body_height']:g} mm thick, leaving a {j['roof']:g} mm roof over the flexi joint's hood.")
                continue
            if j["body_width"] < need - 0.05 or j["wall"] < MIN_WALL_MM - 0.05:
                tight.append(f"{_joint_name(j)}: the body is {j['body_width']:g} mm wide; a {j['ball_d']:g} mm ball with "
                             f"{MIN_WALL_MM} mm walls each side needs {need:.1f} mm. Thinnest wall {j['wall']:g} mm.")
        if tight:
            out.append(_item("warn", "Body thick enough for each joint",
                             f"{_plural(len(tight), 'joint')} {'sits' if len(tight) == 1 else 'sit'} where the body is too thin for its ball plus "
                             f"{MIN_WALL_MM} mm walls on both sides. The socket wall may crack or print with holes.", tight))
        elif built:
            out.append(_item("pass", "Body thick enough for each joint",
                             f"Every joint has room for its ball and at least {MIN_WALL_MM} mm of wall on both sides."))

    # 4. small parts
    out.append(_small_parts(pieces, groups, parts, separate))

    # 5. overhangs at the joints
    if built:
        out.append(_overhangs(built, separate, bridge))

    # 6. pieces that start in mid-air (only matters for pieces printed locked together)
    lowest = [p.bounding_box()[2] for p in pieces]
    floating = total = 0
    for group in groups:
        if len(group) > 1:
            floor = min(lowest[i] for i in group)
            floating += sum(1 for i in group if lowest[i] > floor + 0.6)
            total += len(group)
    if floating:
        out.append(_item("warn", "Every piece starts on the bed",
                         f"{floating} of the {total} pieces that print locked together {'does' if floating == 1 else 'do'} not touch the bed. "
                         f"{'It' if floating == 1 else 'They'} would start printing in mid-air, hanging from the joints, and need supports underneath. "
                         "Flexi toys print best lying flat - try 'Tip sideways', use fewer joints, or switch to parts that snap together."))
    elif total:
        out.append(_item("pass", "Every piece starts on the bed", "Every piece that prints locked to another one starts on the bed."))

    # 7. does it fit the printer
    bed = resolved["printer"]["bed"]
    sizes = [(f"part {q['n']}", q["size"]) for q in parts] if separate else [("The model", after["size"])]
    big = [f"{name} is {' x '.join(f'{x:g}' for x in s)} mm" for name, s in sizes if any(s[k] > bed[k] + 1e-6 for k in range(3))]
    if big:
        out.append(_item("warn", "Fits the printer", f"Too big for the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer as it stands. "
                                                      "Make it smaller, or turn it. Splitting big parts with pegs arrives in a later phase.", big))
    else:
        out.append(_item("pass", "Fits the printer", f"{'Every part fits' if separate else 'It fits'} inside the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer."))
    return out


def _small_parts(pieces, groups, parts, separate):
    from . import repair
    title = "Small parts (choking hazard for under-3s)"
    note = "This is a size check only, not a safety test or a certification."
    cyl = f"the small-parts cylinder ({SMALL_ACROSS:g} mm across, {SMALL_DEEP:g} mm deep)"
    results = []
    for n, group in enumerate(groups, 1):
        pts = np.vstack([repair.from_manifold(pieces[i])[0] for i in group])
        results.append((n, fits_cylinder(pts)))
    name = (lambda n: f"part {n}") if separate else (lambda n: "the whole toy")
    fit = [(n, r) for n, r in results if r["fits"]]
    nearly = [(n, r) for n, r in results if r["nearly"]]
    details = [f"{name(n)} fits: it needs a cylinder only {r['across']:.1f} mm across and {r['deep']:.1f} mm deep." for n, r in fit]
    details += [f"{name(n)} only just misses: it needs {r['across']:.1f} mm across and {r['deep']:.1f} mm deep." for n, r in nearly]
    # pieces held by a printed-in-place joint are not loose, but would be if the joint broke
    loose = []
    for group in groups:
        if len(group) > 1:
            for i in group:
                if fits_cylinder(repair.from_manifold(pieces[i])[0])["fits"]:
                    loose.append(i)
    if loose:
        details.append(f"{_plural(len(loose), 'segment')} held by a printed-in-place joint would fit in the cylinder on "
                       f"{'its' if len(loose) == 1 else 'their'} own if that joint ever broke.")
    if fit:
        who = "The whole toy" if not separate else _plural(len(fit), "part")
        return _item("warn", title, f"{who} would fit completely inside {cyl}, the size used to judge choking hazards for children under 3. "
                                    f"Not for under-3s as it is. {note}", details)
    if nearly or loose:
        return _item("warn", title, f"Nothing fits inside {cyl} as printed, but it is close. {note}", details)
    smallest = min(results, key=lambda nr: nr[1]["across"] if np.isfinite(nr[1]["across"]) else 1e9)
    if np.isfinite(smallest[1]["across"]):
        tail = f" The smallest needs a cylinder {smallest[1]['across']:.0f} mm across." if separate else \
               f" It needs a cylinder {smallest[1]['across']:.0f} mm across."
    else:
        tail = f" Even its shortest side ({smallest[1]['deep']:.0f} mm) is longer than the cylinder is deep."
    what = "No part fits" if separate else "The toy does not fit"
    return _item("pass", title, f"{what} inside {cyl}.{tail} {note}")


def _overhangs(built, separate, bridge):
    title = "Overhangs at the joints"
    details = []
    for j in built:
        name = _joint_name(j)
        rise = float(np.degrees(np.arcsin(np.clip(j["axis"][2], -1, 1))))      # how far the joint points up (+) or down (-)
        roof = 0.707 * j["socket_d"]                                          # the part of a round socket's roof flatter than 45 degrees
        if j.get("type") == "flexi":                         # the hood's flat roof is a bridge (told once for all of them, below)
            continue
        if j.get("type") == "hinge":                         # its slot's roof only spans the middle knuckle; told about below
            continue
        if j.get("type") in ("spring", "bobble"):            # upright slots, or a 45-degree cone: nothing overhangs
            continue
        if j.get("snap"):
            socket, ball = (j.get("parts") or [None, None])
            s_name = f"part {socket + 1}" if socket is not None else "the socket part"
            b_name = f"part {ball + 1}" if ball is not None else "the ball part"
            if rise < -STEEP:
                details.append(f"{name}: the socket in {s_name} opens downwards, so its whole inside is a ceiling. Turn {s_name} over in the slicer so the socket opens upwards.")
            elif rise > STEEP:
                details.append(f"{name}: the ball on {b_name} hangs downwards and would start printing in mid-air. Turn {b_name} over in the slicer so the ball points up.")
            elif roof > bridge:
                details.append(f"{name}: the socket in {s_name} opens sideways and its roof is unsupported for {roof:.0f} mm (more than {bridge:g} mm). "
                               f"It may sag. Standing {s_name} with the socket opening upwards avoids it.")
        else:
            if abs(rise) > STEEP:
                details.append(f"{name}: the cut leans {abs(rise):.0f} degrees from upright, so the piece above prints over a thin air gap with nothing under it. "
                               "It will sag into the gap and may fuse. Tilt the cut more upright.")
            elif roof > bridge and not j.get("pointed_roof"):   # (a pointed roof rises at 45 degrees: nothing to sag)
                details.append(f"{name}: the roof of its {j['socket_d']:g} mm socket is unsupported for {roof:.0f} mm (more than {bridge:g} mm). "
                               "It may sag onto the ball. A smaller ball avoids it.")
    wide = [j for j in built if j.get("type") == "flexi" and j["roof_span"] > bridge]
    if wide:
        names = ", ".join(_joint_name(j) for j in wide)
        details.append(f"{names}: the flat roof over {'each' if len(wide) > 1 else 'its'} flexi hood is a bridge up to "
                       f"{max(j['roof_span'] for j in wide):.0f} mm wide at its front edge (your printer's bridge setting is {bridge:g} mm). "
                       "Flexi critters print like this with the cooling fan on; if a roof sags onto its tongue, choose a Loose fit or a smaller bend.")
    captive = sum(1 for j in built if not j.get("snap") and j.get("type") not in ("flexi", "hinge", "spring", "bobble"))
    hinged = sum(1 for j in built if j.get("type") == "hinge")
    always = (f" Every printed-in-place ball also starts one layer above its socket floor with nothing under it; that is normal for these joints, "
              f"and the calibration strip tells you whether your printer copes." if captive else "")
    if hinged:
        always += (" The round undersides of a hinge's outer knuckles start a little above the part below them, the same way; "
                   "the hinge test bar shows whether your printer copes.")
    if details:
        return _item("warn", title, f"{_plural(len(details), 'joint')} {'has' if len(details) == 1 else 'have'} an overhang that may sag "
                                    f"(steeper than {STEEP:g} degrees, or an unsupported roof wider than {bridge:g} mm).{always}", details)
    return _item("pass", title, f"No joint has a cut leaning more than {STEEP:g} degrees or a socket roof wider than {bridge:g} mm.{always}")


def summary(items):
    warns = sum(1 for i in items if i["level"] == "warn")
    return warns, len(items) - warns


def checks_text(project, items) -> str:
    warns, passes = summary(items)
    out = [f"Articulator checks - project '{project}'", f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"{_plural(warns, 'warning')}, {_plural(passes, 'pass', 'passes')}. Warnings never stop you printing: they are for you to decide on.", ""]
    for i in items:
        out.append(f"[{'WARNING' if i['level'] == 'warn' else 'pass   '}] {i['title']}")
        out.append(f"          {i['text']}")
        out += [f"            - {d}" for d in i["details"]]
        out.append("")
    return "\n".join(out)


def card_text(project, result, resolved, calibrated: bool) -> str:
    """The print settings card: a short text file that sits next to the print files."""
    outputs = result["outputs"]
    joints = [j for j in result.get("joints", []) if j["ok"]]
    printer = resolved["printer"]
    gap = resolved["calibration"]["ball"]
    separate = bool(outputs.get("parts"))
    items = result.get("checklist", [])
    warns, _ = summary(items)
    floating = any(i["title"] == "Every piece starts on the bed" and i["level"] == "warn" for i in items)
    out = [f"PRINT SETTINGS CARD - {project}", f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "", "What to print"]
    if separate:
        if outputs.get("fits_one_plate") and outputs.get("all_parts"):
            out.append(f"  {outputs['all_parts'].name}   (all {len(outputs['parts'])} parts on one plate)")
        out.append(f"  or the {len(outputs['parts'])} files in the 'parts' folder, one part each. See {outputs['parts_list'].name}.")
    elif outputs.get("flexi"):
        out.append(f"  {outputs['flexi'].name}   (one print, {result['jointed']['pieces']} pieces locked together)")
    else:
        out.append(f"  {result['saved_stl'].name}   (the repaired model; it has no joints yet)")
    captive = [j for j in joints if not j.get("snap")]
    snaps = [j for j in joints if j.get("snap")]
    turn = any(i["title"] == "Overhangs at the joints" and any("Turn part" in d for d in i["details"]) for i in items)
    out += ["", "Slicer settings",
            "  Layer height    0.2 mm or finer.",
            "  Orientation     As the file loads - the model's natural orientation."
            + (" The checks ask you to turn one or more parts over; otherwise do not turn anything." if turn else " Do not turn it.")]
    if joints:
        where = "sockets" if separate else "joint gaps"
        out.append(f"  Supports        None inside the {where}. Put a support blocker over every joint (list below).")
        if floating:
            out.append("                  This model has pieces that start in mid-air, so it does need supports elsewhere:")
            out.append("                  turn supports on, then block them at the joints.")
    else:
        out.append("  Supports        Your slicer's usual choice. There are no joints to protect.")
    out += [f"  Plastic         {printer['material']} (from the recipe).",
            f"  Nozzle          {printer['nozzle']:g} mm (from the recipe)."]
    if joints:
        source = "your printer's number, from the test strip" if calibrated else "the book number - your printer has not been calibrated yet"
        extra = " plus 0.08 mm for PETG" if printer["material"] == "PETG" else ""
        out.append(f"  Joint air gap   {gap:g} mm{extra} ({source}).")
        if captive:
            out += ["", "If the joints come out fused",
                    "  Lower the flow (extrusion multiplier) by 2 to 5 percent and print again.",
                    "  If they still fuse, print the calibration strip (Calibrate my printer) and use a bigger air gap."]
        if snaps:
            out += ["", "If a ball will not snap into its socket",
                    "  Lower the flow (extrusion multiplier) by 2 to 5 percent and print those two parts again,",
                    "  or give that joint a bigger air gap or a smaller lip in Articulator. Never force it."]
        out += ["", "Where the joints are - put a support blocker over each one"]
        if separate:
            out.append("  Each part has been set down on the plate, so find the joints by eye: every ball and every socket opening.")
            for j in joints:
                kind = "snap socket and ball" if j.get("snap") else "printed-in-place joint"
                socket, ball = j.get("parts") or (None, None)
                place = f"socket in part {socket + 1}, ball on part {ball + 1}" if None not in (socket, ball) and socket != ball else \
                        (f"inside part {socket + 1}" if socket is not None else "")
                out.append(f"  {j['id']:<10}{kind}, {j['ball_d']:g} mm ball - {place}. Blocker about {j['socket_d'] + 3:.0f} mm across.")
        else:
            out.append("  Measured from the middle of the model (left-right, then front-back) and up from the bed, in mm.")
            out.append(f"  {'joint':<10}{'left-right':>12}{'front-back':>12}{'height':>9}   blocker size")
            for j in joints:
                x, y, z = j["at"]
                out.append(f"  {j['id']:<10}{x:>12.1f}{y:>12.1f}{z:>9.1f}   a ball or cube about {j['socket_d'] + 3:.0f} mm across")
    out += ["", f"Checks: {_plural(warns, 'warning')}." + (" Read them in the checks file next to this card before printing." if warns else " Nothing flagged."),
            ""]
    return "\n".join(out)
