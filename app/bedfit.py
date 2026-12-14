"""Big toys and your printer's bed: choose the bed's size, and anything bigger than it is cut into pieces that fit, with
dovetail tabs so the pieces press together like a jigsaw (the owner, 21 November 2026: "for all big toys the ability to set
print bed size, and will auto split and add a way to snap it together ... if its bigger than the print bed").

Only parts that don't fit are cut; everything else is left exactly as it was. A part is cut straight across, as few times as
it takes, each cut moved a little to where it goes through the most plastic (so it doesn't cut through a window or a doorway
when it can help it). Along each cut, dovetail tabs on one piece drop into matching sockets in the other: they are upright,
so they print with no supports, and the socket is your push-fit gap bigger all round, so the pieces press together snugly and
hold. A tab is only placed where there is plastic all round it on both sides; a cut with no room for one says so.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import manifold3d
import numpy as np

M = manifold3d.Manifold
CS = manifold3d.CrossSection
EDGE = 10.0               # the plate packer leaves this much round the bed's edge
TABS = [(6.0, 10.0, 7.0), (4.0, 6.5, 5.0), (2.6, 4.2, 3.2)]       # dovetails tried: neck, head, length (mm), biggest first
TAB_EVERY = 45.0          # about one tab per this much of a cut
COVER = 0.97              # a tab needs plastic all round it: at least this share of its footprint, through the part's height

BEDS = {"project": "As this project's printer is set",
        "c5pro": "Flashforge Creator 5 Pro (256 x 256 mm, 4 colours)",
        "180": "180 x 180 mm (small printers, like the A1 mini)",
        "220": "220 x 220 mm (Ender 3 size)", "256": "256 x 256 mm (A1, P1S, X1)", "300": "300 x 300 mm",
        "350": "350 x 350 mm", "own": "My own size"}
HEIGHTS = {"180": 180.0, "220": 250.0, "256": 256.0, "300": 300.0, "350": 350.0}
# Named printers: the bed (width, depth, height in mm) and how many colours it prints at once (its heads or spools).
PRINTERS = {"c5pro": {"name": "Flashforge Creator 5 Pro", "bed": (256.0, 256.0, 256.0), "colours": 4}}
PREF = Path(os.environ.get("APPDATA") or Path.home()) / "Articulator" / "printer_bed.json"


def fields():
    """The settings every big toy gets: the bed, and its sizes when it is your own."""
    from .makers import CHOICE, MM, when
    return [CHOICE("bed_size", "Your printer's bed", "project", BEDS),
            when(MM("bed_w", "Bed width", 256, 100, 600), bed_size=["own"]),
            when(MM("bed_d", "Bed depth", 256, 100, 600), bed_size=["own"]),
            when(MM("bed_h", "Height it can print", 256, 80, 600), bed_size=["own"])]


def choose(s, project_bed):
    """The bed to fit: the one chosen on the page, or the project's printer."""
    size = str(s.get("bed_size", "project"))
    if size == "own":
        return (float(s.get("bed_w", 256)), float(s.get("bed_d", 256)), float(s.get("bed_h", 256)))
    if size in PRINTERS:
        return tuple(PRINTERS[size]["bed"])
    if size in HEIGHTS:
        return (float(size), float(size), HEIGHTS[size])
    return tuple(float(b) for b in (project_bed or (256.0, 256.0, 256.0)))


def remembered() -> dict:
    """The bed you picked last time (for new projects), or nothing."""
    try:
        got = json.loads(PREF.read_text(encoding="utf-8"))
        return {k: got[k] for k in ("bed_size", "bed_w", "bed_d", "bed_h") if k in got}
    except (OSError, ValueError):
        return {}


def remember(s):
    """Keep the bed you picked, so the next big toy starts with it."""
    keep = {k: s[k] for k in ("bed_size", "bed_w", "bed_d", "bed_h") if k in s}
    if not keep or keep == remembered():
        return
    try:
        PREF.parent.mkdir(parents=True, exist_ok=True)
        PREF.write_text(json.dumps(keep), encoding="utf-8")
    except OSError:
        pass


def gap():
    from . import calibrate
    return float(calibrate.current().get("fit", 0.15))


# ----------------------------------------------------------------------------
# Cutting a part that is too big
# ----------------------------------------------------------------------------
def fits(w, d, lx, ly):
    return (w <= lx + 1e-6 and d <= ly + 1e-6) or (d <= lx + 1e-6 and w <= ly + 1e-6)


def plan(w, d, lx, ly, tab):
    """How many pieces across (x) and front to back (y): the fewest that fit, allowing for the tabs sticking out."""
    best = None
    for nx in range(1, 10):
        for ny in range(1, 10):
            pw = w / nx + (tab if nx > 1 else 0.0)
            pd = d / ny + (tab if ny > 1 else 0.0)
            if fits(pw, pd, lx, ly) and (best is None or nx * ny < best[0] * best[1]):
                best = (nx, ny)
    return best


def _section_area(solid, axis, pos):
    """How much plastic a straight cut at `pos` across `axis` (0 = x, 1 = y) goes through."""
    if axis == 0:
        turned = solid.transform(np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], dtype=float))     # x -> up
    else:
        turned = solid.transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float))     # y -> up
    return turned.slice(float(pos)).area()


def cut_spots(solid, axis, n):
    """Where to cut, n - 1 times: near even spacing, each moved (up to 15% of a piece) to where it goes through the most plastic."""
    bb = solid.bounding_box()
    lo, hi = bb[axis], bb[axis + 3]
    step = (hi - lo) / n
    out = []
    for k in range(1, n):
        even = lo + k * step
        tries = [even + f * step for f in np.linspace(-0.15, 0.15, 13)]
        scored = [(_section_area(solid, axis, p) - 0.002 * abs(p - even), p) for p in tries]
        out.append(max(scored)[1])
    return out


def dovetail(neck, head, length):
    """A dovetail in (along the cut, into the next piece): narrow at the cut (y = 0), wide at its end."""
    return CS([[(-neck / 2, -0.05), (neck / 2, -0.05), (head / 2, length), (-head / 2, length)]])


def _tab_solid(cs, axis, pos, s_at, flip, z0, z1):
    """Stand a dovetail up across a cut: `axis` is the cut's direction (0 = the cut runs across x), `pos` where along it,
    `s_at` where along the cut line. flip: the tab points the other way (from the far piece into the near one)."""
    sgn = -1.0 if flip else 1.0
    pts = []
    for poly in cs.to_polygons():
        for u, v in poly:
            if axis == 0:                                   # the cut is the plane x = pos; along it is y
                pts.append((pos + sgn * v, s_at + u))
            else:                                           # the cut is the plane y = pos; along it is x
                pts.append((s_at + u, pos + sgn * v))
    area = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    shape = CS([pts if area > 0 else pts[::-1]])
    return shape.extrude(z1 - z0 + 2).translate((0, 0, z0 - 1))


def tabs_for(whole, axis, pos):
    """Dovetail tabs along one cut: [(tab solid, socket solid)], spread out, each where there is plastic all round it."""
    bb = whole.bounding_box()
    s_lo, s_hi = (bb[1], bb[4]) if axis == 0 else (bb[0], bb[3])
    z0, z1 = bb[2], bb[5]
    g = gap()
    span = s_hi - s_lo
    for neck, head, length in TABS:
        want = max(1, int(span // TAB_EVERY))
        spots = [s_lo + span * (k + 0.5) / want for k in range(want)]
        found = []
        for n, s0 in enumerate(spots):
            for shift in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3):
                s_at = s0 + shift * span / want
                if s_at - head < s_lo or s_at + head > s_hi:
                    continue
                flip = n % 2 == 1                          # tabs take turns pointing each way, so neither piece is all sockets
                foot = dovetail(neck, head, length)
                room = foot.offset(g + 1.0, manifold3d.JoinType.Miter)
                # the tab's room on both sides of the cut (the same shape turned back on itself)
                both = _tab_solid(room, axis, pos, s_at, flip, z0, z1) + _tab_solid(room, axis, pos, s_at, not flip, z0, z1)
                if _solid_under(whole, both):
                    tab = _tab_solid(foot, axis, pos, s_at, flip, z0, z1)
                    socket = _tab_solid(foot.offset(g, manifold3d.JoinType.Miter), axis, pos, s_at, flip, z0, z1)
                    found.append((tab, socket, flip))
                    break
        if found:
            return found, (neck, head, length)
    return [], None


def _solid_under(whole, region):
    """True if, where the tab goes, there is plastic all round it on both sides of the cut, all the way up: every layer of the
    part inside the tab's room covers the whole room (no hole, edge or step there)."""
    piece = whole ^ region
    if piece.is_empty():
        return False
    bb = piece.bounding_box()
    full = region.slice(0.5 * (bb[2] + bb[5])).area()
    if full <= 0:
        return False
    # surface texture, rounded edges and grooves may nibble the top and bottom: the middle must be solid, and most of the height
    good = 0
    for n, f in enumerate(np.linspace(0.05, 0.95, 10)):
        ok = piece.slice(bb[2] + f * (bb[5] - bb[2])).area() >= COVER * full
        if n in (4, 5) and not ok:
            return False
        good += ok
    return good >= 6


def split_part(parts, bed):
    """Cut one printed part (its colour pieces: [(slot, solid)]) into pieces that fit the bed, with dovetails along the cuts.
    Returns (pieces: [[(slot, solid)]], cuts made, cuts with no room for a tab) or None if it already fits."""
    whole = _union([s for _, s in parts])
    bb = whole.bounding_box()
    w, d = bb[3] - bb[0], bb[4] - bb[1]
    lx, ly = bed[0] - EDGE, bed[1] - EDGE
    if fits(w, d, lx, ly):
        return None
    grid = plan(w, d, lx, ly, TABS[0][2] + gap() + 0.5)
    if grid is None:
        return [parts], 0, 0
    nx, ny = grid
    pieces = [parts]
    cuts = bare = 0
    for axis, n in ((0, nx), (1, ny)):
        if n < 2:
            continue
        spots = cut_spots(whole, axis, n)
        for pos in spots:
            out = []
            for piece in pieces:
                pw = _union([s for _, s in piece])
                pb = pw.bounding_box()
                if not (pb[axis] < pos < pb[axis + 3]):
                    out.append(piece)
                    continue
                tabs, _ = tabs_for(pw, axis, pos)
                cuts += 1
                bare += 0 if tabs else 1
                near, far = _halves(piece, axis, pos, tabs)
                out += [p for p in (near, far) if p]
            pieces = out
    return pieces, cuts, bare


def _halves(piece, axis, pos, tabs):
    """Cut a part's colour pieces at `pos`: the near piece (below pos) and the far one, with the tabs and sockets."""
    big = 1e4
    if axis == 0:
        near_box = M.cube((big, 2 * big, 2 * big)).translate((pos - big, -big, -big))
    else:
        near_box = M.cube((2 * big, big, 2 * big)).translate((-big, pos - big, -big))
    near_add = _union([t for t, _, flip in tabs if not flip])          # tabs on the near piece, into the far one
    far_add = _union([t for t, _, flip in tabs if flip])               # and the other way
    near_cut = _union([s for _, s, flip in tabs if flip])
    far_cut = _union([s for _, s, flip in tabs if not flip])
    near, far = [], []
    for slot, solid in piece:
        a = solid ^ near_box
        b = solid - near_box
        if not near_add.is_empty():
            a = a + (solid ^ near_add)
            b = b - far_cut
        if not far_add.is_empty():
            b = b + (solid ^ far_add)
            a = a - near_cut
        from .makers import drop_specks
        a, b = drop_specks(a, max(0.5, 0.01 * a.volume())), drop_specks(b, max(0.5, 0.01 * b.volume()))
        if not a.is_empty() and a.volume() > 0.01:
            near.append((slot, a))
        if not b.is_empty() and b.volume() > 0.01:
            far.append((slot, b))
    return near, far


def _union(solids):
    solids = [s for s in solids if s is not None and not s.is_empty()]
    return M.batch_boolean(solids, manifold3d.OpType.Add) if solids else M()


def fit(made, bed):
    """Cut every printed part of a big toy that is bigger than the bed, and pack the plates again. Parts that fit are untouched."""
    from . import project
    if not made.plates:
        return made
    items, changed, cut_names, bare_total, too_tall = [], False, [], 0, []
    for plate in made.plates:
        for o in plate["objects"]:
            parts = [(slot, sol) for slot, sol, _ in o["parts"]]
            whole = _union([s for _, s in parts])
            if whole.is_empty():
                continue
            bb = whole.bounding_box()
            move = (-bb[0], -bb[1], -bb[2])
            parts = [(slot, sol.translate(move)) for slot, sol in parts]
            if bb[5] - bb[2] > bed[2] + 1e-6:
                too_tall.append(o["name"])
            got = split_part(parts, bed)
            if got is None:
                items.append({"id": o["name"], "solids": [s for _, s in parts], "colored": parts, "qty": 1})
                continue
            pieces, cuts, bare = got
            changed = changed or len(pieces) > 1
            bare_total += bare
            if len(pieces) > 1:
                cut_names.append((o["name"], len(pieces)))
            for k, piece in enumerate(pieces, 1):
                name = o["name"] if len(pieces) == 1 else f"{o['name']} (piece {k} of {len(pieces)})"
                pb = _union([s for _, s in piece]).bounding_box()
                piece = [(slot, sol.translate((-pb[0], -pb[1], -pb[2]))) for slot, sol in piece]
                items.append({"id": name, "solids": [s for _, s in piece], "colored": piece, "qty": 1})
    if not changed and not too_tall:
        return made
    if changed:
        plates = project.pack(items, bed)
        made.plates = []
        for n, pl in enumerate(plates):
            objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in pl["colored"]]
            made.plates.append({"id": f"plate{n + 1}", "title": f"Plate {n + 1}", "objects": objs})
        made.solids = [part for pl in made.plates for o in pl["objects"] for part in o["parts"]]
        made.warnings = [w for w in made.warnings if "bigger than your printer" not in w]
        if any(p.get("too_big") for p in plates):
            made.warnings.append(f"A piece is still bigger than your printer's {bed[0]:g} x {bed[1]:g} mm bed, even cut up. Pick a smaller size.")
        many = sum(n for _, n in cut_names)
        grouped = {}
        for name, n in cut_names:
            grouped[(name, n)] = grouped.get((name, n), 0) + 1
        bits = [(f"{c} x {name.lower()}, each into {n}" if c > 1 else f"{name.lower()} into {n}") for (name, n), c in grouped.items()]
        words = "; ".join(bits[:8]) + ("; and more" if len(bits) > 8 else "")
        made.notes.append(f"{len(cut_names)} part{'s were' if len(cut_names) != 1 else ' was'} bigger than your {bed[0]:g} x {bed[1]:g} mm bed, "
                          f"so {'they were' if len(cut_names) != 1 else 'it was'} cut into {many} pieces that fit: {words}. Along each cut, "
                          f"dovetail tabs drop into sockets {gap():.2f} mm bigger all round (your push-fit gap): press the pieces together "
                          "on a flat table and they hold like a jigsaw. A dab of glue in the joints makes them permanent. "
                          f"The picture shows the toy put together, without the cuts. Now {sum(it['qty'] for it in items)} prints "
                          f"on {len(plates)} plate{'s' if len(plates) != 1 else ''}.")
        if bare_total:
            made.warnings.append(f"{bare_total} cut{'s go' if bare_total != 1 else ' goes'} through plastic too thin for a tab, so "
                                 f"{"those pieces need" if bare_total != 1 else "that piece needs"} glue to join.")
    if too_tall and not any("taller than your printer" in w for w in made.warnings):
        made.warnings.append(f"{len(too_tall)} part{'s are' if len(too_tall) != 1 else ' is'} taller than your printer can print "
                             f"({bed[2]:g} mm): {', '.join(too_tall[:4])}. Pick a smaller size.")
    return made
