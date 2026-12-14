"""Model splitter: make a model the size you want (life size if you like), then cut it into pieces that fit your
printer, with pegs or pins so the pieces line up when you glue them, and the same letter on both faces of each cut.

Your model is never changed: the pieces are new files.
Peg holes use your calibrated push-fit gap, and like every gap here it never grows with the model.
"""
from __future__ import annotations

import math
import re
import string

import manifold3d
import numpy as np

from . import calibrate, makers, models, project, repair, text2d
from .makers import CS, CHECK, CHOICE, MM, SLOT, F, Made, when

GROUP = "Workshop"
M = manifold3d.Manifold
ROUND = manifold3d.JoinType.Round
EDGE = 10.0                 # room left round the bed's edge, as the plate packer leaves
WALL = 2.0                  # at least this much of the model round a peg hole
ENGRAVE = 0.6               # how deep the matching letters go
SIZE_BY = {"keep": "Keep its size", "height": "Its height", "longest": "Its longest side"}
CUTS = {"bed": "So every piece fits my printer", "layers": "Into layers (this many)",
        "two": "In two, where I choose (a head off at the neck)"}
JOINS = {"pegs": "Loose pegs (glued into holes)", "pins": "Pins on one piece, holes in the other", "none": "Nothing (flat faces, just glue)"}

# which two directions lie across a cut, in the order that makes the face's own "up" point the right way
ACROSS = {0: (1, 2), 1: (2, 0), 2: (0, 1)}
AXIS_WORDS = {0: "across", 1: "front to back", 2: "up"}


def gap():
    return float(calibrate.current()["fit"])


def _to_plane(axis):
    """A turn that brings this axis to point up, so a cut face can be looked at as a flat shape (u, v)."""
    u, v = ACROSS[axis]
    m = np.zeros((3, 4))
    m[0, u] = m[1, v] = m[2, axis] = 1.0
    return m


def _from_plane(axis):
    m = _to_plane(axis)
    back = np.zeros((3, 4))
    back[:, :3] = m[:, :3].T
    return back


def section(solid, axis, pos):
    """The shape of the model where a cut at `pos` along `axis` goes through it, as seen looking down the axis."""
    return solid.transform(_to_plane(axis)).slice(float(pos)).simplify(0.02)


def deepest(cs):
    """The spot furthest inside a flat shape (shrink it until it nearly vanishes) and how far in that is."""
    b = cs.bounds()
    inside, outside = 0.0, max(b[2] - b[0], b[3] - b[1]) / 2.0 + 1.0
    last = cs
    while outside - inside > 0.2:                     # halve the gap each time, always shrinking the first shape
        d = (inside + outside) / 2.0
        nxt = cs.offset(-d, ROUND, 2.0, 24)
        if nxt.is_empty() or nxt.area() < 1e-4:
            outside = d
        else:
            inside, last = d, nxt
    depth = inside
    parts = last.decompose()
    best = max(parts, key=lambda c: c.area()) if parts else last
    pb = best.bounds()
    return ((pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0), depth


def peg_spots(region, r):
    """Where pegs go on one cut face: one in the deepest spot, or two apart on a long face."""
    inner = region.offset(-(r + gap() + WALL), ROUND, 2.0, 24)
    if inner.is_empty() or inner.area() < 0.05:
        return []
    spots = []
    for part in inner.decompose():
        if part.area() < 0.05:
            continue
        pts = np.array([q for poly in part.to_polygons() for q in poly], dtype=float)
        mid = pts.mean(axis=0)
        w, vecs = np.linalg.eigh(np.cov((pts - mid).T) + np.eye(2) * 1e-9)
        main = vecs[:, int(np.argmax(w))]
        along = (pts - mid) @ main
        length = float(along.max() - along.min())
        if length > 6 * r + 24:                                          # a long face: two pegs stop it twisting
            ang = math.degrees(math.atan2(main[1], main[0]))
            flat = part.translate((-mid[0], -mid[1])).rotate(-ang)
            big = length * 2 + 100
            halves = [flat ^ CS.square((big, big)).translate((-big, -big / 2)), flat ^ CS.square((big, big)).translate((0, -big / 2))]
            for h in halves:
                if not h.is_empty() and h.area() > 0.05:
                    (x, y), _ = deepest(h)
                    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                    spots.append((mid[0] + x * c - y * s, mid[1] + x * s + y * c))
        else:
            spots.append(deepest(part)[0])
    return spots


def letter_name(n):
    letters = string.ascii_uppercase
    return letters[n] if n < 26 else letters[n // 26 - 1] + letters[n % 26]


def _letter_mark(region, spots, keep_clear, n):
    """The flat shape of a matching letter for a cut face, kept clear of the pegs, or None if there's no room."""
    room = region.offset(-1.5, ROUND, 2.0, 24)
    for x, y in spots:
        room = room - CS.circle(keep_clear, 32).translate((x, y))
    if room.is_empty():
        return None
    (x, y), depth = deepest(room)
    size = min(10.0, depth * 1.2)
    if size < 3.5:
        return None
    try:
        mark = text2d.text_shape(letter_name(n), "Arial Black", size)
    except Exception:
        return None
    mark = mark.translate((x, y))
    return mark if (mark - room).area() < 0.02 * max(mark.area(), 1e-6) else None


def _cutters(s, cuts, solid):
    """Everything to take away from or add to the pieces at each cut: holes, pins and letters, all in place.
    Returns (take_away [(solid, axis, pos, side)], pins [solid], pegs needed, notes, letters used).
    side +1 is the piece above (or right of, or behind) the cut, -1 the one before it."""
    r = s["peg_d"] / 2.0
    half = s["peg_len"] / 2.0
    hole_r = r + gap()
    take, pins, pegs, skipped, n_mark = [], [], 0, 0, 0
    for axis, pos, (lo_u, hi_u), (lo_v, hi_v) in cuts:
        sec = section(solid, axis, pos)
        back = _from_plane(axis)
        for cell in _cells(lo_u, hi_u, lo_v, hi_v):
            for region in (sec ^ cell).decompose():
                if region.area() < 1.0:
                    continue
                spots = peg_spots(region, r) if s["join"] != "none" else []
                kept = []
                for x, y in spots:
                    deep = half + (1.0 if s["join"] == "pins" else 0.5)         # a pin's rounded tip needs a little more room
                    hole_lo = M.cylinder(deep + 0.2, hole_r, hole_r, 32).translate((0, 0, -0.2))   # from just past the face into the piece above
                    hole_hi = hole_lo.mirror((0, 0, 1))
                    if s["join"] == "pegs":
                        want = [hole_lo.translate((x, y, pos)), hole_hi.translate((x, y, pos))]
                    else:
                        want = [hole_lo.translate((x, y, pos))]
                    need = [w.transform(back) for w in want]
                    pin = None
                    if s["join"] == "pins":                                    # the pin stands on the piece below the cut
                        pin = M.cylinder(half + 1.0, r, r, 32).translate((x, y, pos - 1.0))
                        tip = M.cylinder(0.6, r, r - 0.5, 32).translate((x, y, pos + half))
                        pin = (pin + tip).transform(back)
                        probe = M.cylinder(half + 0.5, r, r, 32).translate((x, y, pos - half - 0.5)).transform(back)
                        need.append(probe)
                    if any((w - solid).volume() > 0.03 * w.volume() for w in need):
                        skipped += 1                                           # too close to the outside: the hole would show
                        continue
                    kept.append((x, y))
                    for w, side in zip(want, (+1, -1)):
                        take.append((w.transform(back), axis, pos, side))
                    if pin is not None:
                        pins.append(pin)
                    pegs += 1
                if s["letters"]:
                    mark = _letter_mark(region, kept, hole_r + 1.5, n_mark)
                    if mark is not None:
                        n_mark += 1
                        # read the right way round on both faces: the face above is seen from below, so it is mirrored
                        below = mark.extrude(ENGRAVE + 0.2).translate((0, 0, pos - ENGRAVE))
                        above = mark.mirror((1, 0)).translate((2 * _cx(mark), 0)).extrude(ENGRAVE + 0.2).translate((0, 0, pos - 0.2))
                        take.append((below.transform(back), axis, pos, -1))
                        take.append((above.transform(back), axis, pos, +1))
    notes = []
    if skipped:
        notes.append(f"{skipped} peg spot{'s were' if skipped != 1 else ' was'} left out because the model is too thin there for a hole that doesn't show.")
    return take, pins, pegs, notes, n_mark


def _cx(cs):
    b = cs.bounds()
    return (b[0] + b[2]) / 2.0


def _cells(lo_u, hi_u, lo_v, hi_v):
    """Square patches of a cut face between the cuts going the other ways (a peg can't sit on another cut)."""
    out = []
    for a, b in zip(lo_u, hi_u):
        for c, d in zip(lo_v, hi_v):
            out.append(CS.square((b - a, d - c)).translate((a, c)))
    return out


def plan_cuts(size, lo, bed, how, layers):
    """How many pieces each way, and where the cuts go."""
    usable = [bed[0] - EDGE, bed[1] - EDGE, bed[2] - 1.0]
    n = [max(1, math.ceil(size[k] / usable[k] - 1e-9)) for k in range(3)]
    if how == "layers":
        n[2] = max(n[2], int(layers))
    return n, [[lo[k] + size[k] * j / n[k] for j in range(1, n[k])] for k in range(3)]


def _spans(lo, hi, at):
    edges = [lo - 1.0] + list(at) + [hi + 1.0]
    return edges[:-1], edges[1:]


def model_splitter(s, output, folder=None, bed=None):
    made = Made()
    bed = tuple(bed or (256.0, 256.0, 256.0))
    try:
        solid = sized(s, folder)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    b = solid.bounding_box()
    lo, hi = np.array(b[:3]), np.array(b[3:])
    size = hi - lo
    made.notes.append(f"The {models.title_of(s['model'])} is {models.size_words(solid)}.")
    if s["cut"] == "two":
        return _two_made(s, solid, bed, made)
    n, at = plan_cuts(size, lo, bed, s["cut"], s["pieces"])

    # the cuts, each with the patches of its face between the other cuts
    cuts = []
    for axis in range(3):
        u, v = ACROSS[axis]
        su, sv = _spans(lo[u], hi[u], at[u]), _spans(lo[v], hi[v], at[v])
        for pos in at[axis]:
            cuts.append((axis, pos, su, sv))

    # slice it up
    pieces = [solid]
    for axis in range(3):
        normal = [0.0, 0.0, 0.0]
        normal[axis] = 1.0
        for pos in at[axis]:
            nxt = []
            for p in pieces:
                above, below = p.split_by_plane(normal, pos)
                nxt += [q for q in (below, above) if not q.is_empty()]
            pieces = nxt
    bits = [c for p in pieces for c in p.decompose()]
    crumbs = [c for c in bits if c.volume() < 2.0]
    bits = [c for c in bits if c.volume() >= 2.0]
    if crumbs:
        made.notes.append(f"{len(crumbs)} tiny crumb{'s' if len(crumbs) != 1 else ''} left by the cuts {'were' if len(crumbs) != 1 else 'was'} dropped.")

    take, pins, pegs, more, marks = _cutters(s, cuts, solid) if len(bits) > 1 else ([], [], 0, [], 0)
    made.notes += more

    # holes, letters and pins on each piece
    finished = []
    for bit in bits:
        bb = np.array(bit.bounding_box())
        mine = [c for c, axis, pos, side in take if _on_side(bb, axis, pos, side) and _overlaps(bb, c.bounding_box())]
        if mine:
            bit = bit - M.batch_boolean(mine, manifold3d.OpType.Add)
        for pin in pins:
            pb = pin.bounding_box()
            if _overlaps(bb, pb) and (bit ^ pin).volume() > 0.5:
                bit = bit + pin
        finished.append(bit)
    finished.sort(key=lambda c: (round(c.bounding_box()[2], 1), c.bounding_box()[1], c.bounding_box()[0]))

    # the pegs, each with a flat side to print on
    peg = None
    if s["join"] == "pegs" and pegs:
        r, L = s["peg_d"] / 2.0, s["peg_len"]
        prof = [(0, 0), (r - 0.4, 0), (r, 0.4), (r, L - 0.4), (r - 0.4, L), (0, L)]
        peg = CS([prof]).revolve(40).rotate((0, 90, 0))                  # lying along x
        flat = r * 0.3
        peg = (peg ^ M.cube((L + 2, 2 * r + 2, 2 * r), True).translate((L / 2, 0, -r + flat + r))).translate((0, 0, r - flat))
        pb = peg.bounding_box()
        peg = peg.translate((-pb[0], -(pb[1] + pb[4]) / 2, -pb[2]))

    # how it shows: the pieces where they belong, pulled a little apart
    made.preview = []
    for i, bit in enumerate(finished):
        bb = bit.bounding_box()
        mid = np.array([(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2])
        cell = [sum(1 for c in at[k] if c < mid[k]) for k in range(3)]
        push = [(cell[0] - (n[0] - 1) / 2) * 8.0, (cell[1] - (n[1] - 1) / 2) * 8.0, cell[2] * 8.0]
        made.preview.append((1 + i % 6, bit.translate(tuple(push)), f"piece {i + 1}"))

    # onto plates
    items = [{"id": f"piece {i + 1}", "solids": [bit.translate((0, 0, -bit.bounding_box()[2]))], "qty": 1,
              "colored": [(s["slot"], bit.translate((0, 0, -bit.bounding_box()[2])))]} for i, bit in enumerate(finished)]
    if peg is not None:
        spare = pegs + 2
        items.append({"id": "peg", "solids": [peg], "qty": spare, "colored": [(s["peg_slot"], peg)]})
    plates = project.pack(items, bed)
    made.plates = []
    for k, plate in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in plate["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for plate in made.plates for o in plate["objects"] for part in o["parts"]]

    # what to tell you
    if len(finished) == 1:
        made.notes.append("It fits your printer in one piece, so nothing was cut. Make it bigger, or choose layers, to cut it.")
    else:
        ways = ", ".join(f"{n[k]} {AXIS_WORDS[k]}" for k in range(3) if n[k] > 1)
        made.notes.append(f"Cut into {len(finished)} pieces ({ways}), on {len(plates)} plate{'s' if len(plates) != 1 else ''}.")
        if s["join"] == "pegs" and pegs:
            made.notes.append(f"{pegs} peg{'s' if pegs != 1 else ''} join the pieces (2 spares are on the plate). Push a peg into a hole, "
                              "put glue on the faces and press the matching piece on.")
        elif s["join"] == "pins" and pegs:
            made.notes.append(f"{pegs} pin{'s' if pegs != 1 else ''} stand on the pieces and drop into holes in the next piece. Glue the faces.")
        if marks:
            made.notes.append("Faces that go together have the same letter on them.")
        made.notes.append(f"Peg holes are {gap():g} mm bigger all round than the pegs (your push-fit gap); that stays the same whatever size the model is.")
    made.notes.append("Your model file isn't changed: these are new files.")
    too_tall = [i + 1 for i, bit in enumerate(finished) if bit.bounding_box()[5] - bit.bounding_box()[2] > bed[2] + 1e-6]
    if too_tall:
        made.warnings.append("Some pieces are still taller than your printer. Choose more layers.")
    return made


def sized(s, folder):
    """The chosen model at the chosen size, standing in the middle of the bed."""
    solid = models.load(s["model"], folder)
    b = solid.bounding_box()
    size = np.array([b[3] - b[0], b[4] - b[1], b[5] - b[2]])
    if s["size_by"] != "keep":
        k = s["size"] / (size[2] if s["size_by"] == "height" else size.max())
        solid = solid.scale((k, k, k))
    b = solid.bounding_box()
    return solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))


COLOUR_WAYS = {"bands": "Bands of colour up the model", "top": "A different colour on top (like snow on a mountain)",
               "halves": "Left and right halves", "front_back": "Front and back halves"}


def colour_splitter(s, output, folder=None, bed=None):
    """Split a model into a part for each filament, ready for a colour 3MF (AMS and the like)."""
    made = Made()
    try:
        solid = sized(s, folder)
    except (ValueError, repair.RepairFailed) as e:
        made.warnings.append(str(e))
        return made
    b = solid.bounding_box()
    made.notes.append(f"The {models.title_of(s['model'])} is {models.size_words(solid)}.")
    way = s["way"]
    if way == "bands":
        n = int(s["bands"])
        cuts = [b[2] + (b[5] - b[2]) * j / n for j in range(1, n)]
        mine = sorted({round(float(x), 2) for x in re.findall(r"\d+(?:\.\d+)?", str(s["lines"]).replace(",", " "))})
        if mine:
            inside = [h for h in mine if b[2] + 0.5 < h < b[5] - 0.5][:7]
            if len(inside) < len(mine):
                made.notes.append(f"Heights above the top ({b[5] - b[2]:.0f} mm) or at the very bottom were left out.")
            if inside:
                cuts, n = inside, len(inside) + 1
        normal, slots = (0.0, 0.0, 1.0), [1 + (j % 8) for j in range(n)]
        names = [f"band {j + 1}" for j in range(n)]
    elif way == "top":
        cuts = [b[5] - (b[5] - b[2]) * s["top_pct"] / 100.0]
        normal, slots, names = (0.0, 0.0, 1.0), [s["body_slot"], s["top_slot"]], ["body", "top"]
    else:
        axis = 0 if way == "halves" else 1
        mid = (b[axis] + b[axis + 3]) / 2.0
        cuts, normal = [mid], tuple(1.0 if k == axis else 0.0 for k in range(3))
        slots = [s["body_slot"], s["top_slot"]]
        names = ["left", "right"] if way == "halves" else ["front", "back"]
    parts, rest = [], solid
    for c in cuts:
        above, below = rest.split_by_plane(normal, c)
        parts.append(below)
        rest = above
    parts.append(rest)
    for slot, part, name in zip(slots, parts, names):
        made.add(slot, part, name)
    made.notes.append("It prints as one model with a part for each colour: in Bambu Studio or OrcaSlicer open the 3MF and each "
                      "part already has its filament.")
    if way == "bands":
        made.notes.append(f"{len(parts)} bands on filaments 1 to {len(parts)} from the bottom up, changing at "
                          + ", ".join(f"{c - b[2]:.0f}" for c in cuts) + " mm.")
    if any(p.is_empty() for p in parts):
        made.warnings.append("One of the colours has nothing in it. Move the line, or use fewer bands.")
    return made


# ----------------------------------------------------------------------------
# In two where you choose: a head off at the neck, with a cut that can tilt with the neck and follow the model's own
# lines (from the owner's Video 36: a seam hidden under a collar, a hidden tapered plug)
# ----------------------------------------------------------------------------
WHERE = {"neck": "At the neck (found for you)", "height": "At a height I choose"}
SHAPES = {"follow": "Follow the model's lines (hides the seam)", "across": "Straight, square to the neck",
          "level": "Straight and level"}
TWO_JOINS = {"key": "A hidden plug (lines itself up)", "none": "Nothing (just glue)"}
SEAM_BAND = 5.0             # how far (mm) a seam may wander up or down to find a line in the model
STEEP = 65.0                # the inside of a following cut rises to the seam this steeply, so the top piece prints flat


def find_neck(solid, lo=0.45, hi=0.92):
    """The height where the model pinches in most with something wider just above it and just below it (a figure's neck
    between its head and shoulders)."""
    b = solid.bounding_box()
    H = b[5] - b[2]
    zs = np.arange(b[2] + lo * H, b[2] + hi * H, max(0.5, H / 300))
    area = np.array([solid.slice(float(z)).area() for z in zs])
    if not len(area) or area.max() <= 0:
        return float(b[2] + 0.75 * H)
    win = max(3, int(len(zs) * 0.12))
    best, at = None, zs[len(zs) // 2]
    for i in range(1, len(zs) - 1):
        if area[i] <= 0:
            continue
        score = area[i] / min(area[i + 1:i + win + 1].max(), area[max(0, i - win):i].max())
        if best is None or score < best:
            best, at = score, zs[i]
    return float(at)


def _centre_at(solid, z):
    sec = solid.slice(float(z))
    if sec.is_empty():
        return None
    (x, y), _ = deepest(max(sec.decompose(), key=lambda c: c.area()))
    return np.array([x, y, z])


def _lean(solid, z0, reach=7.0, most=40.0):
    """A turn that stands the neck upright about its middle at z0 (and its undo): from the middle of the slice a little
    below to the middle a little above. Small leans are left level."""
    a, b, mid = _centre_at(solid, z0 - reach), _centre_at(solid, z0 + reach), _centre_at(solid, z0)
    same = np.eye(4)[:3]
    if a is None or b is None or mid is None:
        return same, same
    v = (b - a) / np.linalg.norm(b - a)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, v[2]))))
    if ang < 4.0:
        return same, same
    axis = np.cross(v, [0, 0, 1.0])
    axis /= np.linalg.norm(axis)
    t = math.radians(min(ang, most))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    return np.hstack([R, (mid - R @ mid).reshape(3, 1)]), np.hstack([R.T, (mid - R.T @ mid).reshape(3, 1)])


def _first_exit(polys, c, dirs):
    """For each direction from point c: how far until an outline is first crossed (inf if never)."""
    out = np.full(len(dirs), np.inf)
    for poly in polys:
        a = np.asarray(poly, float) - c
        e = np.roll(a, -1, axis=0) - a
        for k, d in enumerate(dirs):
            den = e[:, 0] * d[1] - e[:, 1] * d[0]
            ok = np.abs(den) > 1e-12
            safe = np.where(ok, den, 1.0)
            s = np.where(ok, (a[:, 1] * d[0] - a[:, 0] * d[1]) / safe, -1.0)
            t = np.where(ok, (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / -safe, -1.0)
            hit = ok & (s >= 0) & (s <= 1) & (t > 1e-9)
            if hit.any():
                out[k] = min(out[k], float(t[hit].min()))
    return out


def _seam(solid, z0, band=SEAM_BAND, n=96):
    """Where a seam hides near z0 (the model stood upright along its neck): all round, the height within +-band where the
    outside steps in or out sharply (the top of a collar, under a chin or a brim), just on the narrow side, kept to a smooth
    ring (a tilt and one gentle wave). Returns (centre, angles, seam heights, radius at the seam)."""
    c = _centre_at(solid, z0)[:2]
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    dirs = np.column_stack([np.cos(th), np.sin(th)])
    zs = np.arange(z0 - band + 0.13, z0 + band + 1e-6, 0.5)          # (never exactly on a flat face of the model)
    R = np.full((len(zs), n), np.inf)
    for i, z in enumerate(zs):
        sec = solid.slice(float(z))
        if not sec.is_empty():
            R[i] = _first_exit(sec.to_polygons(), c, dirs)
    finite = np.isfinite(R)
    widest = np.nanmax(np.where(finite, R, np.nan)) if finite.any() else 1.0
    Rc = np.where(finite, R, widest * 2)
    top = np.maximum(Rc.max(axis=0, keepdims=True), 1e-6)
    step = np.zeros_like(Rc)
    step[2:-2] = np.abs(Rc[4:] - Rc[:-4])
    cost = Rc / top - 0.9 * np.minimum(1.0, step / (0.12 * top)) + 0.15 * np.abs(zs - z0)[:, None] / band
    m = len(zs)
    jump = 1.2 * np.abs(np.arange(m)[:, None] - np.arange(m)[None, :]) / (2 * band)
    acc, back = cost[:, 0].copy(), []
    for k in list(range(1, n)) + list(range(n)):                    # round twice, so the ring closes up
        tot = acc[None, :] + jump
        arg = tot.argmin(axis=1)
        acc = tot[np.arange(m), arg] + cost[:, k]
        back.append(arg)
    idx = np.zeros(len(back) + 1, dtype=int)
    idx[-1] = int(acc.argmin())
    for j in range(len(back) - 1, -1, -1):
        idx[j] = back[j][idx[j + 1]]
    f = np.zeros(n)
    f[(np.arange(n) + n) % n] = zs[idx[-n:]]
    for j in range(n):                                                # onto the narrow side of the step
        i = int(np.argmin(np.abs(zs - f[j])))
        up_r, down_r = Rc[min(i + 3, m - 1), j], Rc[max(i - 3, 0), j]
        f[j] += -1.2 if down_r < up_r else (1.2 if up_r < down_r else 0.0)
    A = np.column_stack([np.ones(n), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)])
    f = np.clip(A @ np.linalg.lstsq(A, f, rcond=None)[0], z0 - band, z0 + band)
    rr = np.array([np.interp(f[j], zs, Rc[:, j]) for j in range(n)])
    return c, th, f, rr


def _cutter(solid, c, th, f, rr):
    """The space below a following cut, made round the neck: flat at the seam's lowest height in the middle, rising steeply
    to the seam at the outside, then level out past the model."""
    b = solid.bounding_box()
    zmin, zbot = float(f.min()), b[2] - 5.0
    big = 2.0 * max(b[3] - b[0], b[4] - b[1]) + 50.0
    ok = np.isfinite(rr)
    r = np.where(ok, rr, np.median(rr[ok]) if ok.any() else 10.0)
    A = np.column_stack([np.ones(len(th))] + [g(k * th) for k in (1, 2, 3) for g in (np.cos, np.sin)])
    r = A @ np.linalg.lstsq(A, r, rcond=None)[0]
    r0 = np.maximum(0.0, r - (f - zmin) / math.tan(math.radians(STEEP)) - 0.4)
    n, (cx, cy) = len(th), (float(c[0]), float(c[1]))

    def ring(rad, z):
        return np.column_stack([cx + rad * np.cos(th), cy + rad * np.sin(th), z])
    verts = np.vstack([ring(r0, np.full(n, zmin)), ring(r + 0.4, f), ring(np.full(n, big), f), ring(np.full(n, big), np.full(n, zbot)),
                       np.array([[cx, cy, zmin], [cx, cy, zbot]])])
    faces = []
    for k in range(n):
        k2 = (k + 1) % n
        faces.append((4 * n, k, k2))
        for j in range(3):
            a, b2, c2, d = j * n + k, j * n + k2, (j + 1) * n + k, (j + 1) * n + k2
            faces += [(a, c2, b2), (b2, c2, d)]
        faces.append((4 * n + 1, 3 * n + k2, 3 * n + k))
    faces = np.array(faces)
    for tris in (faces, faces[:, ::-1]):
        cut = M(manifold3d.Mesh(vert_properties=verts.astype(np.float32), tri_verts=tris.astype(np.uint32)))
        if not cut.is_empty() and cut.volume() > 0:
            return cut, zmin
    raise ValueError("I couldn't work out a cut there. Try a straight cut.")


def _two_halves(solid, cut, c, z_top):
    """Cut cleanly in two: the body is the biggest part below the cut, the top piece the part above it joined to the neck.
    Bits the cut clips off go back to the piece they touch: a tail tip or a raised arm to the body, an ear hanging below
    the seam to the head."""
    below = sorted((solid ^ cut).decompose(), key=lambda q: -q.volume())
    above = (solid - cut).decompose()
    probe = M.cylinder(3.0, 1.2, 1.2, 16).translate((float(c[0]), float(c[1]), z_top + 0.6))
    heads = [q for q in above if (q ^ probe).volume() > 1e-3]
    if not below or not heads:
        return None, None
    body, head = [below[0]], list(heads)
    for q in sorted(below[1:] + [q for q in above if not any(q is h for h in heads)], key=lambda q: -q.volume()):
        if q.volume() < 0.5:
            continue
        (head if min(q.min_gap(h, 1.0) for h in head) < min(q.min_gap(b, 1.0) for b in body) else body).append(q)
    join = lambda parts: M.batch_boolean(parts, manifold3d.OpType.Add) if len(parts) > 1 else parts[0]   # noqa: E731
    return join(body), join(head)


def _key(lower, upper, at_z, region):
    """A hidden tapered plug standing on the lower piece's flat cut and a socket in the top piece, your push fit bigger
    all round. Returns (lower, upper, words) - unchanged with a reason if there's no room."""
    if region is None or region.is_empty():
        return lower, upper, "There was no room inside the cut for a plug, so the pieces are just glued."
    (x, y), depth = deepest(region)
    g = gap()
    r = min(7.0, depth * 0.5)
    while r >= 2.2:
        L = min(14.0, max(6.0, r * 2.2))
        tip = r * 0.65
        plug = M.cylinder(L, r, tip, 48).translate((x, y, at_z - 0.6))
        socket = M.cylinder(L + 0.4, r + g, tip + g, 48).translate((x, y, at_z - 0.6))
        socket = socket + M.cylinder(tip + g, tip + g, 0.01, 48).translate((x, y, at_z - 0.2 + L))    # a pointed roof: no bridge
        room = M.cylinder(L + 2.0, r + g + 1.6, tip + g + 1.6, 48).translate((x, y, at_z))
        if (room - upper).volume() < 0.02 * room.volume():
            return (lower + plug), (upper - socket), (f"A tapered plug {2 * r:.0f} mm across and {L:.0f} mm long stands on the "
                                                       f"lower piece and drops into a socket in the top piece ({g:g} mm bigger all "
                                                       "round, your push fit). It only goes in one way up, straight.")
        r *= 0.8
    return lower, upper, "The neck is too thin for a hidden plug, so the pieces are just glued (a thin neck is fine glued)."


def _in_two(s, solid):
    """Cut it in two where asked. Returns (pieces as they stand, pieces as they print, notes, warnings)."""
    b = solid.bounding_box()
    z0 = find_neck(solid) if s["where"] == "neck" else b[2] + (b[5] - b[2]) * float(s["height_pct"]) / 100.0
    notes, warn = [], []
    same = np.eye(4)[:3]
    fwd, back = (_lean(solid, z0) if s["shape"] in ("across", "follow") else (same, same))
    up = solid.transform(fwd)                                        # stood upright along the neck
    tilted = not np.allclose(fwd, same)
    if s["shape"] == "follow":
        c, th, f, rr = _seam(up, z0)
        cut, zmin = _cutter(up, c, th, f, rr)
        lower, upper = _two_halves(up, cut, c, float(f.max()))
        wander = float(f.max() - f.min())
        notes.append("The cut follows the model's own lines" + (f", rising and falling {wander:.0f} mm round it" if wander >= 1 else "")
                     + (", square to the way the neck leans" if tilted else "") + ", so the seam hides in a crease. Inside, it "
                     "is flat, so the top piece still stands flat on the bed.")
    else:
        half = M.cube((1e4, 1e4, 1e4), True).translate((0, 0, z0 - 5e3))
        c = _centre_at(up, z0)
        c = c[:2] if c is not None else np.array([(b[0] + b[3]) / 2, (b[1] + b[4]) / 2])
        zmin = z0
        lower, upper = _two_halves(up, half, c, z0)
        notes.append("A straight cut" + (", square to the way the neck leans." if tilted else ", level."))
    if lower is None or upper is None or upper.is_empty():
        return None, None, [], ["The cut there doesn't make two pieces. Choose another height."]
    if s["join2"] == "key":
        flat = up.slice(zmin + 0.05)
        cc = CS.circle(0.8, 16).translate((float(c[0]), float(c[1])))
        mine = [q for q in flat.decompose() if not (q ^ cc).is_empty()] or flat.decompose()
        region = mine[0] if mine else None
        if region is not None and s["shape"] == "follow":                 # only the flat middle of a following cut
            inner = float(np.min(rr[np.isfinite(rr)])) if np.isfinite(rr).any() else 10.0
            region = region ^ CS.circle(max(1.0, inner - SEAM_BAND), 64).translate((float(c[0]), float(c[1])))
        lower, upper, words = _key(lower, upper, zmin, region)
        notes.append(words)
    lower_s, upper_s = lower.transform(back), upper.transform(back)
    # to print: the body as it stands; the top piece on its flat cut (turned so the cut lies on the bed)
    ub = upper.bounding_box()
    upper_print = upper.translate((0, 0, -zmin))
    if ub[2] < zmin - 0.05:                                          # (an ear or hair hanging below the cut)
        upper_print = upper.rotate((180, 0, 0))
        notes.append("The top piece hangs below its cut (ears or hair), so it prints upside down: it may need supports.")
    return [lower_s, upper_s], [lower_s, upper_print], notes, warn


def _two_made(s, solid, bed, made):
    """The Model splitter's "in two, where I choose": the pieces, pulled apart in the picture, packed onto plates."""
    try:
        stand, prints, notes, warn = _in_two(s, solid)
    except ValueError as e:
        made.warnings.append(str(e))
        return made
    made.notes += notes
    made.warnings += warn
    if stand is None:
        return made
    lower, upper = stand
    lb, ub = np.array(lower.bounding_box()), np.array(upper.bounding_box())
    d = (ub[:3] + ub[3:]) / 2 - (lb[:3] + lb[3:]) / 2
    d = d / max(np.linalg.norm(d), 1e-6) * 14.0
    made.preview = [(1, lower, "body"), (2, upper.translate(tuple(d)), "top piece")]
    items = []
    for name, part in (("body", prints[0]), ("top piece", prints[1])):
        part = part.translate((0, 0, -part.bounding_box()[2]))
        items.append({"id": name, "solids": [part], "qty": 1, "colored": [(s["slot"], part)]})
    plates = project.pack(items, bed)
    made.plates = []
    for k, plate in enumerate(plates):
        objs = [{"name": c["name"], "parts": [(slot, sol, c["name"]) for slot, sol in c["colored"]]} for c in plate["colored"]]
        made.plates.append({"id": f"plate{k + 1}", "title": f"Plate {k + 1}", "objects": objs})
    made.solids = [part for plate in made.plates for o in plate["objects"] for part in o["parts"]]
    made.notes.append(f"Cut in two: the body, and the top piece standing on its flat cut, on {len(plates)} plate"
                      f"{'s' if len(plates) != 1 else ''}. Glue the faces (a dab on the plug too) and press them together.")
    made.notes.append("Your model file isn't changed: these are new files.")
    if any(it["solids"][0].bounding_box()[5] > bed[2] + 1e-6 for it in items):
        made.warnings.append("A piece is still taller than your printer. Make the model smaller, or cut it into layers.")
    return made


def _on_side(bb, axis, pos, side):
    return bb[axis] >= pos - 0.01 if side > 0 else bb[axis + 3] <= pos + 0.01


def _overlaps(a, b):
    return all(a[k] <= b[k + 3] + 0.01 and b[k] <= a[k + 3] + 0.01 for k in range(3))


TEMPLATES = {
    "model_splitter": {
        "title": "Model splitter", "group": GROUP, "outputs": ["3d"], "build": model_splitter, "needs_folder": True,
        "about": "Make a model any size, even life size, and cut it into pieces that fit your printer, with pegs to line them up.",
        "fields": [F("model", "Model", "model", "sample:pup"),
                   CHOICE("size_by", "Size it by", "height", SIZE_BY),
                   when(MM("size", "Make it this big", 220, 10, 3000, step=5), size_by=["height", "longest"]),
                   CHOICE("cut", "Cut it", "bed", CUTS),
                   when(F("pieces", "How many layers", "number", 3, min=2, max=20, step=1), cut=["layers"]),
                   when(CHOICE("where", "Where to cut", "neck", WHERE), cut=["two"]),
                   when(F("height_pct", "How far up (% of its height)", "number", 75, min=5, max=95, step=1), cut=["two"], where=["height"]),
                   when(CHOICE("shape", "The cut", "follow", SHAPES), cut=["two"]),
                   when(CHOICE("join2", "Join the two pieces with", "key", TWO_JOINS), cut=["two"]),
                   when(CHOICE("join", "Join the pieces with", "pegs", JOINS), cut=["bed", "layers"]),
                   when(MM("peg_d", "Peg thickness", 5, 2, 12, step=0.5), join=["pegs", "pins"], cut=["bed", "layers"]),
                   when(MM("peg_len", "Peg length", 12, 4, 30, step=1), join=["pegs", "pins"], cut=["bed", "layers"]),
                   when(CHECK("letters", "Matching letters on the faces that go together", True), cut=["bed", "layers"]),
                   SLOT("slot", "Colour", 1), when(SLOT("peg_slot", "Peg colour", 2), join=["pegs"], cut=["bed", "layers"])],
    },
    "colour_splitter": {
        "title": "Colour splitter", "group": GROUP, "outputs": ["3d"], "build": colour_splitter, "needs_folder": True,
        "about": "Print a one-colour model in several colours: bands up it, a different colour on top, or two halves.",
        "fields": [F("model", "Model", "model", "sample:pup"),
                   CHOICE("size_by", "Size it by", "height", SIZE_BY),
                   when(MM("size", "Make it this big", 150, 10, 3000, step=5), size_by=["height", "longest"]),
                   CHOICE("way", "Colours", "top", COLOUR_WAYS),
                   when(F("bands", "How many bands", "number", 3, min=2, max=8, step=1), way=["bands"]),
                   when(F("lines", "Or change colour at these heights (mm from the bottom, like 20, 45)", "text", ""), way=["bands"]),
                   when(F("top_pct", "How much is the top colour (%)", "number", 30, min=2, max=98, step=1), way=["top"]),
                   when(SLOT("body_slot", "Main colour", 1), way=["top", "halves", "front_back"]),
                   when(SLOT("top_slot", "Second colour", 2), way=["top", "halves", "front_back"])],
    },
}


def _join_library():
    makers.TEMPLATES.update(TEMPLATES)
    if GROUP not in makers.GROUPS:
        at = makers.GROUPS.index("Laser only") if "Laser only" in makers.GROUPS else len(makers.GROUPS)
        makers.GROUPS.insert(at, GROUP)


_join_library()
