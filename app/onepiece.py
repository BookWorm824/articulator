"""Articulator - one piece unless there's a reason.

Every build prints as one solid piece when it fits the bed and prints without supports trapped
inside it. It is split only when at least one of these is true:
  1. it is bigger than the bed;
  2. one piece would need supports that can't be taken out (under a roof, inside the building);
  3. the set is marked modular;
  4. a part has its own colour and painting it in place would waste a lot of purge filament
     (only when the recipe says split_colours: yes - otherwise the grams are shown so the owner
     can decide).
This module decides, from the real shapes, and says why in one plain line per piece.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

OVERHANG_DEG = 45.0       # a surface leaning out further than this from upright needs support under it
BED_MM = 0.3              # surfaces this close to the bed rest on it and need nothing
ENCLOSED = 0.85           # share of feelers that must hit the part for a spot to count as shut in
TRAPPED_MM2 = 25.0        # less trapped support than this (a few specks) is ignored
ROOM_MM = 2.0             # a space narrower than this (a slit between panels, a joint's gap) is not a room a support would stand in
LAYER_MM = 0.2            # layer height used to count colour changes
PLA_G_PER_MM3 = 1.24e-3
GUESS_FLUSH_MM3 = (90.0, 900.0)    # my own range when Bambu Studio's table isn't on this computer: light-to-dark .. dark-to-light
SAMPLES = 4000            # overhang spots tried for "trapped", picked by area
FEELERS = None            # set on first use


# ----------------------------------------------------------------------------
# Purge filament between colours
# ----------------------------------------------------------------------------
_flush = None


def _flush_table():
    """Bambu Studio's own purge volumes between its standard colours, read from where it is installed: (colours, matrix) or None."""
    global _flush
    if _flush is None:
        _flush = False
        for folder in (r"C:\Program Files\Bambu Studio", r"C:\Program Files (x86)\Bambu Studio"):
            f = Path(folder) / "resources" / "flush" / "flush_data_standard.txt"
            if not f.exists():
                continue
            lines = f.read_text(encoding="utf-8", errors="ignore").split("\n")
            try:
                colours = lines[1].split()
                table = {}
                for line in lines[3:]:
                    bits = line.split()
                    if len(bits) == 3:
                        table[(bits[0].upper(), bits[1].upper())] = float(bits[2])
                _flush = (colours, table)
            except (IndexError, ValueError):
                _flush = False
            break
    return _flush or None


def _rgb(hex_colour):
    t = hex_colour.lstrip("#")
    return np.array([int(t[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def flush_mm3(src, dst):
    """How much plastic changing from one colour to another purges, in cubic mm: Bambu Studio's figure for the nearest of its
    standard colours, or my own rough figure (dark to light costs most) if it isn't installed."""
    if src.lower() == dst.lower():
        return 0.0
    found = _flush_table()
    if found:
        colours, table = found

        def nearest(c):
            return min(colours, key=lambda k: float(((_rgb(k) - _rgb(c)) ** 2).sum())).upper()

        a, b = nearest(src), nearest(dst)
        if a != b and (a, b) in table:
            return table[(a, b)]
        if a == b:
            return GUESS_FLUSH_MM3[0]
    light = lambda c: float(_rgb(c) @ np.array([0.299, 0.587, 0.114])) / 255.0       # noqa: E731
    lo, hi = GUESS_FLUSH_MM3
    return lo + (hi - lo) * max(0.0, light(dst) - light(src))


def flush_source():
    return "Bambu Studio's own purge table" if _flush_table() else "my own rough figures (Bambu Studio's table wasn't found)"


def purge(colored, colours, layer=LAYER_MM):
    """Purge filament for printing coloured bodies [(filament number, solid)] together, standing as given: (grams, colour changes).
    colours: {filament number: "#rrggbb"}. Each layer prints its colours in the order that purges least, starting from the colour
    the layer before ended on."""
    from . import repair
    if len({s for s, _ in colored}) < 2:
        return 0.0, 0
    top = max(float(m.bounding_box()[5]) for _, m in colored)
    n = int(math.ceil(top / layer)) + 1
    present = {}
    for slot, solid in colored:
        v, f = repair.from_manifold(solid)
        if not len(f):
            continue
        z = v[f][:, :, 2]
        lo = np.clip((z.min(axis=1) / layer).astype(int), 0, n - 1)
        hi = np.clip((z.max(axis=1) / layer).astype(int), 0, n - 1)
        on = np.zeros(n + 1, dtype=int)
        np.add.at(on, lo, 1)
        np.add.at(on, hi + 1, -1)
        present[slot] = present.get(slot, np.zeros(n, dtype=bool)) | (np.cumsum(on)[:n] > 0)
    slots = sorted(present)
    cost = {(a, b): flush_mm3(colours.get(a, "#808080"), colours.get(b, "#808080")) for a in slots for b in slots}
    total, changes, last = 0.0, 0, None
    for i in range(n):
        here = [s for s in slots if present[s][i]]
        if not here:
            continue
        if len(here) <= 5:
            orders = itertools.permutations(here)
        else:                                                # many colours: start from the last one and go nearest-first
            order, left = [last if last in here else here[0]], set(here) - {last if last in here else here[0]}
            while left:
                nxt = min(left, key=lambda b: cost[(order[-1], b)])
                order.append(nxt)
                left.discard(nxt)
            orders = [tuple(order)]
        best = None
        for order in orders:
            c = (cost[(last, order[0])] if last is not None else 0.0) + sum(cost[(a, b)] for a, b in zip(order, order[1:]))
            if best is None or c < best[0]:
                best = (c, order)
        total += best[0]
        changes += sum(1 for a, b in zip(((last,) + best[1])[:-1], best[1]) if a is not None and a != b)
        last = best[1][-1]
    return total * PLA_G_PER_MM3, changes


# ----------------------------------------------------------------------------
# Which way up, does it fit, and would it trap supports?
# ----------------------------------------------------------------------------
def _feelers():
    global FEELERS
    if FEELERS is None:
        dirs = []
        for el in (0.0, -35.0, -70.0):                       # level, down a little, down a lot (supports stand on what is below)
            for az in range(0, 360, 30 if el == 0 else 45):
                a, e = math.radians(az), math.radians(el)
                dirs.append([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        dirs.append([0.0, 0.0, -1.0])
        for el in (35.0,):                                   # and a little up, so an open top lets a spot out
            for az in range(0, 360, 45):
                a, e = math.radians(az), math.radians(el)
                dirs.append([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        FEELERS = np.array(dirs)
    return FEELERS


def _turn_to_floor(d):
    """A rotation taking direction d to straight down."""
    a = np.asarray(d, dtype=float) / np.linalg.norm(d)
    b = np.array([0.0, 0.0, -1.0])
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def _mesh_of(solids):
    from . import joints
    v, f, _ = joints.merged(list(solids))
    return v, f


def look(verts, faces, rot, bed):
    """One way up: rotate, sit it on the bed, and measure. Returns {"fits", "size", "support", "trapped", "where", "rot"}."""
    from . import repair
    v = verts @ rot.T
    v = v - np.array([0.0, 0.0, v[:, 2].min()])
    size = np.ptp(v, axis=0)
    fits = size[2] <= bed[2] + 1e-6 and sorted(size[:2])[0] <= sorted(bed[:2])[0] + 1e-6 and sorted(size[:2])[1] <= sorted(bed[:2])[1] + 1e-6
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n = n / (2 * area[:, None] + 1e-12)
    low = tri[:, :, 2].max(axis=1) < BED_MM
    over = (n[:, 2] < -math.cos(math.radians(OVERHANG_DEG))) & ~low & (area > 1e-6)
    support = float((area[over] * -n[over, 2]).sum())
    out = {"fits": bool(fits), "size": [round(float(x), 1) for x in size], "support": round(support, 1), "trapped": 0.0, "where": None,
           "rot": rot.tolist()}
    idx = np.flatnonzero(over)
    if not len(idx):
        return out
    rng = np.random.default_rng(5)
    pick = rng.choice(idx, size=min(SAMPLES, len(idx)), replace=len(idx) < SAMPLES and False, p=area[idx] / area[idx].sum())
    pick = np.unique(pick)
    scale = area[idx].sum() / max(area[pick].sum(), 1e-9)
    _, caster = repair._ray_caster(v, faces)
    spot = tri[pick].mean(axis=1) + n[pick] * 0.05           # just below each overhanging surface, in the air
    down = np.tile([0.0, 0.0, -1.0], (len(spot), 1))
    reach = _reach(caster, spot, down)
    # a support here would stand on the part itself (not on the bed), and there is real room under it, not a slit
    keep = np.isfinite(reach) & (reach > ROOM_MM)
    inside = spot[keep]
    if not len(inside):
        return out
    feel = _feelers()
    o = np.repeat(inside, len(feel), axis=0)
    d = np.tile(feel, (len(inside), 1))
    far = _reach(caster, o, d).reshape(len(inside), len(feel))
    hit = np.isfinite(far)
    room = np.array([np.median(row[h]) if h.any() else 0.0 for row, h in zip(far, hit)])
    shut = (hit.mean(axis=1) >= ENCLOSED) & (room > ROOM_MM)  # shut in on (nearly) every side, and a room rather than a crack
    trapped_idx = pick[keep][shut]
    out["trapped"] = round(float(area[trapped_idx].sum() * scale), 1)
    if len(trapped_idx):
        where = tri[trapped_idx].mean(axis=1) @ np.linalg.inv(rot).T         # back in the part's own position
        out["where"] = where.mean(axis=0).tolist()
    return out


def _reach(caster, origins, dirs):
    """How far each ray goes before it meets the part (infinity if it never does)."""
    out = np.full(len(origins), np.inf)
    if not len(origins):
        return out
    loc, ray, _ = caster.intersects_location(origins, dirs, multiple_hits=False)
    if len(ray):
        out[ray] = np.linalg.norm(loc - origins[ray], axis=1)
    return out


def best_way_up(solids, bed, keep_upright=True):
    """Try the part standing as given, on each of its six sides, and lying on its biggest flat faces; pick the way that fits the bed,
    traps no supports, and needs the least support. Returns look() for the winner, plus "upright": True if it is as given."""
    import trimesh
    v, f = _mesh_of(solids)
    dirs = [np.array([0.0, 0.0, -1.0])] + [np.array(d, dtype=float) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1))]
    try:
        hull = trimesh.Trimesh(v, f, process=False).convex_hull
        order = np.argsort(-hull.area_faces)
        seen = []
        for k in order[:40]:
            nrm = hull.face_normals[k]
            if all(abs(float(nrm @ s)) < 0.995 for s in seen + dirs):
                seen.append(nrm)
            if len(seen) >= 6:
                break
        dirs += seen
    except Exception:                                         # noqa: BLE001 - a hull is only a help
        pass
    best = None
    for k, d in enumerate(dirs):
        got = look(v, f, _turn_to_floor(d), bed)
        got["upright"] = k == 0
        key = (not got["fits"], got["trapped"] > TRAPPED_MM2, got["support"] * (0.95 if (k == 0 and keep_upright) else 1.0))
        if best is None or key < best[0]:
            best = (key, got)
    return best[1]


# ----------------------------------------------------------------------------
# Plans
# ----------------------------------------------------------------------------
def _pieces_needed(size, bed):
    """How many pieces a part too big for the bed would be cut into, along its longest side."""
    over = [size[k] / bed[k] for k in range(3)]
    return max(2, int(math.ceil(max(over) - 1e-9)))


def _line(name, outcome, reason=None, count=1):
    if reason is None:
        return f"{name}: printed in one piece."
    return f"{name}: split into {count} - {reason}." if count > 1 else f"{name}: {outcome} - {reason}."


def plan_kit(spec, results, bed, colours=None) -> dict:
    """Decide how a set (a code-built stable, truck or trailer) should print under the one-piece rule.
    Returns {"pieces": [{"name", "line", "reason", "parts", "size", "purge_g", "changes", "way"}], "loose": [...], "now", "planned", "summary"}."""
    from . import colors as colour_tools
    from . import kits
    colours = colours or {i + 1: c for i, c in enumerate(colour_tools.SLOT_COLORS)}
    placed, shapes = {}, {}       # part id -> [(slot, solid)] for the colours, and -> [solid] for the shape; in place, standing as the set stands
    for pid, moves in kits.placements(spec, results).items():
        for move in moves:
            placed.setdefault(pid, []).extend((slot, s.transform(move)) for slot, s in results[pid].get("raw_colored") or [])
            shapes.setdefault(pid, []).extend(s.transform(move) for s in results[pid]["raw_solids"])
    name = kits.KITS[spec["type"]]["title"].lower()
    roofs = [pid for pid in placed if "roof" in pid or "ridge" in pid]
    loose = []
    body = []
    for pid, items in placed.items():
        if pid in roofs:
            continue
        if results[pid]["part"]["type"] == "chassis":       # the floor on wheels: the deck joins the body; axles, wheels and caps stay loose
            body.append((pid, items[:1]))
            shapes[pid] = shapes[pid][:1]
            loose += [q["name"] for q in results[pid]["parts"][1:] for _ in range(q["qty"])]
        else:
            body.append((pid, items))
    now = sum(q["qty"] for r in results.values() for q in r["parts"])
    pieces = []

    def shape_of(groups):
        return [s for pid, _ in groups for s in shapes[pid]]

    def entry(label, groups, reason=None, outcome="", count=1, way=None):
        colored = [pair for _, items in groups for pair in items]
        way = way or best_way_up(shape_of(groups), bed)
        stood = [(slot, _sat(s, way)) for slot, s in colored]
        grams, changes = purge(stood, colours)
        return {"name": label, "parts": [pid for pid, _ in groups], "reason": reason, "count": count, "size": way["size"],
                "purge_g": round(grams, 1), "changes": changes, "upright": way["upright"], "support": way["support"],
                "trapped": way["trapped"], "line": _line(label, outcome, reason, count)}

    if spec.get("modular"):
        for pid, items in body + [(r, placed[r]) for r in roofs]:
            pieces.append(entry(pid, [(pid, items)], "the set is marked modular, so each panel prints on its own", "printed on its own"))
    else:
        whole = body + [(r, placed[r]) for r in roofs]
        everything = best_way_up(shape_of(whole), bed)
        if everything["fits"] and everything["trapped"] <= TRAPPED_MM2:
            pieces.append(entry(f"The {name}", whole, way=everything))
        else:
            shell = best_way_up(shape_of(body), bed)
            if shell["trapped"] <= TRAPPED_MM2 and roofs and everything["trapped"] > TRAPPED_MM2:
                why = "in one piece it would need supports under the roof, inside, that couldn't be taken out"
            else:
                why = None
            if not shell["fits"]:
                n = _pieces_needed(shell["size"], bed)
                pieces.append(entry(f"The {name}'s body", body, "it is bigger than the bed", count=n, way=shell))
            elif shell["trapped"] > TRAPPED_MM2:
                pieces.append(entry(f"The {name}'s body", body, "one piece would need supports inside it that couldn't be taken out", "split", count=2, way=shell))
            else:
                pieces.append(entry(f"The {name}'s body", body, way=shell))
            if roofs:
                lids = [roofs] if spec["type"] == "stable" else [[r] for r in roofs]
                for group in lids:
                    label = "The roof" if len(lids) == 1 else f"The {group[0].split('_')[-2] if group[0].count('_') > 1 else ''} roof".replace("The  roof", "The roof")
                    pieces.append(entry(label, [(r, placed[r]) for r in group],
                                        why or "the roof lifts off so the inside can be reached", "split off as a lift-off lid"))
    if spec.get("split_colours") and not spec.get("modular"):
        main = _main_colour(pieces[0], placed)
        for pid, items in list(body):
            slots = {s for s, _ in items}
            if pieces and pid in pieces[0]["parts"] and len(slots) == 1 and next(iter(slots)) != main:
                pieces[0]["parts"].remove(pid)
                label = results[pid].get("title") or pid
                pieces.append(entry(label, [(pid, items)], f"it has its own colour (filament {next(iter(slots))}), and the set says to split colours", "printed on its own"))
    planned = sum(p["count"] for p in pieces) + len(loose)
    out = {"pieces": pieces, "loose": loose, "now": now, "planned": planned, "flush": flush_source()}
    out["summary"] = summary(out, name)
    return out


def _main_colour(piece, placed):
    votes = {}
    for pid in piece["parts"]:
        for slot, s in placed[pid]:
            votes[slot] = votes.get(slot, 0.0) + float(s.volume())
    return max(votes, key=votes.get) if votes else 1


def _sat(solid, way):
    """A solid turned the way `way` chose (the same turn for every piece of a part, so they stay together)."""
    rot = np.asarray(way["rot"], dtype=float)
    return solid.transform(np.hstack([rot, np.zeros((3, 1))]))


def plan_model(result, part, bed) -> dict:
    """Decide how a sculpted model should print under the one-piece rule."""
    from . import repair
    name = part["id"]
    solids = result.get("piece_solids") or [repair.to_manifold(result["verts"], result["faces"])]
    groups = result.get("parts") or []
    way = best_way_up(solids, bed)
    pieces = []
    c = result.get("colors")
    colours = {s["n"]: s["color"] for s in (c or {}).get("slots", [])} if c and not c.get("error") else {}
    colored = [(s["n"], b) for per in c["bodies"] for s, b in zip(c["slots"], per) if b is not None] if colours else []
    grams, changes = purge([(slot, _sat(b, way)) for slot, b in colored], colours) if colored else (0.0, 0)
    base = {"name": name, "parts": [name], "size": way["size"], "purge_g": round(grams, 1), "changes": changes, "upright": way["upright"],
            "support": way["support"], "trapped": way["trapped"], "count": 1}
    if len(groups) > 1:
        pieces.append({**base, "reason": "you chose snap-together joints", "count": len(groups),
                       "line": _line(name, "", "you chose snap-together joints", len(groups))})
    elif not way["fits"]:
        n = _pieces_needed(way["size"], bed)
        pieces.append({**base, "reason": "it is bigger than the bed", "count": n, "line": _line(name, "", "it is bigger than the bed", n)})
    elif way["trapped"] > TRAPPED_MM2:
        pieces.append({**base, "reason": "one piece would need supports inside it that couldn't be taken out", "count": 2,
                       "line": _line(name, "", "one piece would need supports inside it that couldn't be taken out", 2)})
    else:
        pieces.append({**base, "reason": None, "line": _line(name, "")})
    out = {"pieces": pieces, "loose": [], "now": max(1, len(groups)), "planned": sum(p["count"] for p in pieces), "flush": flush_source()}
    out["summary"] = summary(out, name)
    return out


def summary(plan, name) -> str:
    bits = [p["line"] for p in plan["pieces"]]
    if plan["loose"]:
        counts = {}
        for q in plan["loose"]:
            counts[q] = counts.get(q, 0) + 1
        bits.append("Printed on their own because they turn or snap on: " + ", ".join(f"{n} {q}{'s' if n > 1 and not q.endswith('s') else ''}"
                                                                                     for q, n in counts.items()) + ".")
    return " ".join(bits)


def purge_words(piece) -> str:
    """One sentence on the purge filament a piece's colours cost, or an empty string for a piece in one colour."""
    if not piece["changes"]:
        return ""
    return (f"Its colours mean about {piece['changes']:,} filament changes and roughly {piece['purge_g']:g} g of purged filament "
            f"(worked out from {flush_source()}; your slicer's figure is the real one).")


def check_items(plan) -> list:
    """The one-piece decision as items for a checks list."""
    from . import checks
    out = []
    for p in plan["pieces"]:
        text = p["line"]
        more = purge_words(p)
        out.append(checks._item("pass", "How it prints", (text + " " + more).strip()))
    return out
