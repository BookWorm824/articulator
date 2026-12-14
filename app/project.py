"""Articulator - building a project from its recipe.

`build()` is the one road from a recipe file to finished geometry. The 3D view and the
command line both call it, so they can never disagree.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import trimesh

from . import cad, calibrate, checks, colors, design, doors, edits, joints, keyring, kits, sculpt, onepiece, panels, recipe, repair, spine, threemf, vehicle_kits, vehicles

ROOT = Path(__file__).resolve().parent.parent
PROJECTS = ROOT / "projects"
CACHE_VERSION = 5                 # bump when repair.py changes in a way that alters results
SHAPE_ARRAYS = ["verts", "faces", "preview_verts", "preview_faces", "fused_pts"]


class BuildStopped(Exception):
    """The recipe has problems that stop the build. `.problems` holds them."""

    def __init__(self, problems):
        super().__init__("recipe has problems")
        self.problems = problems


def safe_name(text: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_").lower()
    if not name:
        return "model"
    # a name the recipe would read as something else (a date, a number, yes/no, nothing) gets "model_" in front
    from ruamel.yaml import YAML
    try:
        if not isinstance(YAML(typ="safe", pure=True).load(name), str):
            name = "model_" + name
    except Exception:                                   # noqa: BLE001 - anything the reader can't take as plain words
        name = "model_" + name
    return name


def list_projects():
    if not PROJECTS.exists():
        return []
    found = []
    for d in sorted(PROJECTS.iterdir()):
        if d.is_dir() and (d / f"{d.name}.yaml").exists():
            found.append(d.name)
    return found


def recipe_path(project: str) -> Path:
    return PROJECTS / project / f"{project}.yaml"


# ----------------------------------------------------------------------------
# Steps 1-5 are slow, so their result is kept on disk next to the project
# ----------------------------------------------------------------------------
def _shape_key(part) -> str:
    st = part["file"].stat()
    r = part["repair"]
    blob = json.dumps([CACHE_VERSION, part["file"].name, st.st_size, st.st_mtime_ns,
                       r["triangles"], r["junk_percent"], r["remesh"], r["remesh_detail"]])
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _load_shape(cache_file: Path):
    try:
        with np.load(cache_file, allow_pickle=False) as z:
            shape = {name: z[name] for name in SHAPE_ARRAYS}
            shape["marks"] = {k[5:]: z[k] for k in z.files if k.startswith("mark_")}
            shape.update(json.loads(str(z["meta"])))
        return shape
    except Exception:
        return None


def _save_shape(cache_file: Path, shape):
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    for old in cache_file.parent.glob(cache_file.name.split("-")[0] + "-*.npz"):
        old.unlink(missing_ok=True)
    meta = {k: shape[k] for k in ("before", "steps", "remeshed", "crossings_left", "seconds")}
    arrays = {name: shape[name] for name in SHAPE_ARRAYS}
    arrays.update({f"mark_{k}": v for k, v in shape["marks"].items()})
    np.savez(cache_file, meta=json.dumps(meta), **arrays)


def get_shape(part, progress=lambda m: None):
    """Steps 1-5 for one mesh part, from the cache when nothing relevant changed."""
    cache_file = part["file"].parent / ".cache" / f"{safe_name(part['id'])}-{_shape_key(part)}.npz"
    shape = _load_shape(cache_file) if cache_file.exists() else None
    if shape is not None:
        shape["from_cache"] = True
        return shape
    progress(f"Reading {part['file'].name}…")
    verts, faces = repair.load_any(part["file"])
    shape = repair.repair_shape(verts, faces, part["repair"], progress)
    _save_shape(cache_file, shape)
    shape["from_cache"] = False
    return shape


def default_height(part, shape) -> float:
    """A fresh model is sized so its longest side is 100 mm; this is the height that gives."""
    rot = repair.orientation_matrix(part["up"], part["front"])
    size = np.ptp(shape["verts"] @ rot.T, axis=0)
    return round(recipe.DEFAULT_LONGEST_MM * float(size[2]) / float(size.max()), 1)


# ----------------------------------------------------------------------------
# The build
# ----------------------------------------------------------------------------
def percent_to_mm(at, size):
    """A joint position in percent of the model's box -> millimetres in the finished model."""
    return [(at[0] / 100 - 0.5) * size[0], (at[1] / 100 - 0.5) * size[1], at[2] / 100 * size[2]]


def mm_to_percent(point, size):
    return [(point[0] / size[0] + 0.5) * 100, (point[1] / size[1] + 0.5) * 100, point[2] / size[2] * 100]


def piece_checks(pieces, parts=None):
    """Plain warnings about the finished pieces as a whole. Warnings only - nothing is ever blocked.
    `parts` says which pieces print together as one part (default: all of them)."""
    out = []
    parts = parts or [list(range(len(pieces)))]
    lowest = [p.bounding_box()[2] for p in pieces]
    floating = total = 0
    for group in parts:
        if len(group) < 2:
            continue                                   # a part printed on its own is simply set down on the bed
        floor = min(lowest[i] for i in group)
        floating += sum(1 for i in group if lowest[i] > floor + 0.6)
        total += len(group)
    if floating:
        n = floating
        out.append(f"Warning: {n} of the {total} pieces that print locked together {'does' if n == 1 else 'do'} not touch the bed. "
                   f"{'It' if n == 1 else 'They'} would start printing in mid-air, hanging from the joints, and need supports underneath. "
                   "Flexi toys print best lying flat with every piece on the bed - try 'Tip sideways', use fewer joints, "
                   "or switch to separate parts that snap together.")
    return out


def describe_parts(pieces, groups, infos, stem):
    """What each printed part is: its size, its file name, and what it plugs into."""
    parts = []
    for n, group in enumerate(groups, 1):
        boxes = np.array([pieces[i].bounding_box() for i in group])
        size = boxes[:, 3:].max(axis=0) - boxes[:, :3].min(axis=0)
        parts.append({"n": n, "pieces": list(group), "size": [round(float(x), 1) for x in size],
                      "volume_cm3": round(sum(pieces[i].volume() for i in group) / 1000, 1),
                      "file": f"{stem}_part{n}.stl", "balls": [], "sockets": [], "inside": 0})
    for j in infos:
        if not j["ok"]:
            continue
        socket, ball = j.get("parts") or (None, None)
        if socket is None or ball is None:
            continue
        if socket == ball:
            parts[socket]["inside"] += 1               # a captive joint inside this part
        else:
            parts[socket]["sockets"].append({"joint": j["id"], "other": ball + 1, "ball_d": j["ball_d"]})
            parts[ball]["balls"].append({"joint": j["id"], "other": socket + 1, "ball_d": j["ball_d"]})
    return parts


def layout(parts, pieces, bed, space=6.0):
    """Set the parts down side by side on the bed, in rows, each standing the way it sits in the model.
    Returns ({part number: move (x, y, z)}, True if they all fit on one plate)."""
    moves, x, y, row_depth = {}, 0.0, 0.0, 0.0
    width_limit = bed[0] - 10
    for part in parts:
        boxes = np.array([pieces[i].bounding_box() for i in part["pieces"]])
        lo, hi = boxes[:, :3].min(axis=0), boxes[:, 3:].max(axis=0)
        w, d = hi[0] - lo[0], hi[1] - lo[1]
        if x > 0 and x + w > width_limit:
            x, y, row_depth = 0.0, y + row_depth + space, 0.0
        moves[part["n"]] = (x - lo[0], y - lo[1], -lo[2])
        x += w + space
        row_depth = max(row_depth, d)
    fits = y + row_depth <= bed[1] - 10
    # centre the whole layout on the bed
    spans = np.array([[m[0] + b[0], m[1] + b[1], m[0] + b[3], m[1] + b[4]]
                      for part in parts for m in [moves[part["n"]]] for b in [pieces[i].bounding_box() for i in part["pieces"]]])
    cx, cy = (spans[:, 0].min() + spans[:, 2].max()) / 2, (spans[:, 1].min() + spans[:, 3].max()) / 2
    return {n: (m[0] - cx, m[1] - cy, m[2]) for n, m in moves.items()}, fits


PLATE_START_MIN = 8.0        # heating up and levelling before each plate, minutes
PRINT_FILL = 0.55            # how much of a thin panel's volume is actually plastic at 15% infill
PRINT_RATE = 6.0             # plastic laid down per second on a fast printer, cubic mm


def print_minutes(volume_mm3) -> float:
    """A rough guess at how long one plate takes to print."""
    return PLATE_START_MIN + volume_mm3 * PRINT_FILL / PRINT_RATE / 60.0


def hours_words(minutes) -> str:
    h, m = divmod(int(round(minutes / 5.0) * 5), 60)
    return f"{m} min" if h == 0 else f"{h} h" if m == 0 else f"{h} h {m} min"


def pack(items, bed, space=6.0, tidy_turn=True) -> list:
    """Set every print down on as many plates as it takes. `items` is a list of {"id", "solids", "qty"}.
    Each part keeps the way up it prints; it may be turned a quarter round on the bed to fit (and, with tidy_turn, to lie
    the long way across so rows pack tighter; without it, only when it wouldn't fit otherwise).
    Returns a list of plates: {"solids": pieces in place, "parts": {id: how many}, "volume", "too_big"}."""
    limit_x, limit_y = bed[0] - 10, bed[1] - 10
    todo = []
    for it in items:
        boxes = np.array([s.bounding_box() for s in it["solids"]])
        lo, hi = boxes[:, :3].min(axis=0), boxes[:, 3:].max(axis=0)
        w, d = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        turn = (w > limit_x or d > limit_y) and d <= limit_x and w <= limit_y
        if tidy_turn and not turn and d > w and d <= limit_x and w <= limit_y:
            turn = True                                      # lying the long way across: rows pack tighter
        if turn:
            w, d = d, w
        for _ in range(int(it["qty"])):
            todo.append({"it": it, "w": w, "d": d, "lo": lo, "hi": hi, "turn": turn, "big": w > limit_x or d > limit_y})
    todo.sort(key=lambda e: (-e["d"], -e["w"]))
    plates = []
    for e in todo:
        spot = None
        for plate in plates:
            if e["big"] or plate["too_big"]:
                continue
            for shelf in plate["shelves"]:
                if shelf["x"] + e["w"] <= limit_x and e["d"] <= shelf["d"] + 1e-6:
                    spot = (plate, shelf)
                    break
            if spot is None and plate["y"] + e["d"] <= limit_y:
                shelf = {"x": 0.0, "y": plate["y"], "d": e["d"]}
                plate["shelves"].append(shelf)
                plate["y"] += e["d"] + space
                spot = (plate, shelf)
            if spot:
                break
        if spot is None:
            shelf = {"x": 0.0, "y": 0.0, "d": e["d"]}
            plate = {"shelves": [shelf], "y": e["d"] + space, "placed": [], "too_big": e["big"]}
            plates.append(plate)
            spot = (plate, shelf)
        plate, shelf = spot
        plate["placed"].append((e, shelf["x"], shelf["y"]))
        shelf["x"] += e["w"] + space
    out = []
    for plate in plates:
        solids, names, volume, colored = [], {}, 0.0, []
        for e, x, y in plate["placed"]:
            lo, hi = e["lo"], e["hi"]
            for s in e["it"]["solids"]:
                if e["turn"]:                                # a quarter turn on the bed: (x, y) -> (-y, x)
                    rot, move = [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [x + hi[1], y - lo[0], -lo[2]]
                else:
                    rot, move = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [x - lo[0], y - lo[1], -lo[2]]
                solids.append(s.transform(np.hstack([np.array(rot, dtype=float), np.array(move, dtype=float).reshape(3, 1)])))
                volume += s.volume()
            where = np.hstack([np.array(rot, dtype=float), np.array(move, dtype=float).reshape(3, 1)])
            colored.append({"name": e["it"]["id"], "colored": [(slot, s.transform(where)) for slot, s in e["it"].get("colored") or
                                                                [(1, s) for s in e["it"]["solids"]]]})
            names[e["it"]["id"]] = names.get(e["it"]["id"], 0) + 1
        boxes = np.array([s.bounding_box() for s in solids])
        cx, cy = (boxes[:, 0].min() + boxes[:, 3].max()) / 2, (boxes[:, 1].min() + boxes[:, 4].max()) / 2
        out.append({"solids": [s.translate((-cx, -cy, 0.0)) for s in solids], "parts": names, "volume": volume, "too_big": plate["too_big"],
                    "minutes": print_minutes(volume),
                    "colored": [{"name": c["name"], "colored": [(slot, s.translate((-cx, -cy, 0.0))) for slot, s in c["colored"]]} for c in colored]})
    return out


def kit_parts_text(project, results, plate) -> str:
    """The parts list for a project of flat parts: what to print, how many, and on which plate."""
    rows = [(q["qty"], q["name"], q["file"], " x ".join(f"{x:g}" for x in q["size"]), q.get("note", ""))
            for r in results.values() for q in r["parts"]]
    prints = sum(r[0] for r in rows)
    plates = plate["plates"]
    out = [f"PARTS LIST - {project}", "",
           f"{checks._plural(len(rows), 'different part')}, {checks._plural(prints, 'print')} in all, on {checks._plural(len(plates), 'plate')}. "
           f"About {hours_words(plate['minutes'])} of printing.", "",
           f"  {'Qty':<5}{'Part':<16}{'File':<28}{'Size (mm)':<20}", f"  {'-' * 3:<5}{'-' * 4:<16}{'-' * 4:<28}{'-' * 9:<20}"]
    out += [f"  {q:<5}{name:<16}{file:<28}{size:<20}{more}".rstrip() for q, name, file, size, more in rows]
    out += ["", "Plates (each is one print)"]
    for n, pl in enumerate(plates, 1):
        what = ", ".join(pid + (f" x {q}" if q > 1 else "") for pid, q in pl["parts"].items())
        late = "  TOO BIG FOR THE PRINTER - see that part's checks" if pl["too_big"] else ""
        out.append(f"  Plate {n}  {pl['file'].name if pl['file'] else ''}  about {hours_words(pl['minutes'])}:  {what}{late}")
    out += ["", "Every part is also saved on its own (the File column), with a matching .step file of exact CAD.",
            "The times are a rough guess for 0.2 mm layers and 15% infill on a fast printer. Your slicer's figure is the real one.", ""]
    return "\n".join(out)


def parts_text(project, part, result) -> str:
    parts = result["parts"]
    snaps = [j for j in result["joints"] if j["ok"] and j.get("snap") and None not in (j.get("parts") or [None])]
    snaps.sort(key=lambda j: sorted(j["parts"]))            # front of the toy to the back
    out = [f"Articulator parts list - project '{project}', part '{part['id']}'",
           f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"{len(parts)} parts to print, joined by {len(snaps)} snap joint{'' if len(snaps) == 1 else 's'}.",
           "The files are in the 'parts' folder. Each part stands the way it sits in the finished toy.", "",
           f"{'Qty':<5}{'Part':<9}{'File':<34}{'Size in mm':<22}{'Plastic':<10}What it has"]
    for q in parts:
        has = [f"ball for part {b['other']}" for b in q["balls"]] + [f"socket for part {s['other']}" for s in q["sockets"]]
        if q["inside"]:
            has.append(f"{q['inside']} moving joint{'' if q['inside'] == 1 else 's'} already inside it")
        size = " x ".join(f"{x:g}" for x in q["size"])
        out.append(f"{1:<5}{'part ' + str(q['n']):<9}{q['file']:<34}{size:<22}{str(q['volume_cm3']) + ' cm3':<10}{', '.join(has) or 'nothing to plug in'}")
    out += ["", f"All of them on one plate: {result['outputs']['all_parts'].name}" if result["outputs"].get("all_parts") else "",
            "", "How to put it together"]
    for n, j in enumerate(snaps, 1):
        socket, ball = j["parts"]
        out.append(f"{n}. Push the ball on part {ball + 1} straight into the socket in part {socket + 1} until it clicks "
                   f"({j['ball_d']:g} mm ball, joint '{j['id']}').")
    out += ["",
            "Push straight in, not at an angle. The socket's lip has to spring open a little to let the ball past.",
            "If a ball will not go in, warm the socket in warm water (about 40-50 C) and try again. Never force it: that snaps the socket.",
            "If a joint is too loose to hold a pose, give that joint a smaller air gap in Articulator and print the two parts again.",
            ""]
    return "\n".join(out)


def joints_text(project, part, result) -> str:
    out = [f"Articulator joint sheet - project '{project}', part '{part['id']}'",
           f"Made: {time.strftime('%Y-%m-%d %H:%M')}", ""]
    sp = result.get("spine")
    if sp:
        out.append(f"Automatic joints: asked for {sp['asked']} along the body ({sp['along']}, {sp['length']:g} mm long), placed {sp['placed']}.")
        out += [f"    - {n}" for n in sp["notes"]]
        out.append("")
    out += [f"{c}" for c in result.get("checks", [])] + ([""] if result.get("checks") else [])
    for j in result["joints"]:
        kind = {"snap": "snap-together ball joint", "flexi": "flexi hinge, printed in place",
                "dome": "dome flexi: a big ball, printed in place", "spring": "spring: a springy middle, one piece",
                "bobble": "bobble head: a head on a thin post, one piece",
                "belt": f"belt waist, {j.get('belt', 'top')} edge: ball joint printed in place",
                "hinge": f"{ {'back': 'knee', 'front': 'elbow', 'out': 'shoulder'}.get(j.get('bends', 'back'), 'knee') } hinge, printed in place"}.get(j["type"], "ball joint, printed in place")
        out.append(f"{j['id']}  ({kind}{', placed automatically' if j.get('auto') else ''})")
        if j["ok"] and j["type"] == "flexi":
            out += [f"    pin diameter       {j['pin_d']:g} mm, flared at the foot so the tongue can't slide off" + ("  (chosen automatically)" if j["ball_auto"] else ""),
                    f"    tongue             {j['tongue']:g} mm thick, lying on the bed, {j['air']:g} mm air all round",
                    f"    hood roof          {j['roof']:g} mm thick over the tongue, bridging up to {j['roof_span']:g} mm",
                    f"    gap between halves {j['gap']:g} mm, bends about {j['swing']:g} degrees each way, side to side",
                    f"    body here          {j['body_width']:g} mm wide, {j['body_height']:g} mm thick; hood side walls {j['wall']:g} mm"]
        elif j["ok"] and j["type"] == "spring":
            out += [f"    slots              {j['slots']} slots {j['slot']:g} mm wide, cut from alternate sides, {j['span']:g} mm along the body",
                    f"    strips             {j['beam']:g} mm thick between the slots" + ("  (chosen automatically)" if j["ball_auto"] else ""),
                    f"    bend               about {j['swing']:g} degrees each way, side to side, and springs back",
                    f"    body here          {j['body_width']:g} mm wide, {j['body_height']:g} mm thick"]
        elif j["ok"] and j["type"] == "bobble":
            out += [f"    post               {j['post_d']:g} mm thick, {j['post_len']:g} mm long, rooted in a well in the body" + ("  (chosen automatically)" if j["ball_auto"] else ""),
                    f"    gap round the head {j['gap']:g} mm, on a 45-degree cone (no overhang steeper than 45 degrees)",
                    f"    wobble             about {j['swing']:g} degrees each way when flicked",
                    f"    neck here          {j['body_width']:g} mm across"]
        elif j["ok"] and j["type"] == "hinge":
            out += [f"    knuckles           {j['knuckle_d']:g} mm round: two outer ones {j['outer_knuckle']:g} mm thick on the upper part, "
                    f"a {j['middle_knuckle']:g} mm one on the lower part, {j['air']:g} mm air between",
                    f"    pins               45-degree cones {j['pin_d']:g} mm across, standing in from the outer knuckles" + ("  (chosen automatically)" if j["ball_auto"] else ""),
                    f"    bend               {({'back': 'folds backwards', 'front': 'folds forwards', 'out': 'lifts the arm out to the side'}).get(j['bends'], 'folds')} up to {j['swing']:g} degrees, "
                    "and stops at straight the other way",
                    f"    limb here          {j['across']:g} mm along the pin, {j['through']:g} mm in the way it bends"]
        elif j["ok"]:
            out += [f"    ball diameter      {j['ball_d']:g} mm" + ("  (chosen automatically)" if j["ball_auto"] else ""),
                    f"    socket diameter    {j['socket_d']:g} mm   (ball + 2 x {j['clearance']:g} mm air gap)"]
            if j.get("snap"):
                out += [f"    mouth opening      {j['mouth_d']:g} mm   (the lip springs open {j['squeeze']:g} mm to let the ball in, about {j['stretch']:g}% stretch)",
                        "    socket style       " + ("a springy cup standing in a groove" if j["groove"] else "slits through the body wall (thin body)")]
            else:
                out.append(f"    mouth opening      {j['mouth_d']:g} mm   (narrower than the ball, so it stays captive)")
            out += [f"    neck diameter      {j['neck_d']:g} mm",
                    f"    gap between halves {j['gap']:g} mm, bends about {j['swing']:g} degrees each way",
                    f"    body width here    {j['body_width']:g} mm, wall around the socket {j['wall']:g} mm"]
        else:
            out.append("    NOT BUILT")
        out += [f"    - {n}" for n in j["notes"]]
        out.append("")
    if any(j["ok"] and not j.get("snap") for j in result["joints"]):
        out += ["How to print the moving joints",
                "    - Print it at 100% size. Don't make it bigger or smaller in the slicer: the air gaps are measured for your",
                "      printer and would shrink or grow with it. To change the size, change it in Articulator and save again.",
                "    - It needs no supports. If your slicer adds some, make sure none go inside a joint (choose 'on the build plate",
                "      only', or paint them away): a support inside a joint glues it solid.",
                "    - Bend each joint gently a few times after printing to free it."]
        if any(j["ok"] and j["type"] == "flexi" for j in result["joints"]):
            out.append("    - Flexi joints print lying flat, the way the file is saved. Don't turn it over.")
        out.append("")
    return "\n".join(out)


def _mesh_of(pieces, which, move=(0.0, 0.0, 0.0)):
    v, f, _ = joints.merged([pieces[i] for i in which])
    return v + np.asarray(move), f


def _write_joint_files(resolved, part, done, shapes, pieces, progress):
    """Save the jointed model and the exact CAD parts. Only files this tool made are ever replaced."""
    from mechanisms import all_mechanisms
    stem = part["file"].stem
    out_dir = part["file"].parent / "output"
    cad_dir, parts_dir = out_dir / "cad", out_dir / "parts"
    flexi = out_dir / f"{stem}_flexi.stl"
    sheet = out_dir / f"{stem}_joints.txt"
    listing = out_dir / f"{stem}_parts_list.txt"
    everything = out_dir / f"{stem}_all_parts.stl"
    for old in (list(out_dir.glob("sample_*")) + (list(cad_dir.glob("*")) if cad_dir.exists() else [])
                + (list(parts_dir.glob(f"{stem}_part*.stl")) if parts_dir.exists() else [])):
        old.unlink(missing_ok=True)
    outputs = {"flexi": None, "parts": [], "parts_list": None, "all_parts": None, "fits_one_plate": True,
               "samples": [], "folder": out_dir, "card": None, "checks_file": None}
    if done["jointed"] is None:
        for old in (flexi, sheet, listing, everything):
            old.unlink(missing_ok=True)
        return outputs
    out_dir.mkdir(exist_ok=True)
    j = done["jointed"]
    if len(done["parts"]) <= 1:                       # everything is locked together: one print that comes off the bed moving
        progress("Saving your model with its joints…")
        trimesh.Trimesh(j["verts"], j["faces"], process=False).export(flexi)
        outputs["flexi"] = flexi
        listing.unlink(missing_ok=True)
        everything.unlink(missing_ok=True)
    else:                                             # separate parts that snap together after printing
        progress("Saving each part as its own file…")
        parts_dir.mkdir(exist_ok=True)
        flexi.unlink(missing_ok=True)
        moves, fits = layout(done["parts"], pieces, resolved["printer"]["bed"])
        outputs["fits_one_plate"] = bool(fits)
        vs, fs, start = [], [], 0
        for q in done["parts"]:
            v, f = _mesh_of(pieces, q["pieces"], moves[q["n"]])
            trimesh.Trimesh(v, f, process=False).export(parts_dir / q["file"])
            outputs["parts"].append(parts_dir / q["file"])
            vs.append(v)
            fs.append(f + start)
            start += len(v)
        trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=False).export(everything)
        outputs["all_parts"] = everything
        outputs["parts_list"] = listing
        done["outputs"] = outputs
        listing.write_text(parts_text(resolved["project"], part, done), encoding="utf-8")
    sheet.write_text(joints_text(resolved["project"], part, done), encoding="utf-8")
    known = all_mechanisms()
    built = [i for i in done["joints"] if i["ok"]]
    # a small stand-alone sample to print first: the smallest ball (the hardest to print) and the biggest
    flexis = [i for i in built if i["type"] == "flexi"]
    hinges = [i for i in built if i["type"] == "hinge"]
    springs = [i for i in built if i["type"] == "spring"]
    built = [i for i in built if i["type"] not in ("flexi", "hinge", "spring", "bobble")]
    by_size = sorted(built, key=lambda i: i["ball_d"])
    sampled = {i["id"] for i in (by_size[:1] + by_size[-1:] if by_size and by_size[0]["ball_d"] != by_size[-1]["ball_d"] else by_size[:1])}
    for n, info in enumerate(built, 1):
        progress(f"Adding movement to your model (joint {n} of {len(built)})…")
        name = info.get("shape_id", info["id"])
        shape = shapes[name]
        cad.save(shape.stud, cad_dir / f"{name}_ball_and_neck")
        cad.save(shape.socket_cutter, cad_dir / f"{name}_socket_hollow")
        cad.save(shape.gap_cutter, cad_dir / f"{name}_cut_slice")
        if info["id"] in sampled:
            more = {"gap": info["gap"], "swing": info["swing"], "mouth_offset": info["lip"] / 100}
            if info.get("snap"):
                more["moat"] = info["groove"]
            a, b, _ = known["snap" if info.get("snap") else "ball"].sample(ball_d=info["ball_d"], clearance=info["clearance"], **more)
            step, stl, _ = cad.save(cad.join(a, b), out_dir / f"sample_{info.get('shape_id', info['id'])}_ball{info['ball_d']:g}mm_gap{info['clearance']:g}mm")
            outputs["samples"].append(stl)
    if flexis:                                          # flexi joints: one short test bar with the narrowest joint, to try the fit
        from . import flexi as flexi_joint
        info = min(flexis, key=lambda i: i["body_width"])
        progress("Saving a flexi test bar…")
        try:
            a, b, _ = flexi_joint.sample(info["clearance"], width=info["body_width"], height=info["body_height"], gap=info["gap"],
                                         swing=info["swing"], pin_d=None if info["ball_auto"] else info["pin_d"])
            path = out_dir / f"sample_{info['id']}_flexi_gap{info['air']:g}mm.stl"
            trimesh.Trimesh(*repair.from_manifold(a + b), process=False).export(path)
            outputs["samples"].append(path)
        except ValueError:
            pass
    if springs:                                         # springs: a test strip with three strip widths, to see which bends best
        from . import morejoints
        info = min(springs, key=lambda i: i["body_width"])
        progress("Saving a spring test strip…")
        try:
            bar, _ = morejoints.spring_sample(info["clearance"], width=info["body_width"], height=info["body_height"])
            path = out_dir / f"sample_{info['id']}_spring_1-2-3.stl"
            trimesh.Trimesh(*repair.from_manifold(bar), process=False).export(path)
            outputs["samples"].append(path)
        except ValueError:
            pass
    if hinges:                                          # hinges: one short upright bar with the slimmest hinge, to try the fit
        from . import hinge as hinge_joint
        info = min(hinges, key=lambda i: i["body_width"])
        progress("Saving a hinge test bar…")
        try:
            a, b, _ = hinge_joint.sample(info["clearance"], across=info["across"], through=info["through"], bend=info["swing"],
                                         pin_d=None if info["ball_auto"] else info["pin_d"], gap=info["gap"])
            path = out_dir / f"sample_{info['id']}_hinge_gap{info['air']:g}mm.stl"
            trimesh.Trimesh(*repair.from_manifold(a + b), process=False).export(path)
            outputs["samples"].append(path)
        except ValueError:
            pass
    return outputs


def report_text(project, part, result) -> str:
    b, a = result["before"], result["after"]
    yn = lambda v: "yes" if v else "NO"
    rows = [
        ("Triangles", f"{b['triangles']:,}", f"{a['triangles']:,}"),
        ("Watertight (sealed)", yn(b["watertight"]), yn(a["watertight"])),
        ("Separate shells", b["shells"], a["shells"]),
        ("Open edges (holes)", f"{b['open_edges']:,}", a["open_edges"]),
        ("Tangled edges", f"{b['tangled_edges']:,}", a["tangled_edges"]),
        ("Flipped faces", f"{b['flipped']:,}", a["flipped"]),
        ("Self-crossing spots", f"{b['crossings']:,}", a["crossings"]),
        ("Size", " x ".join(f"{x:g}" for x in b["size"]) + " (no real units)", " x ".join(f"{x:g}" for x in a["size"]) + " mm"),
    ]
    out = [f"Articulator repair report - project '{project}', part '{part['id']}'",
           f"Original file: {part['file'].name} (never changed)",
           f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"{'':24}{'BEFORE':>26}{'AFTER':>22}"]
    out += [f"{name:24}{str(x):>26}{str(y):>22}" for name, x, y in rows]
    out += ["", f"Volume: {a['volume_cm3']} cm3", "", "What each step did:"]
    for s in result["steps"]:
        out.append(f"  {s['n']}. {s['name']}")
        out += [f"       - {n}" for n in s["notes"]]
    out += ["", "Repair settings used (also saved in the recipe):"]
    out += [f"  {k}: {recipe._tidy(v)}" for k, v in part["repair"].items()]
    return "\n".join(out) + "\n"


def build(path: str | Path, progress=lambda m: None, only_part: str | None = None, write_files=True):
    """Build everything in a recipe. Returns {"recipe", "problems", "parts": {id: result}}.
    Raises BuildStopped when the recipe has errors, repair.RepairFailed when a model can't be fixed."""
    path = Path(path)
    if write_files:
        recipe.record_calibration(path)         # the recipe always says which gaps it was built with
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems):
        raise BuildStopped(problems)
    parts = [p for p in resolved["parts"] if only_part in (None, p["id"])]
    if not parts:
        raise BuildStopped([{"line": None, "level": "error",
                             "text": f"There is no part called '{only_part}' in this recipe. "
                                     f"The parts are: {', '.join(p['id'] for p in resolved['parts'])}."}])
    results = {}
    for part in parts:
        if part["type"] == "maker":                     # made from a template in the maker library
            from . import makers
            with calibrate.using(resolved.get("calibration")):      # the gaps the recipe says it was made with
                results[part["id"]] = makers.build_part(resolved, part, path.parent, progress, write_files)
            continue
        if part["type"] == "design":                    # built from exact shapes on the shape board
            with calibrate.using(resolved.get("calibration")):
                results[part["id"]] = design.build(resolved, part, path.parent, progress, write_files)
            continue
        if part["type"] == "test_door":                 # a code-built part: no sculpted model to repair
            results[part["id"]] = doors.build(resolved, part, path.parent, progress, write_files)
            continue
        if part["type"] in ("chassis", "wheel_set") or part["type"] in panels.TYPES:
            maker = vehicles if part["type"] in ("chassis", "wheel_set") else panels
            try:
                results[part["id"]] = maker.build(resolved, part, path.parent, progress, write_files)
            except ValueError as e:                     # numbers that can't make a real part: explain, don't crash
                raise BuildStopped([{"line": part["line"], "level": "error", "text": f"Part '{part['id']}': {e}"}]) from None
            continue
        shape = get_shape(part, progress)
        if part["height"] is None:
            part["height"] = default_height(part, shape)
            part["height_was_default"] = True
        done = repair.finish(shape, part["up"], part["front"], part["height"], part["repair"],
                             joint_min_mm=recipe.joint_min_mm(resolved), progress=progress)
        done["before"] = shape["before"]
        done["steps"] = shape["steps"] + done["steps"]
        done["remeshed"] = shape["remeshed"]
        done["from_cache"] = shape["from_cache"]
        done["part"] = part

        done["keyring"] = None
        if part.get("keyring"):                         # a loop for a keychain, joined on before any joints are cut
            progress("Adding the keyring loop…")
            k = part["keyring"]
            loop = {**k, "at": percent_to_mm(k["at"], done["after"]["size"])}
            try:
                v, f, fl, words = keyring.add(done["verts"], done["faces"], done["flags"], loop)
                done["verts"], done["faces"], done["flags"] = v, f, fl
                done["keyring"] = {**loop, "words": words}
            except ValueError as e:
                done["keyring"] = {**loop, "words": f"Warning: {e}"}

        done["edits"], done["edit_notes"] = [], []
        if part.get("edits"):                           # slices and simple shapes: exact, hard-edged
            progress("Adding your shapes…")
            items = [{**e, "at_mm": percent_to_mm(e["at"], done["after"]["size"])} for e in part["edits"]]
            done["verts"], done["faces"], done["flags"], done["edit_notes"] = edits.apply(done["verts"], done["faces"], done["flags"], items)
            done["edits"] = [{**it, "label": edits.describe(it)} for it in items]

        if part.get("smooth"):                          # gentle smoothing that keeps its size (Taubin), before sculpting: the
                                                            # page sends back the smoothed shape, so strokes go on top
            import trimesh as _trimesh                      # (its own name: 'trimesh' is used further down this function)
            progress("Smoothing it…")
            tm = _trimesh.Trimesh(np.asarray(done["verts"], dtype=np.float64), np.asarray(done["faces"]), process=False)
            _trimesh.smoothing.filter_taubin(tm, lamb=0.5, nu=-0.53, iterations=int(part["smooth"]) * 4)
            done["verts"] = np.asarray(tm.vertices, dtype=np.float64)
        done["sculpt_base"] = np.array(done["verts"], dtype=np.float64)       # the model as it was before any sculpting
        done["sculpted"] = 0
        if part.get("sculpt"):                          # the brush strokes, made in the 3D view
            progress("Putting your sculpting back on…")
            done["verts"], done["sculpted"] = sculpt.apply(done["verts"], part["sculpt"], part["height"])

        # a slice can leave the model standing above the bed: lower it back down. Positions in the recipe are in the
        # model's first box, so everything placed afterwards (joints) is lowered by the same amount.
        done["drop"] = 0.0
        if done["edits"]:
            low = float(np.asarray(done["verts"])[:, 2].min())
            if abs(low) > 0.01:
                done["drop"] = low
                done["verts"] = np.asarray(done["verts"], dtype=np.float64) - [0.0, 0.0, low]

        done["hollow_notes"] = []
        if part.get("hollow"):                          # hollowed out for printing (not with joints: they'd cut the walls)
            if part["joints"] or part["spine"]:
                done["hollow_notes"] = ["It isn't hollowed, because it has joints: they would cut through the thin walls."]
            else:
                from . import printprep
                progress("Hollowing it out…")
                done["verts"], done["faces"], done["hollow_notes"] = printprep.hollow(done["verts"], done["faces"], part["hollow"]["wall"],
                                                                                     part["hollow"]["drain"], progress)
                done["flags"] = np.zeros(len(done["verts"]), dtype=np.uint8)
        done["joints"], done["jointed"], shapes, pieces, groups = [], None, {}, [], []
        done["parts"] = []
        done["spine"] = None
        done["checks"] = []
        if part["joints"] or part["spine"]:
            size = done["after"]["size"]
            wanted = [{**j, "at": [a - b for a, b in zip(percent_to_mm(j["at"], size), (0.0, 0.0, done["drop"]))]} for j in part["joints"]]
            solid = repair.to_manifold(done["verts"], done["faces"])
            if part["spine"]:
                progress("Finding the spine…")
                body = joints.Body(done["verts"], done["faces"])
                from . import flexi as flexi_joint
                kind = part["spine"]["type"]
                placed, report = spine.place(solid, body, size, part["spine"]["n"],
                                             flexi_joint.MIN_THICK_MM if kind == "flexi" else recipe.joint_min_mm(resolved),
                                             part["spine"]["along"], manual=[j["at"] for j in wanted], kind=kind,
                                             min_wide=flexi_joint.MIN_WIDE_MM if kind == "flexi" else 0.0,
                                             figure=bool(part["spine"].get("figure")))
                for j in placed:
                    j["type"] = part["spine"]["type"]          # automatic joints follow the part's mode
                wanted += placed
                done["spine"] = {**report, "setting": part["spine"]["along"], "kind": part["spine"]["type"] if part["spine"].get("own_type") else "auto",
                                 "figure": bool(part["spine"].get("figure")),
                                 "joints": [{"id": j["id"], "at": j["at"], "axis": j["axis"]} for j in placed]}
            for j in wanted:                            # a belt's two balls snap in when the parts print separately
                if j["type"] == "belt":
                    j["_snap"] = part["mode"] == "assembly"
            pieces, infos, shapes = joints.apply(solid, done["verts"], done["faces"], wanted,
                                                 resolved["calibration"], resolved["printer"]["material"], progress)
            done["joints"] = infos
            if any(i["ok"] for i in infos):
                v, f, owner = joints.merged(pieces)
                groups = joints.parts(pieces, infos)
                progress("Checking the joints don't touch…")
                joints.touch_test(pieces, infos)
                done["parts"] = describe_parts(pieces, groups, infos, part["file"].stem)
                of_piece = {i: n for n, group in enumerate(groups) for i in group}
                done["jointed"] = {"verts": v, "faces": f, "owner": owner, "pieces": len(pieces),
                                   "piece_part": [of_piece[i] for i in range(len(pieces))],
                                   "part_centres": [[round(float(x), 2) for x in
                                                     (np.array([pieces[i].bounding_box() for i in g])[:, :3].min(axis=0)
                                                      + np.array([pieces[i].bounding_box() for i in g])[:, 3:].max(axis=0)) / 2]
                                                    for g in groups]}
                done["checks"] = piece_checks(pieces, groups)
        progress("Checking it will print…")
        if done["jointed"] is None:                     # no joints (yet): the whole model is the one part
            pieces, groups = [repair.to_manifold(done["verts"], done["faces"])], [[0]]
        done["checklist"] = checks.run(done, resolved, pieces, groups)
        if done["edits"]:
            done["checklist"].append(checks._item("warn" if any(t.startswith("Warning") for t in done["edit_notes"]) else "pass", "Slices and shapes",
                                                  " ".join(done["edit_notes"]) or
                                                  f"{len(done['edits'])} slice{'s' if len(done['edits']) != 1 else ''} or shape{'s' if len(done['edits']) != 1 else ''}, "
                                                  "all made exactly and joined into the model."))
        if done["keyring"]:
            lowered = {**done["keyring"], "at": [float(x) for x in done["keyring"]["at"]][:2] + [float(done["keyring"]["at"][2]) - done["drop"]]}
            item = keyring.check_item(lowered, pieces)
            done["checklist"].append(item)
            if item["level"] == "warn" and not done["keyring"].get("words"):
                done["keyring"]["warn"] = item["text"]          # said again beside the loop's own buttons
        if done["hollow_notes"]:
            done["checklist"].append(checks._item("warn" if "isn't" in done["hollow_notes"][0] or "stays solid" in done["hollow_notes"][0] else "pass",
                                                  "Hollow", " ".join(done["hollow_notes"])))
        from . import printprep
        done["print_info"] = printprep.summary(done["verts"], done["faces"])
        done["piece_solids"] = pieces                   # kept in memory for the dry fit's pose test
        done["one_piece"] = None
        if done["parts"] or part["mode"] == "flexi":            # how the model prints: one piece, or split, and why
            progress("Deciding what prints in one piece…")
            done["one_piece"] = onepiece.plan_model(done, part, resolved["printer"]["bed"])
            done["checklist"] += onepiece.check_items(done["one_piece"])
        done["colors"] = None
        if part["colors"]:                              # carry the model's colours over and split it into a body for each
            done["colors"] = colors.stage(part, done, pieces, progress)
            done["checklist"] += colors.check_items(done["colors"], pieces)
        done["outputs"] = {"flexi": None, "parts": [], "parts_list": None, "all_parts": None, "fits_one_plate": True,
                           "samples": [], "folder": part["file"].parent / "output", "card": None, "checks_file": None}
        if write_files:
            done["outputs"] = _write_joint_files(resolved, part, done, shapes, pieces, progress)
            progress("Saving the fixed model…")
            stem = part["file"].stem
            stl = part["file"].with_name(f"{stem}_repaired.stl")
            trimesh.Trimesh(done["verts"], done["faces"], process=False).export(stl)
            txt = part["file"].with_name(f"{stem}_repair_report.txt")
            txt.write_text(report_text(resolved["project"], part, done), encoding="utf-8")
            done["saved_stl"], done["saved_report"] = stl, txt
            # the checks list and the print settings card sit next to the print files
            out_dir = done["outputs"]["folder"]
            out_dir.mkdir(exist_ok=True)
            mine = calibrate.saved().get("ball")
            calibrated = mine is not None and abs(mine - resolved["calibration"]["ball"]) < 1e-9
            done["outputs"]["checks_file"] = out_dir / f"{stem}_checks.txt"
            done["outputs"]["checks_file"].write_text(checks.checks_text(resolved["project"], done["checklist"]), encoding="utf-8")
            done["outputs"]["card"] = out_dir / f"{stem}_print_settings.txt"
            done["outputs"]["card"].write_text(checks.card_text(resolved["project"], done, resolved, calibrated), encoding="utf-8")
            done["outputs"]["colors"] = None
            if done["colors"] and not done["colors"]["error"]:
                progress("Saving the colour files…")
                moves = layout(done["parts"], pieces, resolved["printer"]["bed"])[0] if len(done["parts"]) > 1 else None
                done["outputs"]["colors"] = colors.write_files(done, part, pieces, moves, out_dir, resolved["printer"]["bed"])
        results[part["id"]] = done
    plate, kit = None, None
    stem = safe_name(resolved["project"])
    out_dir = path.parent / "output"
    flat = [r for r in results.values() if r.get("plate_solids") or r.get("prints")]
    several = len(flat) == len(results) and sum(r.get("count", 1) for r in flat) > 1 and only_part is None
    if write_files and only_part is None and out_dir.is_dir():
        for old in list(out_dir.glob(f"{stem}_plate*.stl")) + list(out_dir.glob(f"{stem}_plate*.3mf")) + [
                out_dir / f"{stem}_parts_list.txt", out_dir / f"{stem}_assembly.txt", out_dir / f"{stem}_in_colour.3mf"]:
            old.unlink(missing_ok=True)                     # made afresh below, if the project still has them
    if several:
        # several flat parts in one project: set them all down on as few plates as it takes, ready to print together
        progress("Laying the parts out on the printer's bed…")
        plates = pack([item for pid, r in results.items()
                       for item in (r.get("prints") or [{"id": pid, "solids": r["plate_solids"], "qty": r.get("count", 1), "colored": r.get("colored")}])],
                      resolved["printer"]["bed"])
        for n, pl in enumerate(plates, 1):
            pl["file"] = pl["file3mf"] = None
            pl["slots"] = sorted({slot for c in pl["colored"] for slot, _ in c["colored"]})
            if write_files:
                v, f, _ = joints.merged(pl["solids"])
                pl["file"] = out_dir / (f"{stem}_plate.stl" if len(plates) == 1 else f"{stem}_plate{n}.stl")
                trimesh.Trimesh(v, f, process=False).export(pl["file"])
                # the same plate for a multi-colour printer: every piece already on its filament number
                pl["file3mf"] = threemf.write(pl["file"].with_suffix(".3mf"), colors.objects_for_3mf(pl["colored"]), resolved["printer"]["bed"], title=stem)
        plate = {"fits": len(plates) == 1 and not plates[0]["too_big"], "file": plates[0]["file"], "count": len(flat),
                 "plates": plates, "minutes": sum(pl["minutes"] for pl in plates), "list": None}
        if write_files:
            plate["list"] = out_dir / f"{stem}_parts_list.txt"
            plate["list"].write_text(kit_parts_text(resolved["project"], results, plate), encoding="utf-8")
    solo = None
    if not several and only_part is None and len(flat) == len(results) == 1 and len(flat[0].get("slots") or []) > 1:
        # one part in more than one colour: its own file for a multi-colour printer
        r = flat[0]
        items = r.get("prints") or [{"id": next(iter(results)), "solids": r["plate_solids"], "qty": 1, "colored": r.get("colored")}]
        laid = pack(items, resolved["printer"]["bed"])
        solo = {"file": None, "slots": r["slots"]}
        if write_files and len(laid) == 1:
            solo["file"] = threemf.write(out_dir / f"{stem}_in_colour.3mf", colors.objects_for_3mf(laid[0]["colored"]), resolved["printer"]["bed"], title=stem)
    if resolved.get("kit") and only_part is None:
        progress("Putting the kit together…")
        spec = resolved["kit"]
        placed = kits.assembled(spec, results)
        shown = [m for _, m in placed]
        carried, _ = vehicle_kits.cargo_piece(spec, results)
        if carried is not None:                             # the model a trailer carries, standing inside it
            shown.append(carried)
        v, f, owner = joints.merged(shown)
        lo, hi = v.min(axis=0), v.max(axis=0)
        shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        v = v - shift                                       # in the middle of the bed for the view
        group = kits.groups(spec, results) + ([-1] if carried is not None else [])
        group = [g if g >= 0 else max(group) + 1 for g in group]      # what a trailer carries is a part of its own
        boxes = np.array([m.bounding_box() for m in shown])
        centres = []
        for g in range(max(group) + 1):                     # the middle of each printed part, for pulling the kit apart in the picture
            mine = boxes[[k for k, q in enumerate(group) if q == g]]
            centres.append([round(float(x), 2) for x in (mine[:, :3].min(axis=0) + mine[:, 3:].max(axis=0)) / 2 - shift])
        ids = list(results)
        kit = {"type": spec["type"], "title": kits.KITS[spec["type"]]["title"], "facts": kits.facts(spec, resolved["scale"]),
               "fields": kits.fields(spec), "checklist": kits.checks(spec, results, placed), "pieces": len(placed),
               "assembled": {"verts": v, "faces": f, "owner": owner, "part_of": [ids.index(pid) for pid, _ in placed]},
               "size": [round(float(x), 1) for x in hi - lo], "piece_part": group, "part_centres": centres,
               "colored": [(slot, m.translate(tuple(-shift))) for slot, m in kits.assembled_colored(spec, results)],
               "assembly": None}
        progress("Deciding what prints in one piece…")
        kit["one_piece"] = onepiece.plan_kit(spec, results, resolved["printer"]["bed"])
        kit["checklist"] = onepiece.check_items(kit["one_piece"]) + kit["checklist"]
        if write_files:
            kit["assembly"] = out_dir / f"{stem}_assembly.txt"
            kit["assembly"].write_text(kits.assembly_text(resolved["project"], spec, results), encoding="utf-8")
    return {"recipe": resolved, "problems": problems, "parts": results, "plate": plate, "kit": kit, "solo": solo}
