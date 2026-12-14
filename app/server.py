"""Articulator - the local server behind the 3D page.

Runs on this computer only (127.0.0.1). Nothing is uploaded anywhere.
The page asks for the current state about once a second; that is also when the
server notices that the recipe file was edited and saved in Notepad.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import calibrate, colors, dryfit, joints, keyring, kits, panels, project, recipe, repair, vehicle_kits, vehicles
from mechanisms import knuckle_hinge

ROOT = project.ROOT
STATIC = Path(__file__).resolve().parent / "static"
SETTINGS = ROOT / "settings.json"
LOG = ROOT / "articulator_log.txt"
PORT = int(os.environ.get("ARTICULATOR_PORT") or 8765)   # a second copy (for testing) can be given its own port

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Session:
    lock = threading.Lock()
    project: str | None = None
    building = False
    dirty = False
    progress = ""
    error: str | None = None
    problems: list = []
    result: dict | None = None      # the finished part being looked at
    results: dict = {}              # every finished part of the project, by id
    current: str | None = None      # the id of the part being looked at
    plate: dict | None = None       # all the project's flat parts laid out on plates, when it has several
    kit: dict | None = None         # the kit this project is built from, put together, if it has one
    solo: dict | None = None        # a single part printed in more than one colour: its colour file
    paint_timer = None              # waits for the brush to stop before building the strokes in
    finding = False                 # looking for the best spot for a guided joint
    drawing = False                 # ChatGPT is drawing a puzzle picture
    resolved: dict | None = None
    version = 0
    stamp = None                    # (mtime, size) of the recipe at the last build
    waiting = False                 # the last project is remembered but not built yet (it is built when you open it)


S = Session


class Strip:
    """The calibration test strips: being made, made, or loaded back from an earlier session."""
    making: str | None = None       # which strip is being made right now
    progress = ""
    error: str | None = None
    made: dict = {}                 # strip kind -> what calibrate.make_strip returned
    stamp: dict = {}                # strip kind -> the saved STL that mesh belongs to
    version = 0


class Fit:
    """The dry fit: a check being worked out, and the last answer with what to show for it."""
    busy = False
    progress = ""
    version = 0
    error: str | None = None
    result: dict | None = None      # the answer, as the page gets it
    scenes: list = []               # what to show: one or more lists of (role, solid)
    marks: list = []                # the red marks for each scene
    project: str | None = None      # the open project when the doors or joints were checked


ROLE = {"place": 0, "culprit": 1, "thing": 2}


def _fit_current(name):
    """The open project's own built parts, so the dry fit doesn't build it again (None for anything else)."""
    if name == S.project and S.resolved is not None and S.results and not S.building:
        if any(r.get("kind") == "part" for r in S.results.values()):
            return (S.resolved, S.results)
    return None


def _fit_job(action, body):
    say = lambda m: setattr(Fit, "progress", m)            # noqa: E731
    try:
        if action == "check":
            r = dryfit.check(body.get("thing"), body.get("place"), _fit_current, say)
            Fit.scenes, Fit.marks = [r.pop("scene")], [r.pop("marks")]
            Fit.result = {"kind": r["kind"], "fits": r["fits"], "words": r["words"], "list": None}
        elif action == "doors":
            spec = (S.resolved or {}).get("kit")
            if not spec:
                raise dryfit.CantCheck("Open a kit with doors first.")
            say("Opening every door…")
            swings = dryfit.swing_doors(spec, S.results)
            if not swings:
                raise dryfit.CantCheck("This kit has no doors.")
            target = {"spec": spec, "results": S.results}
            pieces = dryfit.kit_pieces(target, doors_open=True)
            hit = next((s_ for s_ in swings if s_["hit"]), None)
            Fit.scenes = [[("culprit" if hit and pid == hit["hit"]["part"] else "place", solid) for pid, _, solid in pieces]]
            Fit.marks = [[s_["hit"]["where"] for s_ in swings if s_["hit"]]]
            item = dryfit.door_items(swings)[0]
            Fit.result = {"kind": "doors", "fits": not hit, "words": item["text"], "list": item["details"]}
        elif action == "poses":
            r = S.result
            if not r or not r.get("piece_solids") or not any(j.get("ok") for j in r.get("joints") or []):
                raise dryfit.CantCheck("Open a model with joints first.")
            res = dryfit.poses(r["piece_solids"], r["joints"], say)
            Fit.scenes, Fit.marks = [], []
            for one in res:
                scene, marks = dryfit.pose_scene(r["piece_solids"], one) if one["worst"] else ([("place", p) for p in r["piece_solids"]], [])
                Fit.scenes.append(scene)
                Fit.marks.append(marks)
            items = dryfit.pose_items(res)
            warns = [i for i in items if i["level"] == "warn"]
            Fit.result = {"kind": "poses", "fits": not warns,
                          "words": (f"{len(warns)} of {len(items)} joints can't bend as far as they should." if warns else
                                    f"All {len(items)} joints bend as far as they should in every direction, and nothing hits anything."),
                          "list": [{"title": i["title"].replace("Pose test: ", ""), "level": i["level"], "text": i["text"]} for i in items]}
        Fit.project = S.project
        Fit.error = None
    except dryfit.CantCheck as e:
        Fit.error, Fit.result, Fit.scenes = str(e), None, []
    except Exception:
        _log_crash()
        Fit.error, Fit.result, Fit.scenes = ("Something went wrong in the dry fit. The details are saved in articulator_log.txt in the "
                                             "Articulator folder - show that file to Claude."), None, []
    Fit.version += 1
    Fit.busy = False


def _fit_mesh(n=0):
    """One of the dry fit's scenes as a mesh, centred on the bed, with its marks moved to match: (verts, faces, roles, marks, size)."""
    scene = Fit.scenes[n]
    v, f, owner = joints.merged([s_ for _, s_ in scene])
    roles = np.array([ROLE[r] for r, _ in scene], dtype=np.uint8)[owner]
    lo, hi = v.min(axis=0), v.max(axis=0)
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    marks = [[round(float(x), 3) for x in np.asarray(p) - shift] for p in Fit.marks[n] if p is not None]
    return v - shift, f, roles, marks, [round(float(x), 1) for x in hi - lo]


def _make_strip(kind):
    try:
        done = calibrate.make_strip(kind, progress=lambda m: setattr(Strip, "progress", m))
        Strip.made[done["kind"]] = done
        Strip.stamp[done["kind"]] = _stamp(done["stl"])
        Strip.error = None
    except ValueError as e:
        Strip.error = str(e)
    except Exception:
        _log_crash()
        Strip.error = "Something went wrong making the test strip. The details are saved in articulator_log.txt in the Articulator folder - show that file to Claude."
    Strip.version += 1
    Strip.making = None


def _strip(kind="ball"):
    """The strip to show: the one just made, or the one saved on disk by an earlier session."""
    kind = calibrate.strip_kind(kind)
    files = calibrate.strip_files(kind)
    stamp = _stamp(files["stl"])
    if stamp is None:
        return None
    if kind not in Strip.made or Strip.stamp.get(kind) != stamp:
        try:
            verts, faces = repair.load_any(files["stl"])
            verts, faces = repair._merge_points(verts, faces)
            piece = repair._components(faces, len(verts))
            owner = np.zeros(len(verts), dtype=np.uint8)
            owner[faces] = (piece % 250)[:, None]              # every point of a triangle belongs to that triangle's piece
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            verts = verts - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            Strip.made[kind] = {"kind": kind, "stl": files["stl"], "step": files["step"], "how_to": files["how_to"],
                                "folder": files["stl"].parent, "size": [float(x) for x in np.round(hi - lo, 1)],
                                "pieces": int(piece.max()) + 1, "verts": verts, "faces": faces, "owner": owner}
            Strip.stamp[kind] = stamp
            Strip.version += 1
        except Exception:
            _log_crash()
            return None
    return Strip.made[kind]


def _calibration_state():
    kinds = calibrate.status()
    for k in kinds:
        made = None if Strip.making else _strip(k["kind"])
        k["made"] = None if made is None else {"file": made["stl"].name, "how_to": made["how_to"].name, "size": made["size"],
                                               "pieces": made["pieces"]}
    return {
        "kinds": kinds,
        "making": Strip.making, "progress": Strip.progress, "error": Strip.error, "version": Strip.version,
        "differs": (S.resolved or {}).get("calibration_differs", {}),
        "project_gaps": (S.resolved or {}).get("calibration"),
        "material": ((S.resolved or {}).get("printer") or {}).get("material", "PLA"),
    }


def _load_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_settings(**changes):
    data = _load_settings()
    data.update(changes)
    SETTINGS.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _stamp(path: Path):
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _log_crash():
    with LOG.open("a", encoding="utf-8") as f:
        f.write(traceback.format_exc() + "\n")


def _say(msg):
    S.progress = msg


def _build_loop(first=None):
    """Runs on a background thread. `first` is an optional job to do before building (creating a new project)."""
    while True:
        path = project.recipe_path(S.project) if S.project else None
        name = S.project
        if path is None and first is None:                   # nothing to build (a new model that couldn't be read)
            with S.lock:
                S.building, S.dirty = False, False
            return
        try:
            if first is not None:
                job, first = first, None
                try:
                    job()
                finally:
                    name = S.project                         # (a new project that failed to open is no project)
                path = project.recipe_path(S.project)
            S.stamp = _stamp(path)           # noted before anything can fail, or a broken recipe rebuilds for ever
            recipe.record_calibration(path)
            S.stamp = stamp = _stamp(path)
            out = project.build(path, progress=_say)
            if S.project != name:                    # another project was opened while this one built: throw this away
                raise _Superseded()
            S.stamp = stamp
            S.resolved = out["recipe"]
            S.results = out["parts"]
            S.plate = out.get("plate")
            S.kit = out.get("kit")
            S.solo = out.get("solo")
            if S.current not in S.results:
                S.current = next(iter(S.results))
            S.result = S.results[S.current]
            S.problems = out["problems"]
            S.error = None
        except _Superseded:
            pass                                         # (the loop goes round again for the project now open)
        except project.BuildStopped as e:
            if S.project == name:
                S.problems = e.problems
                S.error = None
        except repair.RepairFailed as e:
            if S.project == name:
                S.error = str(e)
                S.problems = []
        except MemoryError:
            S.error = "This computer ran out of memory working on the model. Close other programs, or lower 'triangles' in the recipe, and try again."
        except Exception:
            _log_crash()
            S.error = "Something went wrong inside Articulator while building. The details are saved in articulator_log.txt in the Articulator folder - show that file to Claude."
        S.version += 1
        with S.lock:
            if S.project != name:                         # (never stop with another project's build showing)
                S.dirty = True
            if S.dirty:
                S.dirty = False
                continue
            S.building = False
            return


class _Superseded(Exception):
    """A build finished for a project that is no longer the open one."""


def start_build(first=None):
    with S.lock:
        if S.building:
            S.dirty = True
            return
        S.building = True
        S.progress = "Starting…"
    threading.Thread(target=_build_loop, args=(first,), daemon=True).start()


def open_project(name: str, build=True):
    """Make this the project being worked on. With build=False (when Articulator starts) it is only remembered:
    building it can take a while, so that waits until you open it ("Carry on")."""
    S.project = name
    S.waiting = not build
    S.result = None
    S.results, S.current, S.plate, S.kit = {}, None, None, None
    S.resolved = None
    S.problems = []
    S.error = None
    S.stamp = None
    S.version += 1
    _save_settings(last_project=name)
    if build:
        start_build()


# ----------------------------------------------------------------------------
# Pages and data
# ----------------------------------------------------------------------------
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "[::1]")
# changes that don't belong to one project (new projects, opening one, fonts, calibration...): the project check skips them
NOT_PROJECT = ("/api/open", "/api/new", "/api/new_clay", "/api/new_maker", "/api/new_design", "/api/new_door", "/api/new_part",
               "/api/fonts", "/api/chatgpt/test", "/api/chatgpt/accounts", "/api/fal/key", "/api/calibrate", "/api/reveal", "/api/ready_part", "/api/design/import",
               "/api/fit", "/api/kit_save", "/api/rename", "/api/duplicate", "/api/coach/plan", "/api/coach/ask", "/api/coach/look",
               "/api/coach/sculpt", "/api/coach/blueprint", "/api/coach/target")
# changes the page writes into the open project's recipe: undone if they would leave a recipe the reader refuses
RECIPE_WRITES = ("/api/set", "/api/joint", "/api/maker", "/api/design", "/api/colors", "/api/edits", "/api/hollow", "/api/smooth",
                 "/api/keyring", "/api/part", "/api/kit", "/api/door", "/api/add_part", "/api/delete_part", "/api/select",
                 "/api/sculpt/paint_parts")


def _host_ok(value):
    host = (value or "").strip().lower()
    if not host:
        return True
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.split("/", 1)[0]
    if host.startswith("["):
        host = host.split("]", 1)[0] + "]"
    else:
        host = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    return host in LOCAL_HOSTS


def _recipe_refused(path):
    """The first error the recipe reader finds, or None."""
    try:
        _, problems = recipe.read(path)
    except Exception:                                   # noqa: BLE001
        return "The recipe couldn't be read."
    bad = [q for q in problems if q.get("level", "error") == "error"]
    return bad[0]["text"] if bad else None


@app.middleware("http")
async def guard(request: Request, call_next):
    """Only Articulator's own page, on this computer, may talk to it (another web page open in the browser can't send it
    commands). A change sent for one project after another was opened is refused, and a change that would leave the recipe
    unreadable is undone, with a plain message."""
    if not _host_ok(request.headers.get("host")) or not _host_ok(request.headers.get("origin")):
        return JSONResponse({"error": "Only Articulator's own page can do that."}, status_code=403)
    path_ = request.url.path
    if request.method != "POST" or not path_.startswith("/api/"):
        return await call_next(request)
    sent_for = urllib.parse.unquote(request.headers.get("x-project") or "")
    if sent_for and path_ not in NOT_PROJECT and sent_for != (S.project or ""):
        return JSONResponse({"error": f"That change was for {sent_for}, but {S.project or 'another project'} is open now, so it wasn't saved."},
                            status_code=409)
    recipe_file = project.recipe_path(S.project) if S.project and path_ in RECIPE_WRITES else None
    before = recipe_file.read_text(encoding="utf-8") if recipe_file is not None and recipe_file.exists() else None
    was_bad = _recipe_refused(recipe_file) if before is not None else None
    response = await call_next(request)
    if before is not None and not was_bad and recipe_file.exists() and recipe_file.read_text(encoding="utf-8") != before:
        why = _recipe_refused(recipe_file)
        if why:
            recipe_file.write_text(before, encoding="utf-8")         # put it back as it was: the change didn't fit
            start_build()
            return JSONResponse({"error": "That change didn't fit, so I put things back as they were. " + why}, status_code=400)
    return response


@app.middleware("http")
async def no_cache(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
def state():
    if S.project and not S.building and not S.waiting:
        path = project.recipe_path(S.project)
        if _stamp(path) != S.stamp:          # the recipe was saved in Notepad
            start_build()
    return {
        "version": S.version,
        "building": S.building or S.finding,
        "waiting": S.waiting,
        "progress": S.progress,
        "error": S.error,
        "problems": S.problems,
        "project": S.project,
        "projects": project.list_projects(),
        "has_model": S.result is not None,
        "part": S.current,
        "scale": (S.resolved or {}).get("scale", 24.0),
        "parts": [{"id": pid, "title": r.get("title") or ("Test door" if r.get("kind") == "door" else "Model")} for pid, r in S.results.items()],
        "calibration": _calibration_state(),
        "kits": [q["name"] for q in recipe.kit_presets()],
        "fit": {"busy": Fit.busy, "progress": Fit.progress, "version": Fit.version},
    }


@app.get("/api/fit")
def fit_state():
    """The dry fit's last answer, and what the open project offers to check."""
    out = {"busy": Fit.busy, "version": Fit.version, "error": Fit.error, "result": Fit.result, "scenes": []}
    for n in range(len(Fit.scenes)):
        _, _, _, marks, size = _fit_mesh(n)
        out["scenes"].append({"marks": marks, "size": size})
    r = S.result or {}
    out["can_doors"] = bool((S.resolved or {}).get("kit")) and any((q.get("dims") or {}).get("doors") for q in S.results.values())
    out["can_poses"] = bool(r.get("piece_solids")) and any(j.get("ok") for j in r.get("joints") or [])
    return out


@app.get("/api/fit_items")
def fit_items():
    return {"items": dryfit.items()}


@app.post("/api/fit")
async def fit_start(request: Request):
    """Start a dry fit check: "check" (will this fit), "doors" or "poses" (for the open project)."""
    body = await request.json()
    action = body.get("action")
    if action not in ("check", "doors", "poses"):
        return _fail("I don't know that check.")
    if Fit.busy:
        return _fail("I'm still working out the last check. Try again in a moment.", 409)
    if S.building and action != "check":
        return _fail("I'm still building. Try again in a moment.", 409)
    Fit.busy, Fit.progress = True, "Starting…"
    threading.Thread(target=_fit_job, args=(action, body), daemon=True).start()
    return {"ok": True}


def _plate_info():
    """The project's plates, in words the page can show."""
    p = S.plate
    if not p:
        return None
    name = lambda f: f.name if f else None                     # noqa: E731
    out = {"file": name(p["file"]), "fits": p["fits"], "count": p["count"], "plates": None}
    if p.get("plates"):
        plates = []
        for pl in p["plates"]:
            boxes = np.array([s.bounding_box() for s in pl["solids"]])
            size = (boxes[:, 3:].max(axis=0) - boxes[:, :3].min(axis=0)).tolist()
            plates.append({"file": name(pl["file"]), "time": project.hours_words(pl["minutes"]), "too_big": pl["too_big"],
                           "file3mf": name(pl.get("file3mf")), "slots": pl.get("slots") or [],
                           "size": [round(x, 1) for x in size],
                           "parts": ", ".join(pid + (f" x {q}" if q > 1 else "") for pid, q in pl["parts"].items())})
        out.update(plates=plates, time=project.hours_words(p["minutes"]), list=name(p.get("list")),
                   prints=sum(q for pl in p["plates"] for q in pl["parts"].values()))
    return out


def _kit_info():
    k = S.kit
    if not k:
        return None
    return {"type": k["type"], "title": k["title"], "facts": k["facts"], "fields": k["fields"], "checklist": k["checklist"],
            "pieces": k["pieces"], "size": k["size"], "assembly": k["assembly"].name if k["assembly"] else None,
            "piece_part": k["piece_part"], "part_centres": k["part_centres"],
            "one_piece": None if not k.get("one_piece") else {"now": k["one_piece"]["now"], "planned": k["one_piece"]["planned"]}}


def _current_part(resolved):
    """The recipe's entry for the part being looked at (the first one if that part has gone)."""
    return next((q for q in resolved["parts"] if q["id"] == S.current), resolved["parts"][0])


def _points(arr, limit=1500):
    arr = np.asarray(arr)
    return np.round(arr[:limit], 2).tolist()


@app.get("/api/model")
def model():
    r = S.result
    if r is None:
        return JSONResponse({"none": True})
    part = r["part"]
    if r.get("kind") == "maker":
        from . import makers
        out = r["outputs"]
        name = lambda f: f.name if f else None                 # noqa: E731
        t = makers.TEMPLATES[r["template"]]
        return {"kind": "maker", "project": S.project, "id": part["id"], "template": r["template"], "title": t["title"], "about": t["about"],
                "outputs": t["outputs"], "output": r["output"], "settings": part["settings"], "notes": r["notes"], "warnings": r["warnings"],
                "checklist": r["checklist"], "size": r["after"]["size"], "bed": S.resolved["printer"]["bed"], "built": r["jointed"] is not None,
                "slots": r["slots"], "filaments": r.get("filaments") or colors.SLOT_COLORS, "geo": r.get("geo"), "handles": r.get("handles"),
                "files": {**{k: name(out[k]) for k in ("stl", "3mf", "svg", "dxf", "checks_file")},
                          "plates": [{"title": pl["title"], "stl": name(pl["stl"]), "3mf": name(pl["3mf"])} for pl in r.get("plates") or []],
                          "extra": [{"file": name(e["file"]), "what": e["what"]} for e in r.get("extra") or []]},
                "recipe": project.recipe_path(S.project).name, "folder": str(project.PROJECTS / S.project)}
    if r.get("kind") == "design":
        out = r["outputs"]
        name = lambda f: f.name if f else None                 # noqa: E731
        return {"kind": "design", "project": S.project, "id": part["id"], "shapes": r["shapes"], "labels": r["labels"],
                "notes": r["notes"], "checklist": r["checklist"], "size": r["after"]["size"], "bed": S.resolved["printer"]["bed"],
                "pieces": r["jointed"]["pieces"] if r["jointed"] else 0, "built": r["jointed"] is not None,
                "print": name(out["print"]), "step": name(out["step"]), "checks_file": name(out["checks_file"]),
                "prints": [name(f) for f in out.get("prints") or []], "fit_gap": design_fit_gap(),
                "colour_file": name(out.get("3mf")), "colours": r.get("colour_slots") or [], "filaments": colors.SLOT_COLORS[:4],
                "sizes": part.get("sizes") or {}, "sets": part.get("sets") or {}, "set": part.get("set"),
                "size_values": r.get("size_values") or {},
                "wiggles": r.get("wiggles") or {},
                "recipe": project.recipe_path(S.project).name, "folder": str(project.PROJECTS / S.project)}
    if r.get("kind") == "door":
        d = r["dims"]
        keep = ("door_w", "door_h", "thickness", "frame", "barrel_d", "knuckles", "knuckle_len", "pin_d", "bore_d", "bore_relief_d",
                "two_stage", "tight", "relief", "clearance", "bore_comp", "stop", "small")
        return {
            "kind": "door", "project": S.project, "id": part["id"],
            "recipe": project.recipe_path(S.project).name, "folder": str(project.PROJECTS / S.project),
            "bed": S.resolved["printer"]["bed"], "size": r["after"]["size"], "volume_cm3": r["after"]["volume_cm3"],
            "dims": {k: (round(d[k], 3) if isinstance(d[k], float) else d[k]) for k in keep},
            "asked": {"knuckles": part["hinge"]["knuckles"], "clearance": part["hinge"]["clearance"], "tight": part["hinge"]["tight"]},
            "notes": r["notes"], "axis": r["axis"], "pieces": 2, "checklist": r["checklist"],
            "usual_gap": S.resolved["calibration"]["hinge"],
            "print": r["outputs"]["print"].name if r["outputs"]["print"] else None,
            "step": r["outputs"]["step"].name if r["outputs"]["step"] else None,
            "card": r["outputs"]["card"].name if r["outputs"]["card"] else None,
            "checks_file": r["outputs"]["checks_file"].name if r["outputs"]["checks_file"] else None,
        }
    if r.get("kind") == "part":
        out = r["outputs"]
        name = lambda f: f.name if f else None                 # noqa: E731
        return {
            "kind": "part", "project": S.project, "id": part["id"], "title": r["title"], "facts": r["facts"], "fields": r["fields"],
            "notes": r["notes"], "flip": r["flip"], "recipe": project.recipe_path(S.project).name,
            "folder": str(project.PROJECTS / S.project), "bed": S.resolved["printer"]["bed"], "size": r["after"]["size"],
            "pieces": r["jointed"]["pieces"], "piece_part": r["jointed"]["piece_part"], "part_centres": r["jointed"]["part_centres"],
            "parts": r["parts"], "checklist": r["checklist"], "one_print": r["dims"]["kind"] == "print-in-place",
            "print": name(out["print"]), "all_parts": name(out["all_parts"]), "parts_list": name(out["parts_list"]),
            "part_files": [f.name for f in out["files"]], "fits_one_plate": r["fits_one_plate"],
            "card": name(out["card"]), "checks_file": name(out["checks_file"]), "step": name(out["step"]),
            "print_note": r.get("print_note"), "can_add": part["type"] in panels.TYPES,
            "corner": r["corner"]["size"] if r.get("corner") else None,
            "plate": _plate_info(), "kit": _kit_info(), "doors": r.get("doors") or [], "in_kit": bool(r.get("kit")),
            "slots": r.get("slots") or [1], "filaments": colors.SLOT_COLORS,
            "solo": S.solo["file"].name if S.solo and S.solo.get("file") else None,
            "count": r.get("count", 1),
        }
    return {
        "kind": "model",
        "project": S.project,
        "id": part["id"],
        "file": part["file"].name,
        "height": part["height"],
        "up": part["up"], "front": part["front"],
        "repair": {k: recipe._tidy(v) if not isinstance(v, bool) else v for k, v in part["repair"].items()},
        "bed": S.resolved["printer"]["bed"],
        "joint_min": recipe.joint_min_mm(S.resolved),
        "before": r["before"], "after": r["after"], "steps": r["steps"],
        "marks": {k: _points(v) for k, v in r["marks"].items()},
        "thin_spots": r["thin_spots"], "fused_spots": r["fused_spots"], "touch_spots": r["touch_spots"],
        "remeshed": r["remeshed"], "thickened": r["thickened"],
        "saved_stl": r["saved_stl"].name, "saved_report": r["saved_report"].name,
        "folder": str(part["file"].parent),
        "recipe": project.recipe_path(S.project).name,
        "joints": [_joint_card(j) for j in r["joints"]],
        "pose_sides": _pose_sides(r),
        "keyring": _keyring_info(r),
        "sculpted": int(r.get("sculpted") or 0),
        "hollow": part.get("hollow"), "print_info": r.get("print_info"), "smooth": part.get("smooth") or 0,
        "clay_rebuilt": _clay_rebuilt(part),
        "edits": [{"do": e["do"], "shape": e["shape"], "label": e["label"], "at": [round(float(x), 2) for x in e["at_mm"]],
                   "axis": [round(float(x), 4) for x in e["axis"]], "size": e.get("size")} for e in (r.get("edits") or [])],
        "edit_notes": r.get("edit_notes") or [],
        "spine": None if not r.get("spine") else {k: v for k, v in r["spine"].items() if k != "joints"},
        "checks": r.get("checks", []),
        "joint_types": recipe.JOINT_TYPES,
        "picture_prompts": _picture_prompts(),
        "checklist": r.get("checklist", []),
        "card": r["outputs"]["card"].name if r["outputs"].get("card") else None,
        "checks_file": r["outputs"]["checks_file"].name if r["outputs"].get("checks_file") else None,
        "usual_gap": S.resolved["calibration"]["ball"],
        "pieces": r["jointed"]["pieces"] if r["jointed"] else 0,
        "mode": part["mode"],
        "parts": r.get("parts", []),
        "piece_part": r["jointed"]["piece_part"] if r["jointed"] else [],
        "part_centres": r["jointed"]["part_centres"] if r["jointed"] else [],
        "part_files": [f.name for f in r["outputs"]["parts"]],
        "all_parts": r["outputs"]["all_parts"].name if r["outputs"]["all_parts"] else None,
        "parts_list": r["outputs"]["parts_list"].name if r["outputs"]["parts_list"] else None,
        "fits_one_plate": r["outputs"]["fits_one_plate"],
        "flexi": r["outputs"]["flexi"].name if r["outputs"]["flexi"] else None,
        "samples": [f.name for f in r["outputs"]["samples"]],
        "colors": _colors_info(r, part),
    }


def _clay_rebuilt(part):
    """True if this model's clay was rebuilt into a new file (fine detail saved, or evened out) and can go back."""
    from . import clay
    return clay.snapshot_files(part["file"].parent, part["id"])[0].exists()


def _colors_info(r, part):
    """What the page needs to know about a model's colours."""
    c = r.get("colors")
    if c is None:
        found = colors.find_picture(part["file"])
        return {"on": False, "picture_found": found.name if found else None}
    saved = r["outputs"].get("colors") or {}
    mine = part.get("colors") or {}
    return {"on": True, "error": c["error"], "count": c["count"], "depth": c["depth"], "picture": c["picture"], "strokes": c["strokes"], "plain": c.get("plain", False),
            "edited": bool(c["strokes"] or mine.get("change") or mine.get("merge")),
            "slots": c["slots"], "auto": c["auto"], "file": saved["file"].name if saved else None, "prints": saved.get("prints", 0)}


def _pct(r, point):
    """A spot on the model as shown (mm) -> percent of the model's first box, the way the recipe keeps positions.
    A slice may have lowered the model onto the bed; positions are kept as if it hadn't."""
    p = [float(x) for x in point][:3]
    p[2] += float(r.get("drop") or 0.0)
    return project.mm_to_percent(p, r["after"]["size"])


def _keyring_info(r):
    k = r.get("keyring")
    if not k:
        return None
    return {"at": [round(float(x), 2) for x in k["at"]], "normal": [round(float(x), 4) for x in k["normal"]],
            "hole": float(k["hole"]), "thick": float(k["thick"]), "words": k.get("words") or k.get("warn")}


@app.post("/api/sculpt")
async def sculpt_save(request: Request):
    """The sculpting done in the 3D view: every point of the model, where it is now. Kept beside the recipe, never in the model file."""
    from . import sculpt
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    base = r.get("sculpt_base")
    blob = await request.body()
    if base is None or len(blob) != len(base) * 12:
        return _fail("The model changed while you were sculpting, so I couldn't keep those strokes. Please do them again.")
    moved = np.frombuffer(blob, dtype="<f4").reshape(-1, 3) + [0.0, 0.0, float(r.get("drop") or 0.0)]    # as it was before lowering
    if not np.isfinite(moved).all():
        return _fail("I couldn't read that sculpting.")
    file = sculpt.file_for(path.parent, part["id"])
    n = sculpt.save(file, base, moved, part["height"])
    recipe.set_sculpt(path, part["id"], file.name if n else None)
    start_build()
    return {"ok": True, "moved": n}


@app.post("/api/edits")
def edits_set(body: dict):
    """Add a slice or a shape where the model was clicked, or take one away. Always by writing the recipe."""
    from . import edits
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    items = [dict(e) for e in part.get("edits") or []]
    action = body.get("action")
    try:
        if action == "add":
            it = body["item"]
            do = str(it["do"])
            if do not in edits.KINDS:
                raise ValueError
            drawn = do in edits.DRAWN
            new = {"do": do, "shape": None if do == "slice" or drawn else str(it["shape"]),
                   "at": _pct(r, [float(x) for x in it["at"]][:3]),
                   "axis": [float(x) for x in it["axis"]][:3]}
            if drawn:
                pts = [[round(float(x), 2), round(float(y), 2)] for x, y in it["outline"]][:edits.MOST_POINTS]
                if len(pts) < 3 or not all(abs(v) <= 2000 for q in pts for v in q):
                    raise ValueError
                new["outline"] = pts
            elif do != "slice":
                if new["shape"] not in edits.SHAPES:
                    raise ValueError
                new["size"] = [round(min(edits.LARGEST_MM, max(edits.SMALLEST_MM, float(x))), 2) for x in it["size"]][:3]
            if len(new["at"]) != 3 or len(new["axis"]) != 3 or sum(x * x for x in new["axis"]) < 1e-9:
                raise ValueError
            items.append(new)
        elif action == "remove":
            del items[int(body["index"])]
        elif action == "clear":
            items = []
        else:
            return _fail("I don't know that action.")
    except (TypeError, ValueError, KeyError, IndexError):
        return _fail("I couldn't read that slice or shape. Click right on the model and try again.")
    recipe.set_edits(path, part["id"], items)
    start_build()
    return {"ok": True}


@app.post("/api/sculpt/clear")
def sculpt_clear():
    """Take all the sculpting off. The file is kept aside as a spare, in case it was a mistake. If the clay was rebuilt
    into a new file (fine detail saved, or evened out), the model goes back to how it was before the first of those;
    the newer clay files stay beside the recipe."""
    from . import clay, sculpt
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    file = sculpt.file_for(path.parent, part["id"])
    if file.exists():
        file.replace(file.with_name(file.stem + "_spare.npz"))
    text, strokes = clay.snapshot_files(path.parent, part["id"])
    if text.exists():                                          # the clay was rebuilt into a new file: go back before that
        recipe.restore_part(path, part["id"], text)
        if strokes.exists():
            strokes.replace(file)
        text.unlink()
    else:
        recipe.set_sculpt(path, part["id"], None)
    start_build()
    return {"ok": True}


@app.post("/api/hollow")
def hollow_set(body: dict):
    """Hollow the model out for printing, or make it solid again. Always by writing the recipe."""
    from . import printprep
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    if body.get("off"):
        recipe.set_hollow(path, part["id"], None)
    else:
        try:
            wall = float(body["wall"])
            drain = float(body.get("drain") or 0)
        except (TypeError, ValueError, KeyError):
            return _fail("Type the wall thickness in mm.")
        if not printprep.WALL_RANGE[0] <= wall <= printprep.WALL_RANGE[1]:
            return _fail(f"The wall should be {printprep.WALL_RANGE[0]:g} to {printprep.WALL_RANGE[1]:g} mm.")
        if drain and not printprep.DRAIN_RANGE[0] <= drain <= printprep.DRAIN_RANGE[1]:
            return _fail(f"The drain holes should be {printprep.DRAIN_RANGE[0]:g} to {printprep.DRAIN_RANGE[1]:g} mm (or 0 for none).")
        recipe.set_hollow(path, part["id"], {"wall": wall, "drain": drain})
    start_build()
    return {"ok": True}


_INSPECT = {"key": None, "out": None}


def _inspect_arrays(which):
    r = S.result
    if r is None:
        return None, None, None
    if r.get("kind") in ("door", "part", "design", "maker") or which == "jointed":
        j = r.get("jointed")
        if not j:
            return None, None, None
        return j["verts"], j["faces"], r.get("piece_solids")
    return r["verts"], r["faces"], None


@app.get("/api/inspect")
def inspect_get(which: str = "after"):
    """Wall thickness (a colour for every point), will it tip, overlapping parts and overhangs, for the Inspect card."""
    from . import inspect
    if S.building:
        return _fail("I'm still building. Try again in a moment.", 409)
    v, f, pieces = _inspect_arrays(which)
    if v is None:
        return _fail("There's nothing built to look at yet.")
    key = (id(S.result), which, len(f))
    if _INSPECT["key"] != key:
        try:
            _INSPECT["out"], _INSPECT["key"] = inspect.report(v, f, pieces), key
        except Exception:                                          # noqa: BLE001
            return _fail("I couldn't look at this one closely.")
    return _INSPECT["out"]


@app.post("/api/buildsheet")
def buildsheet_make(body: dict | None = None):
    """A build sheet (PDF) in the output folder: pictures with sizes, the parts list, notes and checks."""
    from . import buildsheet, repair
    r = S.result
    if not S.project or r is None:
        return _fail("Open a project first.")
    if S.building:
        return _fail("I'm still building. Try again in a moment.", 409)
    v, f, pieces = _inspect_arrays("jointed" if r.get("jointed") else "after")
    if v is None:
        return _fail("There's nothing built to put on a sheet yet.")
    if not pieces:
        pieces = [repair.to_manifold(np.asarray(v, dtype=np.float64), np.asarray(f))]
    names = [p.name for p in (r.get("outputs") or {}).get("prints") or []] or None
    if names and len(names) != len(pieces):
        names = None
    out = project.PROJECTS / S.project / "output"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{S.project}_build_sheet.pdf"
    title = S.project.replace("_", " ").strip().capitalize()
    try:
        buildsheet.make(path, title, v, f, buildsheet.parts_of(pieces, names), list(r.get("notes") or []), list(r.get("checklist") or []))
    except PermissionError:
        return _fail("The build sheet is open in another program. Close it and try again.")
    if (body or {}).get("open", True):
        try:
            os.startfile(path)
        except Exception:                                          # noqa: BLE001 - made, just not opened
            pass
    return {"ok": True, "file": path.name}


@app.post("/api/smooth")
def smooth_set(body: dict):
    """Smooth a model's skin (gentle passes that keep its size), or take the smoothing away (0)."""
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a model first.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    try:
        passes = max(0, min(20, int(body.get("passes", 0))))
    except (TypeError, ValueError):
        return _fail("Pick how much to smooth it.")
    recipe.set_smooth(path, _current_part(resolved)["id"], passes)
    start_build()
    return {"ok": True}


@app.post("/api/reference")
async def reference_set(request: Request):
    """A picture to sculpt from (from the front or the side), kept in the project folder. An empty body takes it away."""
    side = request.query_params.get("side") if request.query_params.get("side") in ("side", "bed") else "front"
    if not S.project:
        return _fail("Open a project first.")
    folder = project.PROJECTS / S.project
    for old in folder.glob(f"reference_{side}.*"):
        old.unlink(missing_ok=True)
    blob = await request.body()
    if not blob:
        return {"ok": True}
    name = urllib.parse.unquote(request.headers.get("x-file-name", "picture.png"))
    ext = Path(name).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        return _fail("That isn't a picture I can show. Use a .png or .jpg.")
    if len(blob) > 25_000_000:
        return _fail("That picture is too big (over 25 MB).")
    (folder / f"reference_{side}{ext}").write_bytes(blob)
    return {"ok": True}


@app.get("/api/reference/which")
def reference_which():
    """Which reference pictures this project has (so the page only asks for ones that are there)."""
    if not S.project:
        return {"front": False, "side": False, "bed": False}
    folder = project.PROJECTS / S.project
    return {side: any(folder.glob(f"reference_{side}.*")) for side in ("front", "side", "bed")}


@app.get("/api/reference")
def reference_get(side: str = "front"):
    side = side if side in ("side", "bed") else "front"
    if not S.project:
        return Response(status_code=404)
    found = sorted((project.PROJECTS / S.project).glob(f"reference_{side}.*"))
    if not found:
        return Response(status_code=404)
    kinds = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}
    return Response(found[0].read_bytes(), media_type=kinds.get(found[0].suffix.lower(), "application/octet-stream"),
                    headers={"Cache-Control": "no-store"})


@app.post("/api/keyring")
def keyring_set(body: dict):
    """Put a keyring loop where the model was clicked, change its hole, or take it off. Always by writing the recipe."""
    r = S.result
    if not S.project or r is None:
        return _fail("Open a model first.")
    if r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("A keyring loop goes on a sculpted model.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part_id = _current_part(resolved)["id"]
    action = body.get("action")
    try:
        if action == "remove":
            recipe.set_keyring(path, part_id, None)
        elif action == "place":
            point = [float(x) for x in body["point"]][:3]
            normal = [float(x) for x in body["normal"]][:3]
            if len(point) != 3 or len(normal) != 3:
                raise ValueError
            recipe.set_keyring(path, part_id, {"at": _pct(r, point), "normal": normal})
        elif action == "size":
            current = _current_part(resolved).get("keyring")
            if not current:
                return _fail("Add the keyring loop first.")
            hole = float(body["hole"])
            if not keyring.SMALLEST["hole"] <= hole <= keyring.LARGEST["hole"]:
                return _fail(f"The hole should be between {keyring.SMALLEST['hole']:g} and {keyring.LARGEST['hole']:g} mm.")
            thick = max(keyring.THICK_MM, round(hole * 0.5, 1))       # a bigger hole gets a stronger ring
            recipe.set_keyring(path, part_id, {"hole": hole, "thick": min(thick, keyring.LARGEST["thick"])})
        else:
            return _fail("I don't know that keyring action.")
    except (TypeError, ValueError, KeyError):
        return _fail("I couldn't read where the loop should go. Click right on the model.")
    start_build()
    return {"ok": True}


def _pose_sides(r):
    """Which pieces move when each joint bends (kept with the result, it only changes when the model is rebuilt)."""
    if not r.get("piece_solids") or not any(j.get("ok") for j in r.get("joints") or []):
        return {}
    if "_pose_sides" not in r:
        r["_pose_sides"] = dryfit.pose_sides(r["piece_solids"], r["joints"])
    return r["_pose_sides"]


def _pose_light(r):
    """A lighter copy of every piece, for quick bump checks while a part is being dragged."""
    if "_pose_light" not in r:
        r["_pose_light"] = [dryfit._light(p) for p in r["piece_solids"]]
    return r["_pose_light"]


@app.post("/api/pose")
def pose(body: dict):
    """The person is bending the model by hand: say which pieces bump into each other in this pose."""
    r = S.result
    if not r or not r.get("piece_solids"):
        return _fail("Open a model with joints first.")
    sides = _pose_sides(r)
    try:
        turns = {str(k): [float(x) for x in v][:9] for k, v in (body.get("turns") or {}).items() if str(k) in sides}
        if any(len(v) != 9 for v in turns.values()):
            raise ValueError
    except (TypeError, ValueError, AttributeError):
        return _fail("I couldn't read that pose.")
    if not turns:
        return {"hits": [], "version": S.version}
    pieces = r["piece_solids"]
    light = None if body.get("exact") else _pose_light(r)
    out = dryfit.pose_check(pieces, r["joints"], sides, turns, light=light)
    out["version"] = S.version
    return out


def _joint_card(j):
    card = {k: v for k, v in j.items() if k != "line"}
    if j["ok"]:
        card["turn"], card["tilt"], _ = cut_angles(j["axis"])
    return card


def _pack(verts, faces, flags=None):
    nv, nf = len(verts), len(faces)
    if flags is None:
        flags = np.zeros(nv, dtype=np.uint8)
    blob = (np.array([nv, nf], dtype="<u4").tobytes()
            + np.ascontiguousarray(verts, dtype="<f4").tobytes()
            + np.ascontiguousarray(faces, dtype="<u4").tobytes()
            + np.ascontiguousarray(flags, dtype=np.uint8).tobytes())
    return Response(blob, media_type="application/octet-stream")


@app.get("/api/mesh/{which}")
def mesh(which: str, kind: str = "ball", n: int = 0, show: str = "part"):
    r = S.result
    if which == "colored":                               # code-built parts, each piece in the filament it prints in
        plates = (S.plate or {}).get("plates") or []
        if show == "kit" and S.kit:
            bodies = S.kit["colored"]
        elif show == "plate" and 0 <= n < len(plates):
            bodies = [pair for c in plates[n]["colored"] for pair in c["colored"]]
        else:
            bodies = (r or {}).get("colored") or [pair for item in (r or {}).get("prints") or [] for pair in item.get("colored") or []]
            if r and r.get("raw_colored") and not r.get("colored"):
                bodies = r["raw_colored"]                # a chassis: everything in place, as the plain picture shows it
        if not bodies:
            return Response(status_code=404)
        v, f, owner = colors.merged_by_slot(bodies)
        if show == "part" and r and r.get("jointed"):    # sit it where the plain picture of the part sits
            v = v - (v.min(axis=0) + v.max(axis=0)) / 2 * np.array([1, 1, 0]) - np.array([0, 0, v[:, 2].min()])
        return _pack(v, f, owner)
    if which == "fit":                                   # a dry fit's answer: the place, the culprit, the thing
        if not 0 <= n < len(Fit.scenes):
            return Response(status_code=404)
        v, f, roles, _, _ = _fit_mesh(n)
        return _pack(v, f, roles)
    if which == "assembled":                             # the whole kit put together
        if not S.kit:
            return Response(status_code=404)
        a = S.kit["assembled"]
        return _pack(a["verts"], a["faces"], a["owner"])
    if which == "plate":                                 # one plate of the project, as it prints
        plates = (S.plate or {}).get("plates") or []
        if not 0 <= n < len(plates):
            return Response(status_code=404)
        v, f, owner = joints.merged(plates[n]["solids"])
        return _pack(v, f, owner)
    if which == "colors":                                # the repaired model, every triangle in its print colour
        c = r.get("colors") if r else None
        if not c or c["error"]:
            return Response(status_code=404)
        flat = r["verts"][r["faces"]].reshape(-1, 3)
        return _pack(flat, np.arange(len(flat)).reshape(-1, 3), np.repeat(c["labels"], 3))
    if which == "strip":
        made = _strip(kind)
        if made is None:
            return Response(status_code=404)
        return _pack(made["verts"], made["faces"], made["owner"])
    if r is None:
        return Response(status_code=404)
    if which == "corner":
        c = r.get("corner")
        if c is None:
            return Response(status_code=404)
        return _pack(c["verts"], c["faces"], c["owner"])
    if r.get("kind") in ("door", "part", "design", "maker"):                # a code-built part has just the one picture
        j = r["jointed"]
        return _pack(j["verts"], j["faces"], j["owner"])
    if which == "before":
        return _pack(r["preview_verts"], r["preview_faces"])
    if which == "jointed":
        j = r["jointed"]
        if j is None:
            return Response(status_code=404)
        return _pack(j["verts"], j["faces"], j["owner"])       # the extra byte per point says which piece it belongs to
    return _pack(r["verts"], r["faces"], r["flags"])


# ----------------------------------------------------------------------------
# Actions
# ----------------------------------------------------------------------------
def _find_existing(file_name: str, size: int):
    for name in project.list_projects():
        f = project.PROJECTS / name / file_name
        if f.exists() and f.stat().st_size == size:
            return name
    return None


@app.get("/api/exists")
def exists(request: Request):
    name = urllib.parse.unquote(request.headers.get("x-file-name", ""))
    size = int(request.headers.get("x-file-size", "0") or 0)
    return {"project": _find_existing(Path(name).name, size)}


@app.post("/api/new")
async def new(request: Request):
    """A model file is dropped in: copy it into a new project folder, write a recipe, build."""
    file_name = Path(urllib.parse.unquote(request.headers.get("x-file-name", "model.obj"))).name
    ext = Path(file_name).suffix.lower()
    if ext not in repair.SUPPORTED:
        return JSONResponse({"error": f"I can't read '{ext}' files. Please use an OBJ or STL exported from Tripo."}, status_code=400)
    if S.building:
        return JSONResponse({"error": "I'm still busy with the current model. Try again when it has finished."}, status_code=409)
    base = project.safe_name(Path(file_name).stem)
    name, n = base, 2
    while (project.PROJECTS / name).exists():
        name, n = f"{base}_{n}", n + 1
    folder = project.PROJECTS / name
    folder.mkdir(parents=True)
    target = folder / (project.safe_name(Path(file_name).stem) + ext)
    with target.open("wb") as f:                   # this is a copy: the original file is never touched
        async for chunk in request.stream():
            f.write(chunk)

    def create():
        try:
            up, front = repair.default_up_front(target)
            part = {"id": name, "file": target, "up": up, "front": front, "repair": dict(repair.DEFAULTS)}
            shape = project.get_shape(part, _say)
            recipe.create(project.recipe_path(name), name, name, target.name, project.default_height(part, shape), up, front)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            S.project = None
            raise

    S.project = name
    S.waiting = False
    S.stamp = None
    S.result = None
    S.resolved = None
    S.problems = []
    S.error = None
    S.version += 1
    _save_settings(last_project=name)
    start_build(first=create)
    return {"project": name}


@app.post("/api/new_clay")
async def new_clay(body: dict):
    """Start a new project from a lump of clay (a ball, an egg or a soft block), ready to sculpt."""
    from . import clay
    if S.building or S.finding:
        return JSONResponse({"error": "I'm still busy with the current project. Try again when it has finished."}, status_code=409)
    shape = str(body.get("shape") or "ball")
    if shape not in clay.SHAPES:
        return _fail("I don't know that shape.")
    name, n = f"clay_{shape}", 2
    while (project.PROJECTS / name).exists():
        name, n = f"clay_{shape}_{n}", n + 1
    folder = project.PROJECTS / name
    folder.mkdir(parents=True)
    file, height = clay.write_lump(folder, name, shape)
    recipe.create(project.recipe_path(name), name, name, file.name, round(height, 1), "z", "-y")
    open_project(name)
    return {"project": name}


@app.post("/api/clay/even")
async def clay_even():
    """Even out the clay: keep the model as it is now in a new file beside the old one, and rebuild its skin evenly.
    Sculpting, slices, shapes and the keyring loop become part of the clay; joints are moved so they stay put."""
    from . import clay, sculpt
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    verts, faces = np.asarray(r["verts"], dtype=np.float64), np.asarray(r["faces"])
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    file = clay.next_file(path.parent, part["id"])
    import trimesh
    from starlette.concurrency import run_in_threadpool
    S.finding, S.progress = True, "Evening out the clay…"

    def say(m):
        S.progress = m
    try:
        ev, ef = await run_in_threadpool(clay.even, verts, faces, 400, say)
        trimesh.Trimesh(ev, ef, process=False).export(file)
        lo, hi = np.asarray(ev).min(axis=0), np.asarray(ev).max(axis=0)      # the evened clay's own box
    finally:
        S.finding = False
    _bake_clay(path, part, r, file, lo, hi, f"evened-out clay; the earlier file ({part['file'].name}) is still beside this recipe")
    start_build()
    return {"ok": True, "file": file.name}


def _bake_clay(path, part, r, file, lo, hi, comment, triangles=None):
    """The recipe now uses the new clay file (already written): sculpting, slices, shapes and the keyring loop are part
    of it, joints are moved so they stay on the same spot. The recipe as it was is kept first, for "Start over"."""
    from . import clay, sculpt
    old = sculpt.file_for(path.parent, part["id"])
    clay.keep_snapshot(path, part["id"], old)
    old_size, drop = r["after"]["size"], float(r.get("drop") or 0.0)
    moves = [(j["id"], clay.moved_joint(j["at"], old_size, lo, hi, drop)) for j in part.get("joints") or [] if j.get("at")]
    recipe.set_file(path, part["id"], file.name, comment=comment)
    fix = {"remesh": "never", "flatten_bottom": 0}             # already a clean skin sitting flat: no second rebuild or shave
    if triangles:
        fix["triangles"] = int(min(2_000_000, max(150_000, triangles * 1.05)))      # keep every bit of the detail
    recipe.update(path, part["id"], {"height": round(float(hi[2] - lo[2]), 2), "up": "z", "front": "-y", "repair": fix})
    if old.exists():
        old.replace(old.with_name(old.stem + "_spare.npz"))
    recipe.set_sculpt(path, part["id"], None)
    recipe.set_smooth(path, part["id"], 0)             # (already in the new clay: never smoothed twice)
    recipe.set_edits(path, part["id"], [])
    recipe.set_keyring(path, part["id"], None)
    if part.get("colors"):
        recipe.set_colors_off(path, part["id"])
    for jid, at in moves:
        recipe.update_joint(path, part["id"], jid, {"at": at})


@app.get("/api/coach/status")
async def coach_status():
    """Who the sculpting coach can use: ChatGPT, the local AI or just its lessons."""
    from starlette.concurrency import run_in_threadpool
    from . import sculpt_coach
    who = await run_in_threadpool(sculpt_coach.helper)
    L = sculpt_coach.lessons()
    return {"by": who, "recipes": [{"id": r.get("id"), "title": r.get("title")} for r in L.get("recipes", [])],
            "lessons": len(L.get("lessons", [])) + len(L.get("problems", []))}


@app.post("/api/coach/plan")
async def coach_plan(body: dict):
    """A step plan for sculpting what they typed, each step naming a Sculpt studio control."""
    from starlette.concurrency import run_in_threadpool
    from . import sculpt_coach
    try:
        return await run_in_threadpool(sculpt_coach.plan, body.get("subject", ""), bool(body.get("ai", True)))
    except ValueError as e:
        return _fail(str(e))


@app.post("/api/coach/ask")
async def coach_ask(body: dict):
    """An answer to a sculpting question."""
    from starlette.concurrency import run_in_threadpool
    from . import sculpt_coach
    try:
        return await run_in_threadpool(sculpt_coach.ask, body.get("question", ""), str(body.get("subject", ""))[:160],
                                       str(body.get("step", ""))[:160], bool(body.get("ai", True)))
    except ValueError as e:
        return _fail(str(e))


@app.post("/api/coach/look")
async def coach_look(body: dict):
    """Look at a picture of the sculpt (a PNG or JPEG data link from the 3D view) and say what to do next. The picture
    goes only to the helper in use (ChatGPT, or the local AI on this computer) and is deleted straight after."""
    import base64
    import re
    import tempfile
    from starlette.concurrency import run_in_threadpool
    from . import sculpt_coach
    m = re.match(r"data:image/(png|jpeg);base64,(.+)$", str(body.get("picture") or ""), re.S)
    if not m:
        return _fail("I couldn't get a picture of the sculpt. Try again.")
    try:
        data = base64.b64decode(m.group(2), validate=True)
    except ValueError:
        return _fail("I couldn't get a picture of the sculpt. Try again.")
    if len(data) > 8_000_000:
        return _fail("That picture is too big.")
    pic = Path(tempfile.mkdtemp(prefix="articulator_coach_")) / f"sculpt.{'png' if m.group(1) == 'png' else 'jpg'}"
    pic.write_bytes(data)
    try:
        return await run_in_threadpool(sculpt_coach.look, pic, str(body.get("subject", ""))[:160], str(body.get("step", ""))[:160])
    except ValueError as e:
        return _fail(str(e))
    finally:
        shutil.rmtree(pic.parent, ignore_errors=True)


def _coach_pictures(links, folder, most=3, name="view"):
    """Data-link pictures (PNG or JPEG) written to files in `folder`; ValueError with a plain sentence if one is bad."""
    import base64
    import re
    files = []
    for n, link in enumerate(links[:most]):
        m = re.match(r"data:image/(png|jpeg);base64,(.+)$", str(link or ""), re.S)
        try:
            data = base64.b64decode(m.group(2), validate=True) if m else b""
        except ValueError:
            data = b""
        if not data or len(data) > 8_000_000:
            raise ValueError("I couldn't get pictures of the sculpt. Try again.")
        files.append(folder / f"{name}{n + 1}.{'png' if m.group(1) == 'png' else 'jpg'}")
        files[-1].write_bytes(data)
    return files


@app.post("/api/coach/blueprint")
async def coach_blueprint(body: dict):
    """The coach plans every big shape of the toy at once (from the target picture if there is one); the page builds it."""
    import tempfile
    from starlette.concurrency import run_in_threadpool
    from . import sculpt_coach
    folder = Path(tempfile.mkdtemp(prefix="articulator_coach_"))
    try:
        target = _coach_pictures([body["target"]], folder, 1, "target") if body.get("target") else []
        views = _coach_pictures(body["views"], folder, 3, "built") if isinstance(body.get("views"), list) else []
        previous = body.get("previous") if isinstance(body.get("previous"), dict) else None
        frames = body.get("frames") if isinstance(body.get("frames"), dict) else None
        steps = body.get("steps") if isinstance(body.get("steps"), list) else []
        steps = [{k: str(s.get(k, ""))[:300] for k in ("title", "how")} for s in steps[:30] if isinstance(s, dict)]
        height = max(20.0, min(200.0, float(body.get("height") or 60))) if isinstance(body.get("height"), (int, float)) else 60.0
        return await run_in_threadpool(sculpt_coach.blueprint, str(body.get("subject", ""))[:160], steps, target, height,
                                       previous, views, frames)
    except ValueError as e:
        return _fail(str(e))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@app.post("/api/coach/target")
async def coach_target(body: dict):
    """A picture of how the finished toy should look (front and side), drawn by ChatGPT, for the coach to sculpt towards."""
    import base64
    from starlette.concurrency import run_in_threadpool
    from . import chatgpt, sculpt_coach
    subject = chatgpt.clean_subject(str(body.get("subject", ""))[:160])
    if not subject:
        return _fail("Say what you're making first.")
    try:
        png = await run_in_threadpool(chatgpt.draw, sculpt_coach.target_prompt(subject))
    except ValueError as e:
        return _fail(str(e))
    return {"picture": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}


@app.post("/api/coach/sculpt")
async def coach_sculpt(body: dict):
    """One turn of the coach sculpting by itself: pictures of the sculpt (front, side, angle as PNG or JPEG data links),
    the step and the clay's sizes in; what it will do and its moves out. The pictures go only to the helper in use and
    are deleted straight after; the page makes the moves with the Sculpt studio's own tools."""
    import tempfile
    from starlette.concurrency import run_in_threadpool
    from . import sculpt_coach
    pics = body.get("pictures") if isinstance(body.get("pictures"), list) else []
    folder = Path(tempfile.mkdtemp(prefix="articulator_coach_"))
    try:
        files = _coach_pictures(pics, folder)
        target = _coach_pictures([body["target"]], folder, 1, "target")[0] if body.get("target") else None
        if not files:
            return _fail("I couldn't get pictures of the sculpt. Try again.")
        step = body.get("step") if isinstance(body.get("step"), dict) else {}
        step = {k: str(step.get(k, ""))[:400] for k in ("title", "how", "check")}
        state = body.get("state") if isinstance(body.get("state"), dict) else {}
        hist = [str(h)[:200] for h in (body.get("history") or [])[:20]] if isinstance(body.get("history"), list) else []
        return await run_in_threadpool(sculpt_coach.sculpt_turn, files, str(body.get("subject", ""))[:160], step, state, hist, target)
    except ValueError as e:
        return _fail(str(e))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@app.get("/api/sculpt/text_mesh")
def sculpt_text_mesh(text: str = "Hi", font: str = "Arial Black", size: float = 10.0, depth: float = 3.0):
    """Words as a closed skin to add to a sculpture: letters `size` mm tall lying flat, `depth` mm thick, round their middle."""
    from . import repair, text2d
    try:
        cs = text2d.text_shape(str(text)[:60], font, min(200.0, max(2.0, float(size))))
        if cs.is_empty():
            return _fail("Type some letters first.")
        d = min(50.0, max(0.6, float(depth)))
        solid = cs.extrude(d).translate((0.0, 0.0, -d / 2))
        v, f = repair.from_manifold(solid)
    except Exception:                                          # noqa: BLE001 - a font that can't be read, say
        return _fail("I couldn't make those letters. Try another font or fewer letters.")
    return _pack(v, f)


@app.post("/api/sculpt/outlines")
def sculpt_outlines(body: dict):
    """A piece made from two outlines drawn by hand: the front (x across, z up) and the side (y across, z up), each a
    list of [across, up] points in mm. The front outline is pushed straight back and the side one straight across, and
    only where they overlap is kept, like cutting a block out with a fret saw from two directions."""
    from . import repair
    import manifold3d
    try:
        front = [(float(a), float(b)) for a, b in body["front"]][:600]
        side = [(float(a), float(b)) for a, b in body["side"]][:600]
        if len(front) < 3 or len(side) < 3:
            raise ValueError
    except (TypeError, ValueError, KeyError):
        return _fail("Draw both outlines first: the front and the side.")
    try:
        cs = manifold3d.CrossSection
        fill = manifold3d.FillRule.Positive
        f = cs([front], fill)
        s = cs([side], fill)
        if f.area() < 1e-3:
            f = cs([front[::-1]], fill)
        if s.area() < 1e-3:
            s = cs([side[::-1]], fill)
        deep = 4 * max(abs(c) for p in front + side for c in p) + 10
        a = f.extrude(deep).translate((0.0, 0.0, -deep / 2)).rotate((90.0, 0.0, 0.0))
        b = s.extrude(deep).translate((0.0, 0.0, -deep / 2)).rotate((90.0, 0.0, 90.0))
        solid = a ^ b
        if solid.is_empty() or solid.volume() < 0.5:
            return _fail("Those outlines don't overlap. Draw them about the same height, both standing on the same line.")
        bb = solid.bounding_box()
        solid = solid.translate(tuple(-(bb[k] + bb[k + 3]) / 2 for k in range(3)))
        solid = solid.refine_to_length(max(0.4, max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) / 40))
        v, fc = repair.from_manifold(solid)
    except Exception:                                          # noqa: BLE001 - a scribble that crosses itself, say
        return _fail("I couldn't make a shape from those outlines. Try drawing them again, without crossing over.")
    return _pack(v, fc)


@app.post("/api/sculpt/paint_parts")
def sculpt_paint_parts(body: dict):
    """Colour parts of the sculpture: strokes [{color, r, points}] (in the model's own space) added to the hand
    painting, turning the colours on first if they are off. The model is rebuilt with them in a moment."""
    path, part = _model_for_colors()
    if path is None:
        return part
    try:
        strokes = []
        for s in body["strokes"][:40]:
            pts = [[round(float(x), 2) for x in p[:3]] for p in s["points"]][:2000]
            if pts:
                strokes.append({"color": int(s["color"]), "r": round(min(20.0, max(0.3, float(s["r"]))), 2), "h": part["height"], "points": pts})
    except (TypeError, ValueError, KeyError, IndexError):
        return _fail("I couldn't read those colours.")
    if not strokes:
        return {"ok": True, "strokes": 0}
    want = max(s["color"] for s in strokes)
    now = part["colors"]
    if now is None:
        recipe.set_colors(path, part["id"], {"count": max(colors.DEFAULT_COUNT, min(colors.MAX_COLORS, want))})
        count = max(colors.DEFAULT_COUNT, min(colors.MAX_COLORS, want))
    else:
        count = now["count"]
    if want > count or min(s["color"] for s in strokes) < 1:
        return _fail(f"This model has {count} colours: pick filament 1 to {count}, or add more in the Add colour step.")
    file = part["file"].parent / f"{project.safe_name(part['id'])}_paint.json"
    try:
        old = json.loads(file.read_text(encoding="utf-8")).get("strokes", []) if file.exists() else []
    except ValueError:
        old = []
    file.write_text(json.dumps({"strokes": old + strokes}), encoding="utf-8")
    recipe.set_colors(path, part["id"], {"paint": file.name})
    S.stamp = _stamp(path)
    start_build()
    return {"ok": True, "strokes": len(strokes), "count": count}


@app.post("/api/sculpt/scene")
async def sculpt_scene(request: Request):
    """The sculpture with pieces of clay added: the model first, then each piece with what to do with it (join it on,
    cut it out, keep only the overlap, or save it as a separate part). Joined, cut and trimmed into a new clay file
    beside the old one (never over it); separate parts are saved as their own files."""
    from . import clay, repair
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    blob = await request.body()
    try:
        meshes = clay.read_scene(blob)
    except ValueError:
        return _fail("I couldn't read that sculpting. Please try saving again.")
    import trimesh
    from starlette.concurrency import run_in_threadpool
    S.finding, S.progress = True, "Joining your pieces of clay…"
    try:
        out = await run_in_threadpool(clay.combine_scene, meshes)
    finally:
        S.finding = False
    if out["model"] is None:
        return _fail(out["notes"][0] if out["notes"] else "That would leave nothing of the model.")
    v, f = repair.from_manifold(out["model"])
    file = clay.next_file(path.parent, part["id"])
    trimesh.Trimesh(v, f, process=False).export(file)
    lo, hi = v.min(axis=0), v.max(axis=0)
    pieces = []
    for solid in out["apart"]:
        pv, pf = repair.from_manifold(solid)
        pfile = clay.next_piece(path.parent, part["id"])
        trimesh.Trimesh(pv, pf, process=False).export(pfile)
        pieces.append(pfile.name)
    _bake_clay(path, part, r, file, lo, hi, f"sculpted clay with pieces added; the earlier file ({part['file'].name}) is still beside this recipe",
               triangles=len(f))
    start_build()
    return {"ok": True, "file": file.name, "pieces": pieces, "notes": out["notes"]}


@app.post("/api/sculpt/piece")
async def sculpt_piece(request: Request):
    """A separate piece made from the protected (masked) area: saved as its own file beside the recipe, ready to print."""
    from . import clay, repair
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    try:
        verts, faces = clay.read_detail_mesh(await request.body())
    except ValueError:
        return _fail("I couldn't read that piece. Please try again.")
    try:
        solid = repair.to_manifold(verts, faces)
        ok = repair.manifold_ok(solid) and solid.volume() > 1.0
    except Exception:                                          # noqa: BLE001 - any failure means the shape isn't usable
        ok = False
    if not ok:
        return _fail("That protected area makes a ragged piece I can't print. Soften its edge (or grow it) and try again.")
    v, f = repair.from_manifold(solid)
    file = clay.next_piece(path.parent, part["id"])
    import trimesh
    trimesh.Trimesh(v, f, process=False).export(file)
    lo, hi = v.min(axis=0), v.max(axis=0)
    size = " x ".join(f"{x:.0f}" for x in hi - lo) + " mm"
    return {"ok": True, "file": file.name, "size": size, "volume": round(float(solid.volume()) / 1000.0, 2)}


@app.post("/api/sculpt/detail")
async def sculpt_detail(request: Request):
    """Sculpting that added fine detail (new triangles): the whole skin as it is now. It is kept as a new clay file
    beside the recipe (never over an old one), the same way "Even out the clay" keeps its result."""
    from . import clay
    r = S.result
    if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Open a sculpted model first.")
    if S.building or S.finding:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    try:
        verts, faces = clay.read_detail_mesh(await request.body())
    except ValueError:
        return _fail("I couldn't read that sculpting. Please try saving again.")
    import trimesh
    file = clay.next_file(path.parent, part["id"])
    trimesh.Trimesh(verts, faces, process=False).export(file)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    _bake_clay(path, part, r, file, lo, hi, f"sculpted clay with fine detail; the earlier file ({part['file'].name}) is still beside this recipe",
               triangles=len(faces))
    start_build()
    return {"ok": True, "file": file.name, "triangles": int(len(faces))}


@app.get("/api/makers")
def makers_list():
    """The maker library for the gallery, and the fonts on this computer (your own fonts first)."""
    from . import makers, text2d
    return {"templates": makers.catalogue(), "groups": makers.GROUPS, "fonts": text2d.font_list(), "mine": text2d.my_font_names()}


@app.get("/api/text_outline")
def text_outline(text: str = "Hello", font: str = "Arial Black", size: float = 10.0):
    """The outline of some words (for drawing a text shape on the shape board), in mm, middle at 0, 0."""
    from . import text2d
    try:
        cs = text2d.text_shape(text[:200] or "Hello", font[:80], min(400.0, max(0.4, float(size))))
    except Exception:
        return _fail("I couldn't make letters with that font.")
    return {"rings": [[[round(float(x), 3), round(float(y), 3)] for x, y in ring] for ring in cs.to_polygons()]}


@app.get("/api/maker_thumb")
def maker_thumb(id: str = ""):
    """A small picture of what a template makes (for the Home page)."""
    from . import makers
    if id not in makers.TEMPLATES:
        return _fail("I don't know that template.", 404)
    try:
        data = makers.thumbnail(id)
    except Exception:
        _log_crash()
        data = b""
    if not data:
        return Response(status_code=204)
    return Response(data, media_type="image/png", headers={"Cache-Control": "no-cache"})


@app.post("/api/fonts")
async def fonts_add(request: Request):
    """Keep a copy of a font you own (bought or downloaded) in Articulator's my_fonts folder."""
    from . import text2d
    name = urllib.parse.unquote(request.headers.get("x-file-name", "font.ttf"))
    data = await request.body()
    if not data or len(data) > 40 * 1024 * 1024:
        return _fail("That file is empty or too big to be a font.")
    try:
        names = text2d.add_font(name, data)
    except ValueError as e:
        return _fail(str(e))
    return {"ok": True, "added": names, "fonts": text2d.font_list(), "mine": text2d.my_font_names()}


def _maker_folder():
    r = S.result
    if not S.project or r is None or r.get("kind") not in ("maker", "design"):
        return None
    return project.PROJECTS / S.project


def design_fit_gap():
    from . import design
    return design.fit_gap()


@app.get("/api/model_mesh")
def model_mesh(name: str = "", colours: int = 0):
    """A model to show on the shape board, standing on the bed in its own size. With colours=1: the open shape board's
    finished part instead, split into its colours (the extra byte per point is its filament number, less one)."""
    from . import models, repair
    if colours:
        c = (S.result or {}).get("colour_mesh") if (S.result or {}).get("kind") == "design" else None
        if not c:
            return Response(status_code=404)
        return _pack(c["verts"], c["faces"], c["owner"])
    try:
        solid = models.load(name, _maker_folder())
    except (ValueError, repair.RepairFailed) as e:
        return _fail(str(e), 404)
    v, f = repair.from_manifold(solid)
    return _pack(v, f)


@app.post("/api/picture")
async def picture_add(request: Request):
    """Keep a copy of a picture (for the picture puzzle) in the project's pictures folder."""
    from . import puzzle
    folder = _maker_folder()
    if folder is None:
        return _fail("Open a picture puzzle first.")
    name = urllib.parse.unquote(request.headers.get("x-file-name", "picture.png"))
    data = await request.body()
    if not data or len(data) > 40 * 1024 * 1024:
        return _fail("That file is empty or too big for a picture.")
    try:
        saved = puzzle.keep_picture(folder, name, data)
    except ValueError as e:
        return _fail(str(e))
    return {"ok": True, "name": saved}


@app.post("/api/model_file")
async def model_file_add(request: Request):
    """Keep a repaired copy of a model file (for the model splitter) in the project's models folder."""
    from starlette.concurrency import run_in_threadpool
    from . import models
    folder = _maker_folder()
    if folder is None:
        return _fail("Open the model splitter first.")
    name = urllib.parse.unquote(request.headers.get("x-file-name", "model.stl"))
    data = await request.body()
    if not data or len(data) > 400 * 1024 * 1024:
        return _fail("That file is empty or too big for a model.")
    try:
        saved = await run_in_threadpool(models.keep_model, folder, name, data)
    except ValueError as e:
        return _fail(str(e))
    return {"ok": True, "name": f"file:{saved}"}


@app.post("/api/vector_file")
async def vector_file_add(request: Request):
    """Keep a copy of a laser file (SVG or DXF) in the project's laser_files folder, for the laser helpers."""
    from . import laser_tools
    folder = _maker_folder()
    if folder is None:
        return _fail("Open a laser helper first.")
    name = urllib.parse.unquote(request.headers.get("x-file-name", "design.svg"))
    data = await request.body()
    if not data or len(data) > 60 * 1024 * 1024:
        return _fail("That file is empty or too big for a laser file.")
    try:
        saved = laser_tools.keep_file(folder, name, data)
    except ValueError as e:
        return _fail(str(e))
    return {"ok": True, "name": f"file:{saved}"}


@app.get("/api/vector_files")
def vector_files():
    """The laser files to pick from: this project's own, then the samples."""
    from . import laser_tools
    return {"files": laser_tools.choices(_maker_folder())}


@app.get("/api/model_files")
def model_files():
    """The models to pick from: this project's own, ones finished in other projects, and the samples."""
    from . import models
    return {"models": models.choices(_maker_folder())}


@app.get("/api/picture")
def picture_get(name: str = ""):
    """A puzzle picture to show on the page: one of the project's, or a built-in sample."""
    from . import puzzle
    path = puzzle.picture_path(name, project.PROJECTS / S.project if S.project else None)
    if path is None:
        return _fail("I couldn't find that picture.", 404)
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.get("/api/pictures")
def pictures_list():
    """The pictures kept in this project, newest first, and the ChatGPT counter."""
    from . import chatgpt
    folder = _maker_folder()
    pics = folder / "pictures" if folder else None
    names = sorted(pics.glob("*.png"), key=lambda f: -f.stat().st_mtime) if pics and pics.exists() else []
    return {"pictures": [f.name for f in names], "usage": chatgpt.usage()}


@app.get("/api/library")
def library_list():
    """The picture library: every picture from every project, newest first, then the examples."""
    from . import chatgpt, library
    return {"pictures": library.entries(S.project), "usage": chatgpt.usage(), "project": S.project or ""}


@app.get("/api/model_library")
def model_library_list():
    """The model library: models you added to any project, every 3D project's finished model, and the samples."""
    from . import library
    return {"models": library.model_entries(S.project), "project": S.project or ""}


@app.get("/api/model_library/thumb")
def model_library_thumb(id: str = ""):
    from . import library
    try:
        data = library.model_thumb(id)
    except Exception:                                           # noqa: BLE001  (a model that can't be read just has no picture)
        data = None
    if not data:
        return _fail("No picture of that model.", 404)
    return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.post("/api/model_library/use")
def model_library_use(body: dict):
    from . import library
    folder = _maker_folder()
    if folder is None:
        return _fail("Open a tool first.")
    try:
        return {"ok": True, "name": library.use_model(body.get("id", ""), folder)}
    except (ValueError, OSError) as e:
        return _fail(str(e) if isinstance(e, ValueError) else "I couldn't copy that model in.")


@app.post("/api/model_library/rename")
def model_library_rename(body: dict):
    from . import library
    try:
        return {"ok": True, "title": library.rename_model(body.get("id", ""), body.get("title", ""))}
    except (ValueError, OSError) as e:
        return _fail(str(e) if isinstance(e, ValueError) else "I couldn't rename that model.")


@app.post("/api/model_library/remove")
def model_library_remove(body: dict):
    from . import library
    try:
        library.remove_model(body.get("id", ""))
        return {"ok": True}
    except (ValueError, OSError) as e:
        return _fail(str(e) if isinstance(e, ValueError) else "I couldn't remove that model.")


SNAPS = project.ROOT / "cache" / "snaps"          # a little picture of each project, for the Home page (not in the project's folder)


def _snap_file(name: str):
    import re as _re
    return SNAPS / f"{name}.jpg" if name and _re.fullmatch(r"[A-Za-z0-9_\-]+", name) else None


@app.get("/api/projects_overview")
def projects_overview():
    """Your projects for the Home page: newest first, with what each one is and whether it has a picture."""
    import re as _re
    from . import makers
    out = []
    for name in project.list_projects():
        path = project.recipe_path(name)
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")[:6000]
            when = path.stat().st_mtime
        except OSError:
            continue
        out_dir = project.PROJECTS / name / "output"
        try:
            if out_dir.exists():
                when = max([when] + [f.stat().st_mtime for f in out_dir.iterdir() if f.is_file()][:200])
        except OSError:
            pass
        kind = (_re.search(r"^\s*-?\s*type:\s*(\w+)", text, _re.M) or [None, ""])[1]
        tpl = (_re.search(r"^\s*template:\s*(\w+)", text, _re.M) or [None, ""])[1]
        if kind == "maker" and tpl in makers.TEMPLATES:
            what = makers.TEMPLATES[tpl]["title"]
        else:
            what = {"mesh": "3D model", "design": "My own shape", "door": "Door test", "maker": "Made from a tool"}.get(kind, "Project")
        snap = _snap_file(name)
        out.append({"name": name, "title": name.replace("_", " "), "what": what, "when": when,
                    "template": tpl if kind == "maker" and tpl in makers.TEMPLATES else "",
                    "snap": bool(snap and snap.exists())})
    out.sort(key=lambda p: -p["when"])
    return {"projects": out, "open": S.project or ""}


@app.get("/api/project_snap")
def project_snap_get(name: str = ""):
    snap = _snap_file(name)
    if snap is None or not snap.exists():
        return _fail("No picture of that project yet.", 404)
    return FileResponse(snap, headers={"Cache-Control": "no-cache"})


@app.post("/api/project_snap")
async def project_snap_put(request: Request):
    """A picture of the open project's 3D view, taken by the page after it is built."""
    snap = _snap_file(S.project or "")
    data = await request.body()
    if snap is None or not data or len(data) > 2 * 1024 * 1024 or data[:3] != b"\xff\xd8\xff":
        return _fail("That isn't a picture of the project.")
    SNAPS.mkdir(parents=True, exist_ok=True)
    snap.write_bytes(data)
    return {"ok": True}


@app.get("/api/library/thumb")
def library_thumb(id: str = ""):
    """A small picture for a library tile."""
    from fastapi.responses import Response
    from . import library
    data = library.thumb(id)
    if data is None:
        return _fail("I couldn't find that picture.", 404)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.post("/api/library/use")
def library_use(body: dict):
    """Use a library picture in the open tool: it is copied into this project if it came from another one."""
    from . import library
    folder = _maker_folder()
    if folder is None:
        return _fail("Open a tool first.")
    try:
        return {"ok": True, "name": library.use(body.get("id", ""), folder)}
    except (ValueError, OSError) as e:
        return _fail(str(e) if isinstance(e, ValueError) else "I couldn't copy that picture in.")


@app.post("/api/library/rename")
def library_rename(body: dict):
    from . import library
    try:
        return {"ok": True, "title": library.rename(body.get("id", ""), body.get("title", ""))}
    except (ValueError, OSError) as e:
        return _fail(str(e) if isinstance(e, ValueError) else "I couldn't rename that picture.")


@app.post("/api/library/remove")
def library_remove(body: dict):
    """Take a picture out of the library (it is moved aside, never deleted; refused while its project uses it)."""
    from . import library
    try:
        library.remove(body.get("id", ""))
        return {"ok": True}
    except (ValueError, OSError) as e:
        return _fail(str(e) if isinstance(e, ValueError) else "I couldn't remove that picture.")


@app.post("/api/chatgpt/test")
async def chatgpt_test():
    """Check Codex is here and signed in with ChatGPT (no picture is made)."""
    from starlette.concurrency import run_in_threadpool
    from . import chatgpt
    st = await run_in_threadpool(chatgpt.status)
    return {**st, "usage": chatgpt.usage()}


@app.get("/api/chatgpt/accounts")
async def chatgpt_accounts():
    """The ChatGPT accounts Articulator can use, which one is in use, and whether each is signed in."""
    from starlette.concurrency import run_in_threadpool
    from concurrent.futures import ThreadPoolExecutor
    from . import chatgpt
    book = chatgpt.accounts()

    def check_all():
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda a: chatgpt.status(a["id"]), book["accounts"]))
    states = await run_in_threadpool(check_all)
    return {"current": book["current"], "accounts": [{**a, "ok": st.get("ok", False), "text": st.get("text", "")}
                                                     for a, st in zip(book["accounts"], states)]}


@app.post("/api/chatgpt/accounts")
async def chatgpt_account_change(body: dict):
    """Add, use, rename, remove or sign in a ChatGPT account (sign-in happens in Codex's own window and the browser)."""
    from starlette.concurrency import run_in_threadpool
    from . import chatgpt
    what, acct = str(body.get("action", "")), str(body.get("id", ""))
    try:
        if what == "add":
            a = chatgpt.add_account(str(body.get("name", "")))
            return {"ok": True, "account": a, "text": await run_in_threadpool(chatgpt.sign_in, a["id"])}
        if what == "use":
            a = chatgpt.use_account(acct)
            st = await run_in_threadpool(chatgpt.status, acct)
            return {"ok": True, "account": a, "text": f"Pictures will now use {a['name']}. " + ("" if st["ok"] else st["text"])}
        if what == "rename":
            return {"ok": True, "account": chatgpt.rename_account(acct, str(body.get("name", "")))}
        if what == "remove":
            await run_in_threadpool(chatgpt.remove_account, acct)
            return {"ok": True, "text": "That account is signed out of Articulator and forgotten."}
        if what == "signin":
            return {"ok": True, "text": await run_in_threadpool(chatgpt.sign_in, acct)}
    except ValueError as e:
        return _fail(str(e))
    except OSError:
        return _fail("I couldn't start Codex's sign-in. Close any Codex windows and try again.")
    return _fail("I didn't understand that.")


@app.get("/api/fal")
def fal_state():
    """Whether a fal key is kept (never the key itself), and the picture-to-3D services with their prices."""
    from . import fal
    folder = _maker_folder()
    waiting = None
    if folder is not None and (folder / FAL_PENDING).exists():
        try:
            w = json.loads((folder / FAL_PENDING).read_text(encoding="utf-8"))
            waiting = {"service": (fal.SERVICES.get(w.get("service")) or {}).get("name", "fal"), "picture": w.get("picture") or ""}
        except (OSError, ValueError):
            waiting = None
    return {"has_key": fal.has_key(), "services": fal.services(), "checked": fal.CHECKED, "waiting": waiting}


@app.post("/api/fal/key")
async def fal_key(body: dict):
    """Keep the fal key you pasted (in your own user folder). An empty key forgets it."""
    from . import fal
    try:
        fal.save_key(str(body.get("key") or ""))
    except ValueError as e:
        return _fail(str(e))
    return {"ok": True, "has_key": fal.has_key()}


@app.post("/api/fal/make")
async def fal_make(body: dict):
    """Have fal make a 3D model from one of this project's pictures, after you said yes to its price. The model is
    added to the project like a model file you chose yourself; returns the name to pick it by."""
    from starlette.concurrency import run_in_threadpool
    import re
    from . import fal, models, puzzle
    folder = _maker_folder()
    if folder is None:
        return _fail("Open a tool that uses a model first.")
    service = fal.SERVICES.get(str(body.get("service") or ""))
    if service is None:
        return _fail("Pick a service from the list.")
    if body.get("yes") is not True or abs(float(body.get("price") or -1) - service["price"]) > 1e-9:
        return _fail("Say yes to the price first.")                    # nothing is spent without your yes to this price
    picture = puzzle.picture_path(body.get("picture"), folder)
    if picture is None:
        return _fail("Choose the picture to make the model from.")
    if S.building or S.finding:
        return _fail("I'm still busy. Try again in a moment.", 409)
    S.finding, S.progress = True, f"Sending the picture to {service['name']}…"

    def say(m):
        S.progress = m

    pending = folder / FAL_PENDING
    stem = re.sub(r"[^A-Za-z0-9 _-]+", "", Path(str(body.get("picture"))).stem)[:30].strip() or "model"

    def note(where):                                    # where fal is making it: kept until the model is safely in
        pending.write_text(json.dumps({**where, "stem": stem}), encoding="utf-8")

    def run():
        data, name = fal.make_model(body["service"], picture, say, note)
        say("Repairing the new model so it can be finished…")
        kept = models.keep_model(folder, f"{stem} {body['service']}{Path(name).suffix or '.glb'}", data, say, keep_raw=True)
        pending.unlink(missing_ok=True)
        return kept
    try:
        kept = await run_in_threadpool(run)
    except ValueError as e:
        return _fail(str(e))
    finally:
        S.finding = False
    return {"ok": True, "name": f"file:{kept}"}


FAL_PENDING = "fal_pending.json"


@app.post("/api/fal/collect")
async def fal_collect(body: dict | None = None):
    """Fetch a model fal was still making when Articulator stopped waiting (it was already paid for: nothing is spent)."""
    from starlette.concurrency import run_in_threadpool
    from . import fal, models
    folder = _maker_folder()
    if folder is None or not (folder / FAL_PENDING).exists():
        return _fail("There's no model waiting at fal for this project.")
    if S.building or S.finding:
        return _fail("I'm still busy. Try again in a moment.", 409)
    where = json.loads((folder / FAL_PENDING).read_text(encoding="utf-8"))
    S.finding, S.progress = True, "Collecting the model from fal…"

    def say(m):
        S.progress = m

    def run():
        data, name = fal.collect(where, say)
        say("Repairing the new model so it can be finished…")
        kept = models.keep_model(folder, f"{where.get('stem') or 'model'} {where.get('service') or 'fal'}{Path(name).suffix or '.glb'}",
                                 data, say, keep_raw=True)
        (folder / FAL_PENDING).unlink(missing_ok=True)
        return kept
    try:
        kept = await run_in_threadpool(run)
    except ValueError as e:
        return _fail(str(e))
    finally:
        S.finding = False
    return {"ok": True, "name": f"file:{kept}"}


@app.get("/api/looks")
def looks_list(template: str = "", field: str = "picture"):
    """The looks a tool's ChatGPT box offers: [{"id", "name", "for"}], the usual one first. A tool's second picture box
    (a head on a body has one for the body) has looks of its own."""
    from . import looks
    key = looks.key_for(template, field)
    return {"audience": looks.audience(key), "looks": [{k: look[k] for k in ("id", "name", "for")} for look in looks.for_tool(key)]}


@app.get("/api/picture_prompt")
def picture_prompt(template: str = "", field: str = "picture", look: str = "", subject: str = ""):
    """The whole prompt a tool's ChatGPT box would send (the words and the look), to copy into ChatGPT's website or any
    picture maker."""
    from . import chatgpt, looks
    style = looks.prompt_for(looks.key_for(template, field), look or None) or chatgpt.STYLE
    words = chatgpt.clean_subject(subject)
    return {"prompt": (f"{words}. {style}" if words else style)}


@app.post("/api/chatgpt/picture")
async def chatgpt_picture(body: dict):
    """Ask ChatGPT, through the Codex app, for a puzzle picture. Uses one picture from your ChatGPT plan."""
    from starlette.concurrency import run_in_threadpool
    from . import chatgpt
    folder = _maker_folder()
    if folder is None:
        return _fail("Open a picture puzzle first.")
    if S.drawing:
        return _fail("ChatGPT is already drawing a picture. Wait for that one first.", 409)
    # the tool that is open may ask for its own kind of picture (a flapping creature wants it front on, wings spread);
    # and the picture can start from one already chosen, which is then shown to ChatGPT
    from . import looks, puzzle
    style = None
    r = S.result
    if r is not None and r.get("kind") == "maker":
        style = looks.prompt_for(looks.key_for(r.get("template"), body.get("field") or "picture"), body.get("look"))   # the tool's own look
    start = None
    if body.get("start_from"):
        start = puzzle.picture_path(body.get("start_from"), folder)
        if start is None:
            return _fail("I couldn't find the picture to start from. Choose it again.")
    S.drawing = True
    spelling = ""
    try:
        if r is not None and r.get("template") == "word_shape" and body.get("look") != "silhouette_only":
            from . import wordshape                    # a word drawn into an animal: ChatGPT reads it back, and redraws if misspelt
            saved, spelling = await run_in_threadpool(lambda: wordshape.draw_checked(
                body.get("subject", ""), folder, style, start, chatgpt.make_picture, chatgpt.ask_json))
        else:
            saved = await run_in_threadpool(lambda: chatgpt.make_picture(body.get("subject", ""), folder, style=style, start_from=start))
    except ValueError as e:
        return _fail(str(e))
    finally:
        S.drawing = False
    return {"ok": True, "name": saved, "usage": chatgpt.usage(), "spelling": spelling}


@app.get("/api/piece_plan")
def piece_plan_get():
    """The chess set's plan from ChatGPT (if there is one yet) and the picture made for each piece."""
    from . import chatgpt, chess
    folder = _maker_folder()
    if folder is None:
        return {"plan": None, "pictures": {}, "usage": chatgpt.usage()}
    return {"plan": chess.load_plan(folder), "pictures": chess.pictures_of(folder), "pieces": chess.PIECES, "usage": chatgpt.usage()}


@app.post("/api/piece_plan")
async def piece_plan_make(body: dict):
    """Ask ChatGPT to plan a themed set: one art style, what each piece is, the colours, the boxes. No picture is made."""
    from starlette.concurrency import run_in_threadpool
    from . import chess
    folder = _maker_folder()
    if folder is None:
        return _fail("Open the chess set first.")
    if S.drawing:
        return _fail("ChatGPT is busy with a picture. Wait for that one first.", 409)
    S.drawing = True
    try:
        plan = await run_in_threadpool(lambda: chess.plan_set(body.get("theme", ""), folder))
    except ValueError as e:
        return _fail(str(e))
    finally:
        S.drawing = False
    return {"ok": True, "plan": plan}


@app.post("/api/piece_picture")
async def piece_picture_make(body: dict):
    """Ask ChatGPT to draw one piece of the planned set, made for Tripo or Meshy. Uses one picture from your ChatGPT plan."""
    from starlette.concurrency import run_in_threadpool
    from . import chatgpt, chess
    folder = _maker_folder()
    if folder is None:
        return _fail("Open the chess set first.")
    plan = chess.load_plan(folder)
    if not plan:
        return _fail("Plan the set first: type a theme and press Plan the set.")
    if S.drawing:
        return _fail("ChatGPT is already drawing a picture. Wait for that one first.", 409)
    S.drawing = True
    try:
        name = await run_in_threadpool(lambda: chess.draw_piece(plan, str(body.get("piece", "")), folder, fix=(str(body.get("fix") or "")[:400] or None)))
    except ValueError as e:
        return _fail(str(e))
    finally:
        S.drawing = False
    return {"ok": True, "name": name, "pictures": chess.pictures_of(folder), "usage": chatgpt.usage()}


@app.post("/api/piece_check")
async def piece_check(body: dict):
    """Show ChatGPT all the pieces' pictures together: do they look like one matching set on its theme? No picture is made."""
    from starlette.concurrency import run_in_threadpool
    from . import chess
    folder = _maker_folder()
    if folder is None:
        return _fail("Open the chess set first.")
    plan = chess.load_plan(folder)
    if not plan:
        return _fail("Plan the set first.")
    if S.drawing:
        return _fail("ChatGPT is busy with a picture. Wait for that one first.", 409)
    S.drawing = True
    try:
        got = await run_in_threadpool(lambda: chess.check_set(plan, folder))
    except ValueError as e:
        return _fail(str(e))
    finally:
        S.drawing = False
    return {"ok": True, "check": got}


@app.post("/api/new_maker")
async def new_maker(body: dict):
    """Start a new project from a template in the maker library."""
    from . import makers
    if S.building or S.finding:
        return JSONResponse({"error": "I'm still busy with the current project. Try again when it has finished."}, status_code=409)
    tid = str(body.get("template") or "")
    if tid not in makers.TEMPLATES:
        return _fail("I don't know that template.")
    t = makers.TEMPLATES[tid]
    base = project.safe_name(t["title"].lower().replace(" ", "_"))
    name, n = base, 2
    while (project.PROJECTS / name).exists():
        name, n = f"{base}_{n}", n + 1
    (project.PROJECTS / name).mkdir(parents=True)
    output = body.get("output") if body.get("output") in t["outputs"] else t["outputs"][0]
    start = makers.defaults(tid)
    if t.get("big"):                                   # a big toy starts with the printer bed you picked last time
        from . import bedfit
        start.update({k: v for k, v in bedfit.remembered().items() if k in start})
    recipe.create_maker(project.recipe_path(name), name, tid, output, start)
    open_project(name)
    return {"project": name}


@app.post("/api/maker")
def maker_set(body: dict):
    """The template's settings and output (3d or laser), as the page has them now."""
    from . import makers
    r = S.result
    if not S.project or r is None or r.get("kind") != "maker":
        return _fail("Open a maker project first.")
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    t = makers.TEMPLATES[part["template"]]
    output = body.get("output") if body.get("output") in t["outputs"] else part["output"]
    settings = makers.clean_settings(part["template"], body.get("settings") or {})
    if t.get("big"):                                   # remember the printer bed for the next big toy
        from . import bedfit
        bedfit.remember(settings)
    recipe.set_maker(path, part["id"], output, settings)
    start_build()
    return {"ok": True}


@app.post("/api/new_design")
async def new_design(request: Request):
    """Start a new project with an empty shape board. With {"stand": true}, from an open model: the model standing on a
    rounded base with its name along the front (CAD plan stage C4)."""
    from . import design, models
    if S.building or S.finding:
        return JSONResponse({"error": "I'm still busy with the current project. Try again when it has finished."}, status_code=409)
    try:
        body = await request.json()
    except Exception:
        body = {}
    shapes, base = None, "my_design"
    if isinstance(body, dict) and body.get("stand"):
        r = S.result
        if not S.project or r is None or r.get("kind") in ("door", "part", "design", "maker") or not r.get("saved_stl"):
            return _fail("Open your model first (and let it finish building), then press Put it on a stand.")
        value = f"project:{S.project}/{r['saved_stl'].name}"
        try:
            solid = models.load(value)
        except ValueError as e:
            return _fail(str(e))
        b = solid.bounding_box()
        name_words = design.name_from(S.project)
        shapes = design.stand_shapes(value, (b[3] - b[0], b[4] - b[1], b[5] - b[2]), name_words)
        base = f"{project.safe_name(S.project)}_stand"
    name, n = base, 2
    while (project.PROJECTS / name).exists():
        name, n = f"{base}_{n}", n + 1
    (project.PROJECTS / name).mkdir(parents=True)
    recipe.create_design(project.recipe_path(name), name)
    if shapes:
        recipe.set_design_shapes(project.recipe_path(name), "design", shapes)
    open_project(name)
    return {"project": name}


def _pictures_folder():
    return project.PROJECTS / S.project / "pictures"


@app.post("/api/design/picture")
async def design_picture_add(request: Request):
    """A picture (PNG, JPG) or drawing (SVG, DXF) for a picture shape, kept in the project's pictures folder."""
    from . import cad_extras
    if not S.project:
        return _fail("Open a project first.")
    blob = await request.body()
    name = Path(urllib.parse.unquote(request.headers.get("x-file-name", "picture.png"))).name
    ext = Path(name).suffix.lower()
    if ext not in cad_extras.PICTURE_TYPES:
        return _fail("Use a picture (.png, .jpg) or a drawing (.svg, .dxf).")
    if not blob or len(blob) > 25_000_000:
        return _fail("That file is empty or too big (over 25 MB).")
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(name).stem)[:60] or "picture"
    folder = _pictures_folder()
    folder.mkdir(parents=True, exist_ok=True)
    out, n = folder / f"{safe}{ext}", 2
    while out.exists() and out.read_bytes() != blob:
        out, n = folder / f"{safe}_{n}{ext}", n + 1
    out.write_bytes(blob)
    try:
        cad_extras.picture_outline(out, 30)
    except Exception as e:                                          # noqa: BLE001 - a picture with no outline in it
        out.unlink(missing_ok=True)
        return _fail(str(e) if isinstance(e, ValueError) else "I couldn't read that picture.")
    return {"ok": True, "name": out.name}


@app.get("/api/design/pictures")
def design_pictures():
    folder = _pictures_folder() if S.project else None
    return {"pictures": sorted(p.name for p in folder.iterdir() if p.is_file()) if folder and folder.exists() else []}


@app.get("/api/picture_outline")
def picture_outline(name: str, size: float = 30.0):
    """A picture's outline as rings (like text outlines), for drawing it on the board."""
    from . import cad_extras
    if not S.project:
        return _fail("Open a project first.")
    try:
        path = cad_extras.picture_path({"picture": name}, project.PROJECTS / S.project)
        cs = cad_extras.picture_outline(path, max(1.0, min(400.0, float(size))))
    except ValueError as e:
        return _fail(str(e))
    return {"rings": [[[round(float(x), 2), round(float(y), 2)] for x, y in ring] for ring in cs.to_polygons()]}


@app.post("/api/design/import")
async def design_import(request: Request):
    """A drawing file (SVG or DXF) turned into drawing shapes: the page adds them to the board."""
    from . import cad_extras
    import tempfile
    blob = await request.body()
    name = urllib.parse.unquote(request.headers.get("x-file-name", "drawing.svg"))
    ext = Path(name).suffix.lower()
    if ext not in (".svg", ".dxf"):
        return _fail("Use an SVG or DXF drawing file.")
    try:
        width = max(5.0, min(400.0, float(request.query_params.get("width", 80))))
    except ValueError:
        width = 80.0
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / f"drawing{ext}"
        f.write_bytes(blob)
        try:
            shapes = cad_extras.import_shapes(f, width)
        except ValueError as e:
            return _fail(str(e))
        except Exception:                                          # noqa: BLE001
            return _fail("I couldn't read that drawing file.")
    return {"shapes": shapes}


@app.get("/api/ready_parts")
def ready_parts():
    """The ready-made parts for the shape board, with the few sizes each one asks for."""
    from . import ready
    return {"parts": ready.catalogue()}


@app.post("/api/ready_part")
def ready_part(body: dict):
    """The shapes of one ready-made part, made from the sizes typed. The page puts them on the board."""
    from . import ready
    try:
        return {"shapes": ready.make(body.get("id"), body.get("values") or {}), "note": ready.note(body.get("id"), body.get("values") or {})}
    except ValueError as e:
        return _fail(str(e))


@app.post("/api/design")
def design_set(body: dict):
    """Every shape on the board, as the page has it now. Written into the recipe, then the exact part is rebuilt."""
    from . import design
    r = S.result
    if not S.project or r is None or r.get("kind") != "design":
        return _fail("Open a shape board first.")
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    try:
        shapes = []
        for s in body["shapes"][:200]:
            kind = str(s["shape"])
            if kind not in design.KINDS:
                raise ValueError
            item = {"shape": kind,
                    "size": [round(min(design.LARGEST_MM, max(design.SMALLEST_MM, float(x))), 2) for x in s["size"]][:3],
                    "at": [round(float(x), 2) for x in s["at"]][:3],
                    "turn": round(float(s.get("turn") or 0) % 360, 2), "hole": bool(s.get("hole"))}
            if len(item["size"]) != 3 or len(item["at"]) != 3:
                raise ValueError
            if kind == "tube":                    # at least 1.2 mm across, so its wall can be the smallest the recipe takes (0.4)
                item["size"][0] = item["size"][1] = max(1.2, item["size"][0])
                item["wall"] = round(max(0.4, min(float(s.get("wall") or design.WALL_MM), item["size"][0] / 2 - 0.2)), 2)
            if kind == "text":
                item["text"] = str(s.get("text") or design.DEFAULT_TEXT)[:200]
                item["font"] = str(s.get("font") or design.DEFAULT_FONT)[:80]
            if kind == "model":
                item["model"] = str(s.get("model") or "sample:tower")[:300]
            if s.get("moves"):
                from . import cad_fits
                mv = cad_fits.clean_moves(s["moves"])
                if mv:
                    item["moves"] = mv
            if kind == "split" and s.get("lip"):
                item["lip"] = True
            if kind in ("screw", "thread", "picture", "text"):
                from . import cad_extras
                more, _ = cad_extras.extra_fields(s, kind)
                if kind == "picture" and "picture" not in more:
                    raise ValueError
                item.update(more)
                if kind == "screw":
                    item["hole"] = True
            if kind == "drawing":
                pts = [[round(float(q[0]), 2), round(float(q[1]), 2)] for q in (s.get("points") or [])][:design.MOST_POINTS]
                if len(pts) < 3:
                    raise ValueError
                item["points"] = pts
                item["mode"] = "spin" if s.get("mode") == "spin" else "pull"
                if item["mode"] == "spin":
                    if s.get("angle") is not None and float(s["angle"]) < 360:
                        item["angle"] = round(min(360.0, max(1.0, float(s["angle"]))), 2)
                else:
                    if s.get("extrude") in ("in", "both"):
                        item["extrude"] = s["extrude"]
                    if s.get("top") in ("circle", "square"):
                        item["top"] = s["top"]
                    if s.get("top_scale") is not None and abs(float(s["top_scale"]) - 100) > 0.01:
                        item["top_scale"] = round(min(400.0, max(1.0, float(s["top_scale"]))), 2)
                    if s.get("twist"):
                        item["twist"] = round(min(1440.0, max(-1440.0, float(s["twist"]))), 2)
                    if float(s.get("frame") or 0) > 0:
                        item["frame"] = round(min(50.0, max(0.4, float(s["frame"]))), 2)
            if s.get("apart") and not item["hole"]:
                item["apart"] = True
            if s.get("fit") and item["hole"]:
                item["fit"] = True
            if float(s.get("round") or 0) > 0 and kind not in design.NO_ROUNDING:
                item["round"] = round(min(100.0, float(s["round"])), 2)
                item["edge"] = "bevel" if s.get("edge") == "bevel" else "round"
                if s.get("edges") in design.EDGE_CHOICES and (kind == "box" or s["edges"] not in design.BOX_EDGES):
                    item["edges"] = s["edges"]            # (one edge by name, like "top front", is for a box)
            if s.get("id") is not None:
                item["id"] = int(s["id"])
            for flag in ("off", "free", "overlap"):
                if s.get(flag):
                    item[flag] = True
            if item.get("overlap"):
                item["hole"] = False
            if s.get("colour") and not item["hole"] and 1 < int(s["colour"]) <= design.COLOURS:      # a filament number; 1 isn't written
                item["colour"] = int(s["colour"])
            if s.get("tilt"):
                item["tilt"] = [round(float(v) % 360, 2) for v in s["tilt"]][:2]
                if len(item["tilt"]) != 2:
                    raise ValueError
            if s.get("flip"):
                item["flip"] = "".join(c for c in "xyz" if c in str(s["flip"]))
            rp = s.get("repeat")
            if rp and rp.get("kind") in design.REPEATS:
                item["repeat"] = {"kind": rp["kind"], "n": max(1, min(design.MOST_COPIES, int(rp.get("n") or 1)))}
                if rp["kind"] == "grid":
                    item["repeat"]["m"] = max(1, min(design.MOST_COPIES, int(rp.get("m") or 1)))
                if rp["kind"] in ("row", "grid"):
                    item["repeat"]["gap"] = round(float(rp.get("gap") or 25), 2)
                    if rp["kind"] == "grid":
                        item["repeat"]["gap2"] = round(float(rp.get("gap2") or rp.get("gap") or 25), 2)
                if rp["kind"] == "ring" and rp.get("about") is not None:
                    item["repeat"]["about"] = int(rp["about"])
                if rp["kind"] == "path":                  # copies along a drawing's line
                    if rp.get("along") is not None:
                        item["repeat"]["along"] = int(rp["along"])
                    for flag in ("closed", "follow"):
                        if rp.get(flag):
                            item["repeat"][flag] = True
                    if float(rp.get("gap") or 0) > 0:     # a set gap between copies instead of how many
                        item["repeat"]["gap"] = round(min(design.LARGEST_MM, max(design.SMALLEST_GAP_MM, float(rp["gap"]))), 2)
            if item["hole"] and s.get("only") is not None:
                only = design.only_value(s["only"])        # one shape's id, or a list of ids
                if only is not None:
                    item["only"] = only
            if float(s.get("shell") or 0) > 0:
                item["shell"] = round(min(50.0, max(0.4, float(s["shell"]))), 2)
                item["open"] = s.get("open") if s.get("open") in design.OPENINGS else "top"
            if isinstance(s.get("use"), dict):
                use = {k: str(v).strip()[:120] for k, v in s["use"].items() if k in design.USE_KEYS and str(v).strip()}
                if use:
                    item["use"] = use
            shapes.append(item)
        sizes = sets = active = None
        if isinstance(body.get("sizes"), dict):
            sizes = {}
            for k, v in list(body["sizes"].items())[:60]:
                name = design.size_name(k)
                if name:
                    sizes[name] = str(v).strip()[:120]
            sets = {}
            for name, vals in list((body.get("sets") or {}).items())[:12]:
                name = str(name).strip()[:30]
                if name and name != design.MAIN_SET and isinstance(vals, dict):
                    sets[name] = {design.size_name(k): str(v).strip()[:120] for k, v in vals.items() if design.size_name(k) in sizes}
            active = body.get("set") if body.get("set") in sets else None
    except (TypeError, ValueError, KeyError):
        return _fail("I couldn't read those shapes.")
    recipe.set_design_shapes(path, part["id"], shapes)
    if sizes is not None:
        recipe.set_design_sizes(path, part["id"], sizes, sets, active)
    start_build()
    return {"ok": True}


@app.post("/api/new_door")
async def new_door():
    """Start a new project holding one small test door with a print-in-place hinge."""
    if S.building:
        return JSONResponse({"error": "I'm still busy with the current project. Try again when it has finished."}, status_code=409)
    name, n = "test_door", 2
    while (project.PROJECTS / name).exists():
        name, n = f"test_door_{n}", n + 1
    (project.PROJECTS / name).mkdir(parents=True)
    recipe.create_door(project.recipe_path(name), name)
    open_project(name)
    return {"project": name}


def _newest_model(path):
    """The project whose repaired model was saved most recently, or None."""
    models = vehicle_kits.models_beside(path)
    return max(models, key=lambda name: models[name].stat().st_mtime) if models else None


@app.post("/api/new_part")
async def new_part(request: Request):
    """Start a new project holding one code-built part, a few building parts, or a whole kit."""
    body = await request.json()
    kind = body.get("type")
    two_walls = lambda path, name: recipe.create_building(path, name, [                                   # noqa: E731
        ("wall_a", "wall_panel", "    size: [64, 48, 4]          # width, height and thickness in mm\n"),
        ("wall_b", "wall_panel", "    size: [48, 48, 4]          # width, height and thickness in mm\n")])
    one_wall = lambda path, name: recipe.create_building(path, name, [("wall1", "wall_panel", None)])        # noqa: E731
    makers = {"chassis": ("truck", recipe.create_chassis), "wheel_set": ("wheels", recipe.create_wheel_set),
              "corner_test": ("corner_test", two_walls), "building": ("building", one_wall),
              "stable": ("stable", lambda path, name: recipe.create_kit(path, name, "stable")),
              "truck": ("box_truck", lambda path, name: recipe.create_kit(path, name, "truck")),
              # a new trailer is sized for the model worked on most recently, if there is one
              "trailer": ("trailer", lambda path, name: recipe.create_kit(path, name, "trailer", cargo=_newest_model(path)))}
    if kind == "preset":                                 # a kit saved earlier, with its sizes
        wanted = str(body.get("preset"))
        saved = next((q for q in recipe.kit_presets() if q["name"] == wanted), None)
        if saved is None:
            return _fail("I can't find that saved kit any more.")
        kind = "preset"
        makers[kind] = (project.safe_name(wanted), lambda path, name: recipe.create_kit(path, name, saved["type"], preset=saved["file"]))
    if kind not in makers:
        return _fail("I can't make that kind of part yet.")
    if S.building:
        return JSONResponse({"error": "I'm still busy with the current project. Try again when it has finished."}, status_code=409)
    base, make = makers[kind]
    name, n = base, 2
    while (project.PROJECTS / name).exists():
        name, n = f"{base}_{n}", n + 1
    (project.PROJECTS / name).mkdir(parents=True)
    make(project.recipe_path(name), name)
    open_project(name)
    return {"project": name}


@app.post("/api/part")
async def part_(request: Request):
    """A setting of a code-built part was changed in the page: write it into the recipe, then rebuild from the recipe."""
    body = await request.json()
    r = S.result
    if not S.project or r is None or r.get("kind") != "part":
        return _fail("Open a chassis or a wheel set first.")
    if S.building:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part = _current_part(resolved)
    if part.get("kit"):
        return _fail("This part belongs to the kit. To change it, change the kit's sizes at the top.")
    door = "same"
    try:
        if part["type"] in panels.TYPES:
            changes = panels.changes_for_recipe(part, body.get("changes") or {})
            panels.build_shapes(panels.with_changes(part, changes), resolved)               # an impossible part is explained, not written into the recipe
            door = changes.pop("door", "same")
        else:
            changes = vehicles.changes_for_recipe(part, body.get("changes") or {})
            trial = {**part, **{k: v for k, v in changes.items()}}
            vehicles.precheck(trial, resolved)
    except ValueError as e:
        return _fail(str(e))
    if changes:
        recipe.update_part(path, part["id"], changes)
    if door != "same":                                   # the door in a wall's doorway is its own entry in the recipe
        recipe.set_door(path, part["id"], door)
    if changes or door != "same":
        start_build()
    return {"ok": True}


@app.post("/api/kit")
async def kit_(request: Request):
    """A kit's size was changed in the page: write it into the recipe, then rebuild every part from the recipe."""
    body = await request.json()
    if not S.project or not S.kit:
        return _fail("Open a kit first.")
    if S.building:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved.get("kit"):
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    try:
        changes = kits.changes_for_recipe(resolved["kit"], body.get("changes") or {})
        trial = {**resolved["kit"], **changes}
        if "cargo" in changes:                              # a model's name, or three sizes: what the recipe reader would make of it
            name = changes["cargo"] if isinstance(changes["cargo"], str) else None
            models = vehicle_kits.models_beside(path)
            trial["cargo"] = {"name": name, "file": models.get(name) if name else None,
                              "size": vehicle_kits.model_size(models[name]) if name else list(changes["cargo"])}
        for part in kits.expand(trial):                     # sizes that can't make the kit are explained, not written down
            if part["type"] in panels.TYPES:
                panels.build_shapes(part, resolved)
            else:
                vehicles.precheck(part, resolved)
    except ValueError as e:
        return _fail(str(e))
    recipe.update_kit(path, changes)
    start_build()
    return {"ok": True}


@app.post("/api/kit_save")
async def kit_save(request: Request):
    """Save this project's kit, at its present sizes, as a preset that new projects can start from."""
    name = project.safe_name(str((await request.json()).get("name") or "").strip())
    if not S.project or not S.kit:
        return _fail("Open a kit first.")
    if not name:
        return _fail("Give the kit a name, like: big_stable")
    try:
        saved = recipe.save_kit_preset(project.recipe_path(S.project), name)
    except KeyError:
        return _fail("This project's recipe has no kit in it.")
    return {"ok": True, "file": f"kits\\{saved.name}", "name": name}


@app.post("/api/select")
async def select(request: Request):
    """Look at another part of the project."""
    pid = str((await request.json()).get("id"))
    if pid not in S.results:
        return _fail("I can't find that part.")
    S.current, S.result = pid, S.results[pid]
    S.version += 1
    return {"ok": True}


@app.post("/api/add_part")
async def add_part(request: Request):
    """Add one more building part to the project, with its usual settings."""
    kind = (await request.json()).get("type")
    if not S.project or S.result is None:
        return _fail("Open a project first.")
    if kind not in panels.TYPES:
        return _fail("I can't add that kind of part.")
    if S.building:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems):
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    if any(q["type"] not in panels.TYPES for q in resolved["parts"]):
        return _fail("Parts can only be added to a building project. Start one with 'New building part'.")
    S.current = recipe.add_part(path, kind)
    start_build()
    return {"ok": True, "id": S.current}


@app.post("/api/delete_part")
async def delete_part(request: Request):
    """Remove the part being looked at from the project."""
    if not S.project or S.result is None or S.current is None:
        return _fail("Open a project first.")
    if S.result.get("kit"):
        return _fail("This part belongs to the kit, so it can't be removed on its own.")
    if S.building:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    try:
        recipe.delete_part(path, S.current)
    except ValueError as e:
        return _fail(str(e))
    except KeyError:
        return _fail("I can't find that part in the recipe any more.")
    folder = project.PROJECTS / S.project / "output"
    for ending in (".stl", ".step", "_checks.txt", "_print_settings.txt"):     # its own saved files go with it; they can always be made again
        (folder / f"{S.current}{ending}").unlink(missing_ok=True)
    S.current = None
    start_build()
    return {"ok": True}


@app.post("/api/door")
async def door(request: Request):
    """A door setting was changed in the page: write it into the recipe, then rebuild from the recipe."""
    body = await request.json()
    r = S.result
    if not S.project or r is None or r.get("kind") != "door":
        return _fail("Open a test door first.")
    if S.building:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    limits = {"width": (8, 250, "The door's width"), "height": (12, 250, "The door's height"),
              "thickness": (1.2, 12, "The thickness"), "frame": (3, 40, "The frame's width")}
    changes, hinge = {}, {}
    try:
        for key, (lo, hi, words) in limits.items():
            if key in body and body[key] not in (None, ""):
                value = float(body[key])
                if not lo <= value <= hi:
                    return _fail(f"{words} should be between {lo:g} and {hi:g} mm.")
                changes[key] = value
        given = body.get("hinge") or {}
        if "knuckles" in given:
            n = given["knuckles"]
            if n in (None, "", 0, "0", "auto"):
                hinge["knuckles"] = None
            elif int(n) in (3, 5, 7, 9):
                hinge["knuckles"] = int(n)
            else:
                return _fail("The number of knuckles should be 3, 5 or 7.")
        for key, (lo, hi, _, what) in recipe.HINGE_NUMBERS.items():
            if key in given:
                if given[key] in (None, ""):
                    hinge[key] = None
                else:
                    value = float(given[key])
                    if not lo <= value <= hi:
                        return _fail(f"That is outside the range for {what}: {lo:g} to {hi:g}.")
                    hinge[key] = value
    except (TypeError, ValueError):
        return _fail("That value doesn't look like a number.")
    if hinge:
        changes["hinge"] = hinge
    if changes:
        # try the numbers before writing them, so an impossible hinge is explained instead of breaking the project
        part = _current_part(resolved)
        trial = {**part["hinge"], **{k: v for k, v in hinge.items()}}
        trial = {k: v for k, v in trial.items() if v is not None}
        if "tight" in trial:
            trial["bearing_clearance"] = trial.pop("tight")
        try:
            knuckle_hinge.sizes(**{**knuckle_hinge.DEFAULTS, "length": changes.get("height", part["size"][1]),
                                   "thickness": changes.get("thickness", part["thickness"]),
                                   **{k: v for k, v in trial.items() if k in knuckle_hinge.DEFAULTS}})
        except ValueError as e:
            return _fail(str(e))
        recipe.update_door(path, part["id"], changes)
        start_build()
    return {"ok": True}


@app.post("/api/open")
async def open_(request: Request):
    name = (await request.json()).get("name", "")
    if name not in project.list_projects():
        return JSONResponse({"error": "I can't find that project."}, status_code=404)
    open_project(name)
    return {"ok": True}


def _move_project(old: str, new: str, copy: bool):
    """Rename (or copy) a project's folder, its recipe file and the recipe's own "project:" line, and its Home picture.
    Model files inside the folder are named in the recipe relative to the folder, so they keep working."""
    import re as _re
    src, dst = project.PROJECTS / old, project.PROJECTS / new
    if copy:
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("output"))     # the copy's print files are made again
    else:
        src.rename(dst)
    (dst / f"{old}.yaml").rename(dst / f"{new}.yaml")
    path = dst / f"{new}.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(_re.sub(r"(?m)^project:\s*\S+", f"project: {new}", text, count=1), encoding="utf-8")
    old_snap, new_snap = _snap_file(old), _snap_file(new)
    if old_snap is not None and new_snap is not None and old_snap.exists():
        (shutil.copy2 if copy else shutil.move)(old_snap, new_snap)


def _free_name(base: str) -> str:
    name, n = base, 2
    while (project.PROJECTS / name).exists():
        name, n = f"{base}_{n}", n + 1
    return name


@app.post("/api/rename")
async def rename_(request: Request):
    """Give a project a new name (its folder, recipe and Home picture all follow)."""
    body = await request.json()
    old, title = str(body.get("name") or ""), str(body.get("title") or "").strip()
    if old not in project.list_projects():
        return _fail("I can't find that project.", 404)
    if S.building or S.finding:
        return JSONResponse({"error": "I'm still busy making it. Rename it when it has finished."}, status_code=409)
    if not title:
        return _fail("Type a name first.")
    new = project.safe_name(title[:60])
    if new == old:
        return {"ok": True, "project": old}
    if (project.PROJECTS / new).exists():
        return _fail(f"You already have a project called “{new.replace('_', ' ')}”. Pick another name.")
    was_open = S.project == old
    try:
        _move_project(old, new, copy=False)
    except OSError:
        return _fail("I couldn't rename it. Close any File Explorer or Notepad window showing that project, then try again.")
    if was_open:
        open_project(new)
    elif _load_settings().get("last_project") == old:
        _save_settings(last_project=new)
    return {"ok": True, "project": new}


@app.post("/api/duplicate")
async def duplicate_(request: Request):
    """A copy of a project to try something different, opened straight away. The original is not changed."""
    old = str((await request.json()).get("name") or "")
    if old not in project.list_projects():
        return _fail("I can't find that project.", 404)
    if S.building or S.finding:
        return JSONResponse({"error": "I'm still busy making it. Duplicate it when it has finished."}, status_code=409)
    new = _free_name(project.safe_name(old + "_copy"))
    try:
        _move_project(old, new, copy=True)
    except OSError:
        shutil.rmtree(project.PROJECTS / new, ignore_errors=True)
        return _fail("I couldn't make the copy. Is the disk full?")
    open_project(new)
    return {"ok": True, "project": new}


PRINT_KINDS = {".3mf": ("3MF", "Keeps the colours: open it in your slicer"), ".stl": ("STL", "The shape only, in one colour"),
               ".svg": ("SVG", "For the laser: red cut, blue score, black engrave"), ".dxf": ("DXF", "For the laser, if your program prefers DXF"),
               ".obj": ("OBJ", "The shape, for other 3D programs"), ".pdf": ("PDF", "A sheet to print on paper")}


def _print_file(name: str):
    """A file in the open project's output folder, by its name only (never a path)."""
    if not S.project or not name or name != Path(name).name or Path(name).suffix.lower() not in PRINT_KINDS:
        return None
    f = project.PROJECTS / S.project / "output" / name
    return f if f.is_file() else None


@app.get("/api/print_files")
def print_files():
    """The open project's print files, for the cards on the Files step."""
    out = []
    folder = project.PROJECTS / S.project / "output" if S.project else None
    if folder is not None and folder.is_dir():
        files = sorted((f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in PRINT_KINDS),
                       key=lambda f: (list(PRINT_KINDS).index(f.suffix.lower()), f.name))
        for f in files[:40]:
            kind, what = PRINT_KINDS[f.suffix.lower()]
            out.append({"name": f.name, "kind": kind, "what": what, "bytes": f.stat().st_size})
    return {"project": S.project or "", "files": out}


@app.get("/api/print_file")
def print_file_get(name: str = ""):
    """Save a copy of one print file (the browser puts it in Downloads, or asks where)."""
    f = _print_file(name)
    if f is None:
        return _fail("That file isn't there any more. Go back to Make and change something to make it again.", 404)
    return FileResponse(f, filename=f"{S.project}_{f.name}", media_type="application/octet-stream")


@app.post("/api/show_print_file")
async def show_print_file(request: Request):
    """Open File Explorer with this print file picked out."""
    f = _print_file(str((await request.json()).get("name") or ""))
    if f is None:
        return {"ok": False}
    try:
        subprocess.Popen(["explorer.exe", "/select,", str(f)])
    except OSError:
        return {"ok": False}
    return {"ok": True}


def _model_for_colors():
    """The recipe entry of the model being looked at, for a change to its colours: (path, part) or a refusal."""
    if not S.project or S.result is None or S.result.get("kind") in ("door", "part", "design", "maker"):
        return None, _fail("Open a model first.")
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return None, _fail("The recipe has a problem that needs fixing first (see the red box).")
    return path, _current_part(resolved)


@app.post("/api/colors")
async def colors_(request: Request):
    """The model's colours were changed in the page: write that into the recipe, then rebuild from the recipe."""
    body = await request.json()
    path, part = _model_for_colors()
    if path is None:
        return part
    now = part["colors"]
    paint = part["file"].parent / f"{project.safe_name(part['id'])}_paint.json"
    if body.get("action") == "on":
        recipe.set_colors(path, part["id"], {"count": colors.DEFAULT_COUNT})
    elif body.get("action") == "off":
        recipe.set_colors(path, part["id"], None)
    elif now is None:
        return _fail("Turn the colours on first.")
    elif "count" in body:
        try:
            n = int(body["count"])
        except (TypeError, ValueError):
            return _fail("The number of colours should be a whole number.")
        if not 1 <= n <= colors.MAX_COLORS:
            return _fail(f"There can be 1 to {colors.MAX_COLORS} colours.")
        if n != now["count"]:                            # the colours are numbered afresh, so earlier changes no longer point at the same ones
            if paint.exists():                           # (your painting is kept as a spare beside the recipe, never just deleted)
                shutil.copyfile(paint, paint.with_name(paint.stem + f"_spare_{now['count']}_colours.json"))
            paint.unlink(missing_ok=True)
            recipe.set_colors(path, part["id"], {"count": n, "change": None, "merge": None, "paint": None})
    elif "change" in body or "merge" in body:
        key = "change" if "change" in body else "merge"
        try:
            n = int(body[key]["n"])
        except (TypeError, ValueError, KeyError):
            return _fail("I couldn't tell which colour that was.")
        if not 1 <= n <= now["count"]:
            return _fail("I couldn't tell which colour that was.")
        values = dict(now[key])
        if key == "change":
            if body[key].get("color") in (None, ""):         # back to the colour that was found
                values.pop(n, None)
            elif colors.from_hex(body[key].get("color")) is None:
                return _fail("That doesn't look like a colour.")
            else:
                values[n] = colors.to_hex(colors.from_hex(body[key]["color"]))
        else:
            into = int(body[key].get("into") or 0)
            if into in (0, n):
                values.pop(n, None)
            elif not 1 <= into <= now["count"]:
                return _fail("I couldn't tell which colour to fold it into.")
            else:
                values[n] = into
                values = {k: v for k, v in values.items() if k != into}      # the colour it joins prints as itself
        recipe.set_colors(path, part["id"], {key: values})
    else:
        return _fail("I didn't understand that change.")
    start_build()
    return {"ok": True}


@app.post("/api/colour_picture")
async def colour_picture(request: Request):
    """The model's colour picture is dropped in: copy it into the project folder and use it."""
    path, part = _model_for_colors()
    if path is None:
        return part
    name = Path(urllib.parse.unquote(request.headers.get("x-file-name", "colours.jpg"))).name
    if Path(name).suffix.lower() not in colors.PICTURES:
        return _fail("That isn't a picture I can read. The colour picture is usually a .jpg or .png that came with the model.")
    target = part["file"].parent / (project.safe_name(Path(name).stem) + Path(name).suffix.lower())
    with target.open("wb") as f:                         # a copy inside the project: the original is never touched
        async for chunk in request.stream():
            f.write(chunk)
    recipe.set_colors(path, part["id"], {"picture": target.name})
    start_build()
    return {"ok": True, "picture": target.name}


@app.post("/api/paint")
async def paint(request: Request):
    """A brush stroke was painted on the model (or the last one undone, or all cleared): keep the strokes beside the recipe."""
    body = await request.json()
    path, part = _model_for_colors()
    if path is None:
        return part
    if part["colors"] is None:
        return _fail("Turn the colours on first.")
    file = part["file"].parent / f"{project.safe_name(part['id'])}_paint.json"
    try:
        strokes = json.loads(file.read_text(encoding="utf-8")).get("strokes", []) if file.exists() else []
    except ValueError:
        strokes = []
    if body.get("clear"):
        strokes = []
    elif body.get("undo"):
        strokes = strokes[:-1]
    else:
        try:
            pts = [[round(float(x), 2) for x in p[:3]] for p in body["points"]][:2000]
            stroke = {"color": int(body["color"]), "r": round(min(20.0, max(0.3, float(body["r"]))), 2), "h": part["height"], "points": pts}
        except (TypeError, ValueError, KeyError, IndexError):
            return _fail("I couldn't read that brush stroke.")
        if not pts or not 1 <= stroke["color"] <= part["colors"]["count"]:
            return _fail("I couldn't read that brush stroke.")
        strokes.append(stroke)
    if strokes:
        file.write_text(json.dumps({"strokes": strokes}), encoding="utf-8")
        recipe.set_colors(path, part["id"], {"paint": file.name})
    else:
        file.unlink(missing_ok=True)
        recipe.set_colors(path, part["id"], {"paint": None})
    S.stamp = _stamp(path)                               # the recipe changed, but wait for the brush to stop before rebuilding
    if S.paint_timer is not None:
        S.paint_timer.cancel()
    S.paint_timer = threading.Timer(0.1 if body.get("clear") or body.get("undo") else 4.0, start_build)
    S.paint_timer.daemon = True
    S.paint_timer.start()
    return {"ok": True, "strokes": len(strokes)}


@app.post("/api/set")
async def set_(request: Request):
    """Something was changed in the 3D view: write it into the recipe, then rebuild from the recipe."""
    body = await request.json()
    if not S.project:
        return JSONResponse({"error": "Open a model first."}, status_code=400)
    if S.result is not None and S.result.get("kind") in ("door", "part", "design", "maker"):
        return JSONResponse({"error": "This project is a code-built part. Use its own settings."}, status_code=400)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return JSONResponse({"error": "The recipe has a problem that needs fixing first (see the red box)."}, status_code=400)
    part = _current_part(resolved)
    changes = {}
    if "height" in body:
        try:
            h = float(body["height"])
        except (TypeError, ValueError):
            h = 0
        if not 5 <= h <= 2000:
            return JSONResponse({"error": "Height should be between 5 and 2000 mm."}, status_code=400)
        changes["height"] = h
    if body.get("turn") in ("x", "y", "z"):
        changes["up"], changes["front"] = repair.turn(part["up"], part["front"], body["turn"])
        if S.result is not None and "height" not in changes:
            # keep the model the same real size: its new height is whichever side now points up
            size = S.result["after"]["size"]
            flat = part["repair"]["flatten_bottom"]
            if not isinstance(flat, (int, float)):               # auto: about what it shaved
                flat = 0.0
            new_h = {"x": size[1], "y": size[0], "z": size[2]}[body["turn"]]
            changes["height"] = round(float(new_h) - (flat if body["turn"] != "z" else 0), 1)
    if isinstance(body.get("repair"), dict):
        changes["repair"] = {k: v for k, v in body["repair"].items() if k in recipe.REPAIR_RULES}
    if "mode" in body:
        if body["mode"] not in recipe.MODES:
            return JSONResponse({"error": "I don't know that way of printing."}, status_code=400)
        recipe.set_mode(path, part["id"], body["mode"])
        if not changes:
            start_build()
            return {"ok": True}
    if changes:
        recipe.update(path, part["id"], changes)
        if body.get("turn") in ("x", "y", "z") and (part["joints"] or part["spine"]):
            recipe.turn_joints(path, part["id"], repair.QUARTER[body["turn"]].tolist())
        start_build()
    return {"ok": True}


def _picture_prompts():
    from . import chatgpt
    return {"flexi_critter": chatgpt.STYLES["flexi_critter"], "mini_flexi": chatgpt.STYLES["mini_flexi"]}


def _fail(text, code=400):
    return JSONResponse({"error": text}, status_code=code)


def cut_angles(axis):
    """A cut direction as two plain angles: turn (0 = straight across the body, facing front-to-back) and tilt (up or down)."""
    a = np.asarray(axis, dtype=float)
    a = a / (np.linalg.norm(a) or 1.0)
    if a[1] < -1e-9 or (abs(a[1]) <= 1e-9 and (a[0] < -1e-9 or (abs(a[0]) <= 1e-9 and a[2] < 0))):
        a = -a                                              # the same cut, described pointing towards the back
    tilt = float(np.degrees(np.arcsin(np.clip(a[2], -1, 1))))
    turn = 0.0 if abs(a[0]) < 1e-9 and abs(a[1]) < 1e-9 else float(np.degrees(np.arctan2(a[0], a[1])))
    return round(turn, 1), round(tilt, 1), a


def axis_from_angles(turn, tilt):
    h, t = np.radians(float(turn)), np.radians(float(tilt))
    return [float(np.cos(t) * np.sin(h)), float(np.cos(t) * np.cos(h)), float(np.sin(t))]


@app.post("/api/joint")
async def joint(request: Request):
    """Add a joint where the model was clicked, change, move or delete one, or set the automatic joints.
    Always by writing the recipe, which is then rebuilt."""
    body = await request.json()
    r = S.result
    if not S.project or r is None:
        return _fail("Open a model first.")
    if r.get("kind") in ("door", "part", "design", "maker"):
        return _fail("Joints are for sculpted models. This project is a code-built part.")
    if S.building:
        return _fail("I'm still busy building. Try again in a moment.", 409)
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems) or not resolved["parts"]:
        return _fail("The recipe has a problem that needs fixing first (see the red box).")
    part_id = _current_part(resolved)["id"]
    size = r["after"]["size"]
    action = body.get("action")
    jid = str(body.get("id"))
    kept = False

    def find(point, normal):
        if "_body" not in r:
            r["_body"] = joints.Body(r["verts"], r["faces"])
        return joints.locate(r["_body"], point, normal)

    def info():
        return next((j for j in r["joints"] if j["id"] == jid and j["ok"]), None)

    try:
        if action == "spine":
            n = int(body.get("n", 0))
            if not 0 <= n <= recipe.SPINE_MOST:
                return _fail(f"The number of automatic joints should be between 0 and {recipe.SPINE_MOST}.")
            along = body.get("along")
            if along is not None and along not in recipe.SPINE_ALONG:
                return _fail("I don't know that spine direction.")
            kind = body.get("kind")
            if kind is not None and kind != "auto" and kind not in recipe.SPINE_TYPES:
                return _fail("That joint type can't go along a body by itself.")
            figure = body.get("figure")
            recipe.set_spine(path, part_id, n, along, kind, figure=None if figure is None else bool(figure))
            start_build()
            return {"ok": True}
        if action == "figure":                          # a mini flexi figure: lie it face up, flatten its back, flexi joints at neck and waist
            part = _current_part(resolved)
            changes = {"repair": {"flatten_bottom": "back"}}
            said = "Mini flexi figure: "
            if size[2] > max(size[0], size[1]):         # it stands up: lay it on its back, head towards the back of the bed
                old = repair.orientation_matrix(part["up"], part["front"])
                up = part["front"]
                front = part["up"][1:] if part["up"].startswith("-") else "-" + part["up"]
                changes["up"], changes["front"] = up, front
                changes["height"] = round(float(size[1]), 1)       # the same real size: its depth is now its height
                if part["joints"]:
                    turn = repair.orientation_matrix(up, front) @ old.T
                    recipe.turn_joints(path, part_id, np.round(turn).tolist())
                said += "I laid it on its back with its head towards the back of the bed, "
            else:
                said += "it already lies flat, so I kept it as it is, "
            recipe.update(path, part_id, changes)
            recipe.set_spine(path, part_id, 2, "front-to-back", "flexi", figure=True)
            start_build()
            return {"ok": True, "said": said + "cut its back flat so its hands, neck and waist lie on the bed (Flatten bottom: back), "
                                           "and put flexi joints at the neck and the waist. Check the joints' notes when it has built."}
        if action == "limbs":                           # find the legs and the head yourself, and put a joint at each
            from starlette.concurrency import run_in_threadpool
            from . import limbs
            if "_solid" not in r:
                r["_solid"] = repair.to_manifold(r["verts"], r["faces"])
            kind = recipe.MODE_JOINT.get(_current_part(resolved).get("mode"), "ball")
            have = [np.asarray(j["at"], dtype=float) for j in r["joints"] if j.get("ok") and j.get("at") is not None]
            S.finding, S.progress = True, "Looking for the legs and the head…"

            def look():
                found = limbs.find(r["_solid"])
                spots = [("leg", g) for g in found["legs"]] + ([("neck", found["neck"])] if found["neck"] else [])
                new = []
                for n, (word, g) in enumerate(spots, 1):
                    at0 = np.asarray(g["at"], dtype=float)
                    if any(np.linalg.norm(at0 - h) < max(8.0, 0.7 * g["width"]) for h in have):
                        continue                            # there is a joint there already
                    S.progress = f"Putting in joint {n} of {len(spots)}…"
                    # which piece should hold the socket? A thin leg under a wide body is often the better place for it:
                    # both ways are tried where the leg or neck was found, and the one that builds with fewer warnings is kept
                    tries = []
                    for flip in (False, True):
                        j = {"id": "try", "type": kind, "at": [float(v) for v in at0], "axis": [float(v) for v in g["axis"]], "d": None,
                             "clearance": None, "gap": None, "swing": None, "flip": flip}
                        try:
                            _, infos, _ = joints.apply(r["_solid"], r["verts"], r["faces"], [j], resolved["calibration"], resolved["printer"]["material"])
                        except Exception:                   # noqa: BLE001 - a way that can't be built is just not used
                            continue
                        if infos[0]["ok"]:
                            tries.append((sum(1 for note in infos[0]["notes"] if note.startswith("Warning")), flip))
                    if tries:
                        warned, flip = min(tries)
                        new.append((word, at0, np.asarray(g["axis"], dtype=float), flip, warned))
                        continue
                    at, axis, _ = joints.best_spot(r["_solid"], r["verts"], r["faces"], {"at": at0, "axis": np.asarray(g["axis"], dtype=float)},
                                                   resolved["calibration"], resolved["printer"]["material"], kind, steps=(0, -2, 2))
                    if at is None or np.linalg.norm(np.asarray(at) - at0) > 5.0:      # keep to the leg or neck that was found
                        at, axis = at0, np.asarray(g["axis"], dtype=float)
                    new.append((word, at, axis, False, 1))
                return found, new
            try:
                found, new = await run_in_threadpool(look)
            finally:
                S.finding = False
            for word, at, axis, flip, _ in new:
                made_id = recipe.add_joint(path, part_id, _pct(r, at), [float(v) for v in axis], name=word)
                if flip:
                    recipe.update_joint(path, part_id, made_id, {"flip": True})
            legs, neck = len(found["legs"]), found["neck"] is not None
            if not new:
                if legs or neck:
                    return {"ok": True, "added": 0, "said": "The legs and head I can find already have joints."}
                return {"ok": True, "added": 0, "said": "I couldn't see separate legs or a neck on this model (it may be sitting, or its legs "
                                                          "run into its body). Use the buttons above and click where each joint should go."}
            start_build()
            what = " and ".join(w for w in ([f"{legs} leg{'s' if legs != 1 else ''}"] if legs else []) + (["the neck"] if neck else []))
            said = (f"I found {what} and put {'a joint' if len(new) == 1 else f'{len(new)} joints'} in. "
                    "Drag a leg or the head to see it move. Any joint you don't want can be deleted below.")
            if any(warned for *_, warned in new):           # say what to do, before the joint cards' warnings puzzle anyone
                said += (" Some of these are a tight fit at this size (see the warnings below): a taller model on the Size step gives the "
                         "joints more room.")
            return {"ok": True, "added": len(new), "said": said}
        if action == "add":
            try:
                found = find(body["point"], body.get("normal"))
            except ValueError as e:
                return _fail(str(e))
            words = None
            if body.get("name") in ("knee", "elbow"):  # a guided hinge: right where it was clicked, folding the way that limb does
                jid_new = recipe.add_joint(path, part_id, _pct(r, found["at"]), found["axis"], "hinge", name=body["name"],
                                           bends="back" if body["name"] == "knee" else "front")
                start_build()
                return {"ok": True, "id": jid_new, "said": None}
            hinge_said = None
            if body.get("name"):                        # a guided joint: look near the click for the spot that builds cleanly
                from starlette.concurrency import run_in_threadpool
                if "_solid" not in r:
                    r["_solid"] = repair.to_manifold(r["verts"], r["faces"])
                S.finding, S.progress = True, "Finding the best spot for the joint…"

                def say(m):
                    S.progress = m
                try:
                    at, axis, words = await run_in_threadpool(joints.best_spot, r["_solid"], r["verts"], r["faces"], found,
                                                              resolved["calibration"], resolved["printer"]["material"], "ball", say)
                finally:
                    S.finding = False
                if at is not None:
                    found = {**found, "at": at, "axis": axis}
            jid_new = recipe.add_joint(path, part_id, _pct(r, found["at"]), found["axis"], name=body.get("name"))
            if body.get("name") == "shoulder":         # a shoulder: the ball, and a hinge a little way down that lifts the arm out
                if "_body" not in r:
                    r["_body"] = joints.Body(r["verts"], r["faces"])
                try:
                    h_at, h_axis = joints.shoulder_hinge_spot(r["_body"], found["at"], found["axis"], r.get("_solid"))
                    recipe.add_joint(path, part_id, _pct(r, h_at), h_axis, "hinge", name="shoulderhinge", bends="out")
                    hinge_said = ("Your shoulder is two joints: a ball where the arm meets the body (it swings and spins) and, "
                                  "just below it, a hinge that lifts the arm out to the side.")
                except ValueError as e:
                    hinge_said = str(e)
            start_build()
            said = " ".join(t for t in (words, hinge_said) if t) or None
            return {"ok": True, "id": jid_new, "said": said}

        # everything below is about one existing joint. An automatic joint first becomes one of your own.
        autos = (r.get("spine") or {}).get("joints") or []
        if any(a["id"] == jid for a in autos):
            keep = [a for a in autos if not (action == "delete" and a["id"] == jid)]
            ids = recipe.keep_spine_joints(path, part_id, [(_pct(r, a["at"]), a["axis"]) for a in keep])
            kept = True
            if action == "delete":
                start_build()
                return {"ok": True, "kept": True}
            now = info()
            jid_new = ids[[a["id"] for a in keep].index(jid)]
        else:
            now = info()
            jid_new = jid

        if action == "delete":
            recipe.delete_joint(path, part_id, jid_new)
        elif action == "move":
            try:
                found = find(body["point"], body.get("normal"))
            except ValueError as e:
                if kept:
                    start_build()
                return _fail(str(e))
            recipe.update_joint(path, part_id, jid_new, {"at": _pct(r, found["at"]), "axis": found["axis"]})
        elif action == "nudge":
            mm = float(body.get("mm", 0))
            if now is None or not -50 <= mm <= 50:
                return _fail("That joint can't be slid because it wasn't built. Use Move and click a new spot instead.")
            _, _, along_cut = cut_angles(now["axis"])
            at = np.asarray(now["at"], dtype=float) + along_cut * mm
            recipe.update_joint(path, part_id, jid_new, {"at": _pct(r, at.tolist()), "axis": now["axis"]})
        elif action == "set":
            changes = {}
            given = body.get("changes") or {}
            if "d" in given:
                d = given["d"]
                if d in (None, "", "auto"):
                    changes["d"] = None
                else:
                    d = float(d)
                    if not 2 <= d <= 80:
                        return _fail("The ball size should be between 2 and 80 mm.")
                    changes["d"] = d
            words = {"clearance": "The air gap", "gap": "The gap between segments", "swing": "The bend", "lip": "The lip"}
            for key, (lo, hi, _) in recipe.JOINT_NUMBERS.items():
                if key in given:
                    if given[key] in (None, ""):
                        changes[key] = None
                    else:
                        value = float(given[key])
                        if not lo <= value <= hi:
                            return _fail(f"{words[key]} should be between {lo:g} and {hi:g}.")
                        changes[key] = value
            if "flip" in given:
                changes["flip"] = bool(given["flip"])
            if "type" in given:
                if given["type"] not in recipe.JOINT_TYPES:
                    return _fail("That joint type isn't built yet.")
                changes["type"] = given["type"]
                if given["type"] != "hinge" and (now or {}).get("swing", 0) > recipe.BALL_SWING_MOST:
                    changes["swing"] = None                 # a knee's big bend doesn't carry over to a ball
            if "belly" in given:
                if given["belly"] not in recipe.JOINT_BELLY:
                    return _fail("A flexi joint's belly is open or closed.")
                changes["belly"] = None if given["belly"] == "open" else "closed"
            if "bends" in given:
                if given["bends"] not in recipe.JOINT_BENDS:
                    return _fail("A hinge folds back (a knee), front (an elbow) or out to the side (a shoulder).")
                changes["bends"] = given["bends"]
            kind_now = given.get("type") or (now or {}).get("type")
            if changes.get("swing") is not None and kind_now != "hinge" and changes["swing"] > recipe.BALL_SWING_MOST:
                return _fail(f"The bend should be between 0 and {recipe.BALL_SWING_MOST} degrees. Only a hinge (a knee or elbow) bends further.")
            if "turn" in given or "tilt" in given:
                turn, tilt = float(given.get("turn", 0)), float(given.get("tilt", 0))
                if not (-90 <= turn <= 90 and -90 <= tilt <= 90):
                    return _fail("Turn and tilt should each be between -90 and 90 degrees.")
                changes["axis"] = axis_from_angles(turn, tilt)
            if given.get("straighten"):
                changes["axis"] = None                      # no direction in the recipe = I find the smallest cut again
            if changes:
                recipe.update_joint(path, part_id, jid_new, changes)
        else:
            return _fail("Unknown joint action.")
    except KeyError:
        return _fail("I can't find that joint in the recipe any more.")
    except (TypeError, ValueError):
        return _fail("That value doesn't look like a number.")
    start_build()
    return {"ok": True, "kept": kept, "id": jid_new}


@app.post("/api/calibrate")
async def calibrate_(request: Request):
    """Make a test strip, save the number found with it, or switch the open project to the printer's numbers."""
    body = await request.json()
    action, kind = body.get("action"), str(body.get("kind") or "ball")
    if action == "make":
        if Strip.making:
            return _fail("I'm already making a test strip.", 409)
        if kind not in calibrate.strips():
            return _fail(f"The test strip for {calibrate.WORDS.get(kind, kind)} isn't built yet - it arrives in a later phase.")
        Strip.making, Strip.progress, Strip.error = calibrate.strip_kind(kind), "Getting ready…", None
        threading.Thread(target=_make_strip, args=(kind,), daemon=True).start()
        return {"ok": True}
    if action == "save":
        try:
            done = calibrate.save(kind, body.get("value"), body.get("material") or "PLA")
        except ValueError as e:
            return _fail(str(e))
        done["applied"] = _use_printer_numbers({kind: done["value"]})
        return {"ok": True, **done}
    if action == "adopt":
        mine = calibrate.saved()
        if not mine:
            return _fail("There is no number saved for your printer yet. Print the test strip first.")
        if not _use_printer_numbers(mine):
            return _fail("The recipe has a problem that needs fixing first (see the red box).")
        return {"ok": True}
    return _fail("Unknown calibration action.")


def _use_printer_numbers(values) -> bool:
    """Write the printer's gaps into the open project's recipe and rebuild it. False if there is nothing open to change."""
    if not S.project:
        return False
    path = project.recipe_path(S.project)
    resolved, problems = recipe.read(path)
    if resolved is None or recipe.has_errors(problems):
        return False
    recipe.set_calibration(path, values)
    start_build()
    return True


@app.post("/api/reveal")
async def reveal(request: Request):
    what = (await request.json()).get("what")
    try:
        if what == "calibration":
            calibrate.FOLDER.mkdir(exist_ok=True)
            os.startfile(calibrate.FOLDER)
            return {"ok": True}
        if what == "strip_how_to":
            subprocess.Popen(["notepad.exe", str(calibrate.strip_files("ball")["how_to"])])
            return {"ok": True}
    except Exception:
        return {"ok": False}
    if not S.project:
        return {"ok": False}
    folder = project.PROJECTS / S.project
    try:
        if what == "folder":
            os.startfile(folder)                                   # opens File Explorer
        elif what == "pictures":
            (folder / "pictures").mkdir(exist_ok=True)
            os.startfile(folder / "pictures")
        elif what == "output":
            os.startfile(folder / "output" if (folder / "output").exists() else folder)
        elif what == "parts" and (folder / "output" / "parts").exists():
            os.startfile(folder / "output" / "parts")
        elif what == "colors" and S.result is not None and (S.result.get("outputs") or {}).get("colors"):
            subprocess.Popen(["explorer.exe", "/select,", str(S.result["outputs"]["colors"]["file"])])
        elif what == "plate" and S.plate and S.plate.get("file"):
            subprocess.Popen(["explorer.exe", "/select,", str(S.plate["file"])])
        elif what == "parts_list" and S.result is not None and S.result["outputs"]["parts_list"]:
            subprocess.Popen(["notepad.exe", str(S.result["outputs"]["parts_list"])])
        elif what == "parts_list" and S.plate and S.plate.get("list"):
            subprocess.Popen(["notepad.exe", str(S.plate["list"])])
        elif what == "assembly" and S.kit and S.kit.get("assembly"):
            subprocess.Popen(["notepad.exe", str(S.kit["assembly"])])
        elif what == "kits":
            recipe.KITS_FOLDER.mkdir(exist_ok=True)
            os.startfile(recipe.KITS_FOLDER)
        elif what in ("card", "checks_file") and S.result is not None and S.result["outputs"].get(what):
            subprocess.Popen(["notepad.exe", str(S.result["outputs"][what])])
        elif what == "recipe":
            subprocess.Popen(["notepad.exe", str(project.recipe_path(S.project))])
        elif what == "report" and S.result is not None:
            subprocess.Popen(["notepad.exe", str(S.result["saved_report"])])
    except Exception:
        return {"ok": False}
    return {"ok": True}


# ----------------------------------------------------------------------------
# The slicer helper, step (a): open the print file in a slicer already on this computer (app/slicer.py). Never slices,
# never installs anything, never sends anything to a printer.
# ----------------------------------------------------------------------------
def _print_file_choices():
    """The open project's print files, best first: a colour 3MF (a maker's, the plate's, the one-plate colour file, the
    painted colours), then the plain print files."""
    r = S.result or {}
    out = r.get("outputs") or {}
    got = [out.get("3mf")]
    got += [pl.get("3mf") for pl in r.get("plates") or []]
    got += [pl.get("file3mf") for pl in (S.plate or {}).get("plates") or []]
    got.append((S.solo or {}).get("file"))
    if isinstance(out.get("colors"), dict):
        got.append(out["colors"].get("file"))
    got += [out.get("print"), *(out.get("prints") or []), out.get("flexi"), out.get("all_parts"), out.get("stl"), r.get("saved_stl")]
    return [g for g in got if g]


@app.get("/api/slicer")
def slicer_info():
    """Which slicer the "Open in the slicer" button would use (None when none is installed)."""
    from . import slicer
    found = slicer.find_slicers()
    return {"slicer": found[0]["name"] if found else None, "all": [f["name"] for f in found]}


@app.post("/api/slicer/open")
def slicer_open():
    """Open the open project's print file (the 3MF with its colours when there is one) in the best slicer found."""
    from . import slicer
    if not S.project:
        return {"ok": False, "say": "Open a project first."}
    if (S.result or {}).get("kind") == "maker" and S.result.get("output") == "laser":
        return {"ok": False, "say": "These are laser cutting files, so they go to your laser software, not a 3D printing slicer."}
    path = slicer.pick_file(_print_file_choices(), project.PROJECTS / S.project / "output")
    if path is None:
        return {"ok": False, "say": "There is no print file yet. Let the model finish building, then try again."}
    return slicer.open_in_slicer(path)


@app.post("/api/slicer/time")
def slicer_time():
    """The slicer helper, step (b): Bambu Studio's (or OrcaSlicer's) own print time and grams for the open project's
    print file, from a quiet slice of a copy (app/slicer.py). Never breaks: with no answer the rough guess stands."""
    from . import bedfit, slicer
    keep = " The rough guess on the Check step still stands."
    try:
        r = S.result or {}
        if not S.project:
            return {"ok": False, "say": "Open a project first."}
        if r.get("kind") == "maker" and r.get("output") == "laser":
            return {"ok": False, "say": "These are laser cutting files, so there is no print time for them."}
        using = slicer.quiet_slicer()
        if using is None:
            return {"ok": False, "say": "This needs Bambu Studio or OrcaSlicer on this computer (both are free)." + keep}
        plates = [pl.get("3mf") for pl in r.get("plates") or [] if pl.get("3mf") and Path(pl["3mf"]).is_file()]
        one = slicer.pick_file(_print_file_choices(), project.PROJECTS / S.project / "output")
        files = plates[:12] if len(plates) > 1 else ([one] if one else [])
        if not files:
            return {"ok": False, "say": "There is no print file yet. Let the model finish building, then try again."}
        bed, printer = ((S.resolved or {}).get("printer") or {}).get("bed") or (256.0, 256.0, 256.0), None
        settings = (r.get("part") or {}).get("settings") if r.get("kind") == "maker" else None
        if isinstance(settings, dict) and settings.get("bed_size"):       # a big toy's own bed choice
            bed = bedfit.choose(settings, bed)
            printer = str(settings["bed_size"]) if str(settings["bed_size"]) in bedfit.PRINTERS else None
        got = slicer.quiet_slice(files, bed, printer)
        if got is None:
            return {"ok": False, "say": f"{using['name']} couldn't work this one out (it may be too big for its printers, or "
                                        "it took too long)." + keep}
        return {"ok": True, **got}
    except Exception:
        return {"ok": False, "say": "That didn't work this time." + keep}


@app.post("/api/paint_guide")
def paint_guide_make(body: dict | None = None):
    """A paint-by-numbers guide (PDF and a PNG picture of it) in the open project's output folder, for a print in one
    light colour that is painted by hand (app/paint_guide.py). Never breaks: anything it can't do is said in plain words."""
    try:
        from . import paint_guide
        if not S.project:
            return {"ok": False, "say": "Open a project first."}
        if S.building:
            return {"ok": False, "say": "I'm still building. Try again in a moment."}
        folder = project.PROJECTS / S.project / "output"
        got = paint_guide.for_project(S.result, S.project, folder)
        if got.get("ok") and (body or {}).get("open", True):
            try:
                os.startfile(folder / got["file"])
            except Exception:                                      # noqa: BLE001 - made, just not opened
                pass
        return got
    except Exception:                                              # noqa: BLE001
        return {"ok": False, "say": "I couldn't make the paint guide this time. Nothing was changed."}


# ----------------------------------------------------------------------------
def _port_busy():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def _warm_up():
    """The CAD engine takes several seconds to load the first time; do it quietly in the background."""
    try:
        import build123d  # noqa: F401
    except Exception:
        _log_crash()
    try:                                   # the Home page's little pictures, drawn once and kept
        from . import makers
        for tid in makers.TEMPLATES:
            makers.thumbnail(tid)
    except Exception:
        _log_crash()


def main():
    import uvicorn
    url = f"http://127.0.0.1:{PORT}/"
    if _port_busy():                       # already running: just bring the page up
        webbrowser.open(url)
        return
    last = _load_settings().get("last_project")
    if last in project.list_projects():
        open_project(last, build=False)    # remembered for "Carry on", built when it is opened
    threading.Thread(target=_warm_up, daemon=True).start()
    print("Articulator is running.")
    print(f"If the page didn't open by itself, go to {url} in your browser.")
    print("Keep this window open while you work. Close it to stop Articulator.")
    if "--no-browser" not in sys.argv and not os.environ.get("ARTICULATOR_NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
