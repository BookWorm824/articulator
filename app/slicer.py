"""Open the project's print file in a slicer that is already installed on this computer (the slicer helper, step a).

Articulator never slices, never installs anything and never sends anything to a printer: it finds a slicer program the
owner installed and starts it with the print file (a 3MF, so the colours come too), and the owner presses Print there.

Step (b), further down: ask that slicer, quietly, for its own print time and grams (quiet_slice). Articulator still has
no slicer of its own: the installed Bambu Studio or OrcaSlicer does the work, on a copy, in a temporary folder.

Slicers are looked for in this order (the first one found is used):
  1. Flash Studio Desktop: Flashforge's own free slicer for the Creator 5 Pro (it used to be called Orca-Flashforge).
  2. OrcaSlicer (free; Flash Studio is built on it, and it knows the Creator 5 Pro too).
  3. Bambu Studio.
  4. PrusaSlicer.
  5. UltiMaker Cura.
Each is searched for in the usual install folders: Program Files, Program Files (x86) and the user's own
AppData\\Local\\Programs. Nothing on the computer is changed by looking.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

# (key, name, install folder patterns under a root (a "/" means one folder inside another), program name patterns)
SLICERS = [
    ("flash_studio", "Flash Studio Desktop",
     ["flash studio*", "flashstudio*", "flashforge/flash studio*", "flashforge/flashstudio*",
      "orca-flashforge*", "orca_flashforge*", "flashforge/orca-flashforge*"],
     ["flash*studio*.exe", "orca-flashforge*.exe", "orca_flashforge*.exe"]),
    ("orca", "OrcaSlicer", ["orcaslicer*", "orca slicer*"], ["orca-slicer.exe", "orcaslicer.exe"]),
    ("bambu", "Bambu Studio", ["bambu studio*", "bambustudio*"], ["bambu-studio.exe", "bambustudio.exe"]),
    ("prusa", "PrusaSlicer", ["prusa3d/prusaslicer*", "prusaslicer*"], ["prusa-slicer.exe"]),
    ("cura", "UltiMaker Cura", ["ultimaker cura*", "cura*"], ["ultimaker-cura.exe", "cura.exe"]),
]
FILE_TYPES = (".3mf", ".stl", ".obj")
NONE_FOUND = ("I couldn't find a slicer on this computer. For your Flashforge Creator 5 Pro, install Flash Studio "
              "Desktop, Flashforge's free slicer (from flashforge.com). OrcaSlicer (free, from orcaslicer.com) works "
              "too. Then press this button again.")


def roots() -> list[Path]:
    """The folders programs are usually installed in, each once."""
    seen, out = set(), []
    local = os.environ.get("LOCALAPPDATA")
    for r in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles(x86)"),
              str(Path(local) / "Programs") if local else None):
        if r and r.lower() not in seen and Path(r).is_dir():
            seen.add(r.lower())
            out.append(Path(r))
    return out


def _natural(name: str):
    """Sort key so "Cura 5.10" comes after "Cura 5.9"."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name.lower())]


def _children(folder: Path, pattern: str, dirs: bool) -> list[Path]:
    """Entries of a folder whose name matches a pattern (any case), newest version first."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    hits = [folder / n for n in names if fnmatch.fnmatch(n.lower(), pattern)]
    hits = [h for h in hits if (h.is_dir() if dirs else h.is_file())]
    return sorted(hits, key=lambda h: _natural(h.name), reverse=True)


def _folders(root: Path, pattern: str) -> list[Path]:
    found = [root]
    for part in pattern.split("/"):
        found = [d for f in found for d in _children(f, part, True)]
    return found


def _program(folder: Path, exes) -> Path | None:
    for pat in exes:
        for f in _children(folder, pat, False):
            if "unins" not in f.name.lower() and "console" not in f.name.lower():
                return f
    return None


def find_slicers(search=None) -> list[dict]:
    """Every slicer found, best first: [{"key", "name", "exe"}]. `search` replaces the usual install folders (tests)."""
    places = [Path(p) for p in search] if search is not None else roots()
    out = []
    for key, name, folders, exes in SLICERS:
        exe = None
        for root in places:
            for pat in folders:
                for folder in _folders(root, pat):
                    exe = _program(folder, exes)
                    if exe:
                        break
                if exe:
                    break
            if exe:
                break
        if exe:
            out.append({"key": key, "name": name, "exe": str(exe)})
    return out


def pick_file(candidates, folder=None) -> Path | None:
    """The file to open: the first 3MF given (it carries the colours), else the first STL/OBJ given, else the newest
    3MF or STL in the folder. The files given are the current build's; the folder can hold older ones."""
    given = [Path(c) for c in candidates if c]
    for c in given:
        if c.suffix.lower() == ".3mf" and c.is_file():
            return c
    for c in given:
        if c.suffix.lower() in FILE_TYPES and c.is_file():
            return c
    newest = lambda pat: max(Path(folder).glob(pat), key=lambda p: p.stat().st_mtime, default=None)  # noqa: E731
    if folder and Path(folder).is_dir():
        return newest("*.3mf") or newest("*.stl")
    return None


def _launch(exe: str, path: str):
    """Start the slicer with the file, on its own (it stays open when Articulator closes)."""
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([exe, path], cwd=str(Path(exe).parent), creationflags=flags, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def open_in_slicer(path, slicers=None) -> dict:
    """Open a print file in the best slicer found. Returns {"ok", "say", and "slicer"/"file" when it opened}."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return {"ok": False, "say": "There is no print file yet. Let the model finish building, then try again."}
    if p.suffix.lower() not in FILE_TYPES:
        return {"ok": False, "say": f"{p.name} isn't a print file a slicer can open."}
    found = find_slicers() if slicers is None else slicers
    if not found:
        return {"ok": False, "say": NONE_FOUND, "slicer": None}
    best = found[0]
    try:
        _launch(best["exe"], str(p))
    except OSError:
        return {"ok": False, "say": f"{best['name']} wouldn't start. Try opening it from the Start menu, then open "
                                    f"{p.name} from the project's output folder.", "slicer": best["name"]}
    colour = " with its colours" if p.suffix.lower() == ".3mf" else ""
    return {"ok": True, "slicer": best["name"], "file": str(p),
            "say": f"Opening {p.name}{colour} in {best['name']}. It can take a few seconds to appear. "
                   f"Check it there, then press Print in {best['name']}."}


# ----------------------------------------------------------------------------
# Step (b): the slicer's own print time and grams, from a quiet slice (11 December 2026).
#
# Bambu Studio (or OrcaSlicer, the same family) is run without its window on a copy of the print file, in a temporary
# folder, with its own standard settings for a printer with this bed: 0.2 mm layers, 15% infill, PLA. Its figures are read
# from the file it writes and the temporary folder is deleted. Nothing is ever sent to a printer, and the slicer's own
# folders are only read: its "system" printer settings, which are stored as chains ("inherits") and are joined up here
# into whole settings files, because the slicer stops without a word when it is given none.
#
# Anything going wrong (no slicer, a setting missing, taking too long, a part left out) gives None, and the page keeps
# estimate.py's rough guess.
# ----------------------------------------------------------------------------

QUIET = {"bambu": "BambuStudio", "orca": "OrcaSlicer"}       # slicers that can slice quietly: their settings folder name
SLICE_SECONDS = 90.0                                         # one file gets this long, then it is stopped
ALL_SECONDS = 240.0                                          # and a project with several plates this long in all
MAX_SLOTS = 16
# The printers these slicers carry settings for, smallest bed first.
PROFILES = [
    {"printer": "Bambu Lab A1 mini", "bed": (180.0, 180.0), "machine": "Bambu Lab A1 mini 0.4 nozzle",
     "process": "0.20mm Standard @BBL A1M", "filament": "Bambu PLA Basic @BBL A1M"},
    {"printer": "Bambu Lab A1", "bed": (256.0, 256.0), "machine": "Bambu Lab A1 0.4 nozzle",
     "process": "0.20mm Standard @BBL A1", "filament": "Bambu PLA Basic @BBL A1"},
    {"printer": "Bambu Lab A2L", "bed": (330.0, 320.0), "machine": "Bambu Lab A2L 0.4 nozzle",
     "process": "0.20mm Standard @BBL A2L", "filament": "Bambu PLA Basic @BBL A2L 0.4 nozzle"},
]
# One colour per filament slot, all different: two slots given the very same filament make the slicer leave the second
# colour's parts out without saying so.
SLOT_COLOURS = ["#00AE42", "#F72323", "#0A6CF5", "#F5C211", "#FFFFFF", "#161616", "#FF7A00", "#A03CF7",
                "#8E9089", "#00C1D4", "#F55A74", "#6F5034", "#BECF00", "#5E43B7", "#C12E1F", "#0C6283"]
_cache: dict = {}
_one_at_a_time = threading.Lock()


def quiet_slicer(slicers=None) -> dict | None:
    """The slicer a quiet slice would use (Bambu Studio first: it is the one this was tried with), or None."""
    found = find_slicers() if slicers is None else slicers
    for key in QUIET:
        for f in found:
            if f["key"] == key:
                return f
    return None


def settings_folder(key: str) -> Path | None:
    """Where a slicer keeps its own printer settings (read only): ...\\AppData\\Roaming\\BambuStudio\\system\\BBL."""
    base = os.environ.get("APPDATA")
    if not base or key not in QUIET:
        return None
    folder = Path(base) / QUIET[key] / "system" / "BBL"
    return folder if folder.is_dir() else None


def pick_profile(bed, printer=None) -> dict:
    """The slicer's printer to slice for: the one with this bed, else the smallest one this bed fits inside, else the
    biggest. "other" is True when that is not the owner's printer (a bed of another size, or a printer these slicers
    have no settings for, like the Flashforge Creator 5 Pro), and "own" is that printer's name when it is known."""
    from . import bedfit
    try:
        w, d = float(bed[0]), float(bed[1])
    except (TypeError, ValueError, IndexError):
        w, d = 256.0, 256.0
    exact = next((p for p in PROFILES if abs(p["bed"][0] - w) < 1.0 and abs(p["bed"][1] - d) < 1.0), None)
    best = exact or next((p for p in PROFILES if p["bed"][0] >= w and p["bed"][1] >= d), PROFILES[-1])
    named = bedfit.PRINTERS.get(str(printer)) if printer else None
    return {**best, "other": exact is None or named is not None, "own": named["name"] if named else None}


def flatten(folder, kind: str, name: str, _depth=0) -> dict:
    """One of the slicer's own settings ("machine", "process" or "filament") with everything it inherits filled in.
    Only <folder>/<kind>/<name>.json files are read. Raises if one is missing or the chain goes round in a circle."""
    if _depth > 12 or not name or any(c in name for c in '/\\:*?"<>|') or ".." in name:
        raise ValueError(f"not a settings name: {name!r}")
    got = json.loads((Path(folder) / kind / f"{name}.json").read_text(encoding="utf-8"))
    if not isinstance(got, dict):
        raise ValueError(f"not settings: {name!r}")
    out = {}
    if got.get("inherits"):
        out.update(flatten(folder, kind, str(got["inherits"]), _depth + 1))
    for extra in got.get("include") or []:                    # the printer's start, end and colour change steps
        part = flatten(folder, kind, str(extra), _depth + 1)
        out.update({k: v for k, v in part.items() if k not in ("name", "type", "from", "setting_id", "instantiation")})
    out.update({k: v for k, v in got.items() if k not in ("inherits", "include")})
    return out


def slots_used(path) -> list[int]:
    """Which filament slots a print file's parts are on: [1] for an STL or a 3MF that doesn't say."""
    used = set()
    try:
        with zipfile.ZipFile(path) as z:
            root = ET.fromstring(z.read("Metadata/model_settings.config"))
        for obj in root.findall("object"):
            whole = next((m.get("value") for m in obj.findall("metadata") if m.get("key") == "extruder"), "1")
            parts = obj.findall("part")
            for part in parts:
                own = next((m.get("value") for m in part.findall("metadata") if m.get("key") == "extruder"), whole)
                used.add(int(own))
            if not parts:
                used.add(int(whole))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ET.ParseError):
        return [1]
    used = sorted(s for s in used if 1 <= s <= MAX_SLOTS)
    return used or [1]


def read_slice_info(text: str) -> dict | None:
    """The figures in a sliced file's Metadata/slice_info.config: {"seconds", "grams", "filaments": [{"slot", "grams",
    "metres"}], "objects", "skipped"}, or None when it isn't one."""
    try:
        plate = ET.fromstring(text).find("plate")
        if plate is None:
            return None
        meta = {m.get("key"): m.get("value") for m in plate.findall("metadata")}
        filaments = [{"slot": int(f.get("id")), "grams": float(f.get("used_g") or 0.0), "metres": float(f.get("used_m") or 0.0)}
                     for f in plate.findall("filament")]
        objects = plate.findall("object")
        out = {"seconds": int(float(meta["prediction"])), "filaments": sorted(filaments, key=lambda f: f["slot"]),
               "grams": round(sum(f["grams"] for f in filaments), 2), "objects": len(objects),
               "skipped": sum(1 for o in objects if str(o.get("skipped")).lower() == "true")}
    except (ET.ParseError, KeyError, TypeError, ValueError):
        return None
    return out if out["seconds"] > 0 and out["grams"] > 0 else None


def all_there(info: dict, slots) -> bool:
    """Did every colour get printed? Each filament slot the file uses must have used some plastic, and nothing may have
    been skipped (the slicer leaves parts out without a word when two slots hold the same filament)."""
    used = {f["slot"] for f in info["filaments"] if f["grams"] > 0}
    return bool(info["objects"]) and not info["skipped"] and set(slots) <= used


def _command(exe: str) -> list:
    return [str(exe)]


def _run(cmd, cwd, seconds) -> bool:
    """Run the slicer without a window and wait. True when it finished in time; when it didn't, it is stopped (only the
    program started here, and anything it started)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, cwd=str(cwd), creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        proc.wait(timeout=seconds)
        return True
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=flags, timeout=15,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            except (OSError, subprocess.SubprocessError):
                pass
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        return False


def _stamp(path: Path):
    st = path.stat()
    return (str(path.resolve()).lower(), st.st_mtime_ns, st.st_size)


def _slice_one(path: Path, slicer: dict, profile: dict, folder: Path, seconds: float) -> dict | None:
    """Slice one print file in a temporary folder and read the slicer's figures. Raises or gives None on any trouble."""
    slots = slots_used(path)
    work = Path(tempfile.mkdtemp(prefix="articulator_slice_"))
    try:
        source = work / ("in" + path.suffix.lower())
        shutil.copyfile(path, source)                         # the slicer only ever sees a copy
        (work / "machine.json").write_text(json.dumps(flatten(folder, "machine", profile["machine"])), encoding="utf-8")
        (work / "process.json").write_text(json.dumps(flatten(folder, "process", profile["process"])), encoding="utf-8")
        filament = flatten(folder, "filament", profile["filament"])
        names = []
        for n in range(1, max(slots) + 1):                    # one filament file per slot, each a different colour
            colour = SLOT_COLOURS[(n - 1) % len(SLOT_COLOURS)]
            (work / f"filament_{n}.json").write_text(
                json.dumps({**filament, "filament_colour": [colour], "default_filament_colour": [colour]}), encoding="utf-8")
            names.append(f"filament_{n}.json")
        cmd = _command(slicer["exe"]) + ["--slice", "0", "--load-settings", "machine.json;process.json",
                                         "--load-filaments", ";".join(names), "--export-3mf", "out.gcode.3mf", source.name]
        if not _run(cmd, work, seconds):
            return None
        result = work / "out.gcode.3mf"
        if not result.is_file():
            return None
        with zipfile.ZipFile(result) as z:
            info = read_slice_info(z.read("Metadata/slice_info.config").decode("utf-8", "replace"))
        if info is None or not all_there(info, slots):
            return None
        info["changes"] = None
        try:                                                  # how many times the colour is swapped, when the slicer says
            said = json.loads((work / "result.json").read_text(encoding="utf-8"))
            if said.get("return_code", 0) != 0:
                return None
            info["changes"] = int(said["sliced_plates"][0]["filament_change_times"])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            pass
        return info
    finally:
        shutil.rmtree(work, ignore_errors=True)


def quiet_slice(paths, bed=(256.0, 256.0, 256.0), printer=None, slicers=None, seconds=SLICE_SECONDS) -> dict | None:
    """The slicer's own time and grams for a print file (or for each plate's file, added up), or None when that can't be
    had for any reason: the caller keeps its rough guess. `bed` is the bed chosen in the app and `printer` its name
    there when it has one ("c5pro"). Answers are remembered until a file changes. Gives
    {"slicer", "printer", "other", "own", "files", "seconds", "grams", "colours": [{"slot", "grams"}], "changes", "say"}."""
    try:
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        files = [Path(p) for p in paths or [] if p]
        if not files or any(not f.is_file() or f.suffix.lower() not in (".3mf", ".stl") for f in files):
            return None
        slicer = quiet_slicer(slicers)
        if slicer is None:
            return None
        folder = slicer.get("settings") or settings_folder(slicer["key"])
        if folder is None:
            return None
        profile = pick_profile(bed, printer)
        key = (slicer["exe"].lower(), profile["printer"], profile["other"], profile["own"], tuple(_stamp(f) for f in files))
        if key in _cache:
            return dict(_cache[key])
        with _one_at_a_time:
            if key in _cache:
                return dict(_cache[key])
            end = time.monotonic() + (float(seconds) if len(files) == 1 else max(float(seconds), ALL_SECONDS))
            total = {"seconds": 0, "grams": 0.0, "changes": 0}
            colours: dict = {}
            for f in files:
                left = min(float(seconds), end - time.monotonic())
                if left <= 0:
                    return None
                info = _slice_one(f, slicer, profile, Path(folder), left)
                if info is None:
                    return None
                total["seconds"] += info["seconds"]
                total["grams"] += info["grams"]
                total["changes"] = None if info["changes"] is None or total["changes"] is None else total["changes"] + info["changes"]
                for fl in info["filaments"]:
                    if fl["grams"] > 0:
                        colours[fl["slot"]] = colours.get(fl["slot"], 0.0) + fl["grams"]
            got = {"slicer": slicer["name"], "printer": profile["printer"], "other": profile["other"], "own": profile["own"],
                   "files": [f.name for f in files], "seconds": total["seconds"], "grams": round(total["grams"], 2),
                   "colours": [{"slot": s, "grams": round(g, 2)} for s, g in sorted(colours.items())],
                   "changes": total["changes"]}
            got["say"] = slice_words(got)
            _cache[key] = got
            while len(_cache) > 40:
                _cache.pop(next(iter(_cache)))
            return dict(got)
    except Exception:                                         # this must never break the page
        return None


def _time(seconds) -> str:
    m = max(1, int(round(seconds / 60.0)))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60} min"


def _grams(g) -> str:
    return f"{int(g * 10 + 0.5) / 10:.1f} g" if g < 9.95 else f"{int(g + 0.5)} g"


def slice_words(got: dict) -> str:
    """The slicer's figures in plain words, saying which printer they were worked out for."""
    name, cols = got["slicer"], got["colours"]
    rough = "roughly " if got["other"] else ""
    text = f"{name} says: {rough}{_time(got['seconds'])} to print, {_grams(got['grams'])} of filament"
    if len(cols) > 1:
        text += " (" + ", ".join(f"{_grams(c['grams'])} filament {c['slot']}" for c in cols) + ")"
    if got["changes"]:
        text += f", {got['changes']} colour change{'' if got['changes'] == 1 else 's'}"
    text += "."
    if len(got["files"]) > 1:
        text += f" That is all {len(got['files'])} plates added up."
    how = "with 0.2 mm layers, in PLA"
    if got["own"]:
        text += (f" {name} has no settings for your {got['own']}, so this was worked out for a {got['printer']} ({how}). "
                 "Your printer will take a different time")
        text += ", most of all on colour changes, which it does its own way." if len(cols) > 1 else "."
        text += " Your printer's own slicer gives the real figure."
    elif got["other"]:
        text += (f" It was worked out for a {got['printer']}, the nearest printer {name} knows to your bed size ({how}), "
                 "so your printer will differ.")
    else:
        text += f" Worked out for a {got['printer']} ({how}). On another printer it will differ."
    if len(cols) > 1:
        text += " The grams count the plastic used up when the colour is swapped."
    return text
