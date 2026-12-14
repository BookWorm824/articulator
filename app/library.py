"""The picture library: every picture from every project in one place, plus the built-in examples.

Pictures still live in each project's own `pictures` folder (so a project carries its pictures with it). The library
only lists them, gives each a friendly name, and copies one into the open project when it is used there.

Nothing here ever changes or renames a picture file. Names you give a picture are kept beside it in `_titles.json`.
"Remove" moves the picture into the folder's `_removed` folder (it can be put back by hand), and is refused while the
project still uses it.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import time
from pathlib import Path

from PIL import Image

from . import project, puzzle

TITLES = "_titles.json"
REMOVED = "_removed"
THUMBS = project.ROOT / "cache" / "thumbs"
THUMB = 280                                  # pixels across: sharp in a tile of about 140 px on a high-density screen
EXAMPLES = {                                 # the built-in examples, with plain names
    "reindeer": "Reindeer", "rocket": "Rocket", "bear": "Bear", "bear_colour": "Bear in colour", "owl": "Owl",
    "parrot_parts": "Parrot in parts", "wordshape_cat": "Cat word shape", "wordshape_silhouette_cat": "Cat outline",
    "tool_tray": "Tools on paper",
}
_SAFE = re.compile(r"[A-Za-z0-9_\- .()]+")


def _titles(pics: Path) -> dict:
    try:
        return json.loads((pics / TITLES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def nice_name(file_name: str) -> str:
    """'chatgpt make an image of a panther hea.png' -> 'Panther hea'; 'my_dog_2.png' -> 'My dog'."""
    s = Path(file_name).stem
    s = re.sub(r"^chatgpt\s+", "", s, flags=re.I)
    s = re.sub(r"^(please\s+)?(make|draw|create)\s+(me\s+)?(an?\s+)?(image|picture|drawing)?\s*(of\s+)?(an?\s+|the\s+)?", "", s, flags=re.I)
    s = re.sub(r"_\d+$", "", s).replace("_", " ").strip()
    return (s[:1].upper() + s[1:]) if s else "Picture"


def _source(file_name: str) -> str:
    n = file_name.lower()
    if n.startswith("chatgpt"):
        return "chatgpt"
    if n.startswith("my drawing"):
        return "drawn"
    return "mine"


def _project_pictures():
    """(project name, pictures folder) for every project that has pictures."""
    if not project.PROJECTS.exists():
        return
    for p in sorted(project.PROJECTS.iterdir()):
        pics = p / "pictures"
        if p.is_dir() and pics.is_dir():
            yield p.name, pics


def entries(current: str | None = None) -> list[dict]:
    """Every picture: id ('project/file.png' or 'sample:name'), title, source, project, when (seconds), here."""
    out = []
    for name, pics in _project_pictures():
        titles = _titles(pics)
        for f in pics.iterdir():
            if not f.is_file() or f.suffix.lower() not in puzzle.PICTURE_ENDINGS or f.name.startswith("_"):
                continue
            try:
                when = f.stat().st_mtime
            except OSError:
                continue
            out.append({"id": f"{name}/{f.name}", "file": f.name, "title": titles.get(f.name) or nice_name(f.name),
                        "source": _source(f.name), "project": name, "when": when, "here": name == current,
                        "drawing": f.with_suffix(".svg").exists()})
    out.sort(key=lambda e: -e["when"])
    for key, title in EXAMPLES.items():
        if (puzzle.SAMPLES / f"{key}.png").exists():
            out.append({"id": f"sample:{key}", "file": f"sample:{key}", "title": title, "source": "example",
                        "project": "", "when": 0, "here": True, "drawing": (puzzle.SAMPLES / f"{key}.svg").exists()})
    return out


def path_of(pid: str) -> Path | None:
    """The file behind a library id, or None if there isn't one (ids from the page are checked, never trusted)."""
    pid = str(pid or "")
    if pid.startswith("sample:"):
        return puzzle.picture_path(pid, None)
    if pid.count("/") != 1:
        return None
    proj, file = pid.split("/")
    if not _SAFE.fullmatch(proj) or not _SAFE.fullmatch(file) or proj.startswith(".") or file.startswith((".", "_")):
        return None
    p = project.PROJECTS / proj / "pictures" / file
    return p if p.suffix.lower() in puzzle.PICTURE_ENDINGS and p.is_file() else None


def thumb(pid: str) -> bytes | None:
    """A small JPEG of the picture (made once, then kept in the cache)."""
    src = path_of(pid)
    if src is None:
        return None
    st = src.stat()
    key = hashlib.sha1(f"{src}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:20]
    cached = THUMBS / f"{key}.jpg"
    if cached.exists():
        return cached.read_bytes()
    with Image.open(src) as im:
        im.thumbnail((THUMB, THUMB), Image.LANCZOS)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            back = Image.new("RGB", im.size, (255, 255, 255))
            back.paste(im, mask=im.split()[-1])
            im = back
        else:
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=84)
    data = buf.getvalue()
    try:
        THUMBS.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
    except OSError:
        pass
    return data


def use(pid: str, folder: Path) -> str:
    """Make a library picture usable in the open project: the name to put in the recipe.
    An example is used as it is; a picture from another project is copied in (with its drawing, if it has one)."""
    pid = str(pid or "")
    src = path_of(pid)
    if src is None:
        raise ValueError("I couldn't find that picture.")
    if pid.startswith("sample:"):
        return pid
    pics = Path(folder) / "pictures"
    if src.parent.resolve() == pics.resolve():
        return src.name
    pics.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    for f in pics.glob("*" + src.suffix):                    # already copied in once: use that one
        if f.is_file() and f.stat().st_size == len(data) and f.read_bytes() == data:
            return f.name
    name, n = src.name, 2
    while (pics / name).exists() or (pics / Path(name).with_suffix(".svg").name).exists():
        name, n = f"{src.stem}_{n}{src.suffix}", n + 1
    shutil.copy2(src, pics / name)
    svg = src.with_suffix(".svg")
    if svg.exists():
        shutil.copy2(svg, pics / Path(name).with_suffix(".svg").name)
    title = _titles(src.parent).get(src.name)
    if title:
        rename(f"{Path(folder).name}/{name}", title)
    return name


def rename(pid: str, title: str) -> str:
    """Give a picture a friendlier name in the library (the file itself keeps its name)."""
    src = path_of(pid)
    if src is None or str(pid).startswith("sample:"):
        raise ValueError("That picture can't be renamed.")
    title = re.sub(r"\s+", " ", str(title or "")).strip()[:60]
    titles = _titles(src.parent)
    if title:
        titles[src.name] = title
    else:
        titles.pop(src.name, None)
    (src.parent / TITLES).write_text(json.dumps(titles, indent=1, ensure_ascii=False), encoding="utf-8")
    return title or nice_name(src.name)


def in_use(pid: str) -> bool:
    """Whether the picture's own project uses it in its recipe."""
    src = path_of(pid)
    if src is None or str(pid).startswith("sample:"):
        return False
    folder = src.parent.parent
    for f in folder.glob("*.yaml"):
        try:
            if src.name in f.read_text(encoding="utf-8", errors="ignore"):
                return True
        except OSError:
            continue
    return False


def remove(pid: str) -> None:
    """Take a picture out of the library: it is moved into the folder's _removed folder, never deleted."""
    src = path_of(pid)
    if src is None or str(pid).startswith("sample:"):
        raise ValueError("The examples can't be removed.")
    if in_use(pid):
        raise ValueError(f"The project “{src.parent.parent.name.replace('_', ' ')}” still uses this picture, so I've kept it.")
    away = src.parent / REMOVED
    away.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for f in (src, src.with_suffix(".svg")):
        if f.exists():
            shutil.move(str(f), str(away / f"{f.stem} ({stamp}){f.suffix}"))


# ------------------------------------------------------------------------------------------------------ the model library
# Every 3D model in one place: models you added to any project, the finished (repaired) model of every 3D project, and
# the built-in samples. Ids: 'upload:project/name.stl', 'project:project/name_repaired.stl' (the same value the tools use),
# 'sample:key'. Nothing is renamed or deleted: names live in projects/_model_titles.json and a removed model is moved into
# its folder's _removed folder (only models you added, and never while their project uses them).

MODEL_TITLES = "_model_titles.json"
MODEL_THUMBS = project.ROOT / "cache" / "model_thumbs"


def _model_titles() -> dict:
    try:
        return json.loads((project.PROJECTS / MODEL_TITLES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def model_entries(current: str | None = None) -> list[dict]:
    """Every model: id, title, source ('mine', 'finished', 'sample'), project, when, here."""
    from . import models
    titles = _model_titles()
    out = []
    if project.PROJECTS.exists():
        for p in sorted(project.PROJECTS.iterdir()):
            if not p.is_dir():
                continue
            mine = p / "models"
            if mine.is_dir():
                for f in mine.glob("*.stl"):
                    pid = f"upload:{p.name}/{f.name}"
                    out.append({"id": pid, "file": f"file:{f.name}", "title": titles.get(pid) or nice_name(f.name),
                                "source": "mine", "project": p.name, "when": f.stat().st_mtime, "here": p.name == current})
            for f in p.glob("*_repaired.stl"):
                pid = f"project:{p.name}/{f.name}"
                stem = f.name[:-len("_repaired.stl")]
                out.append({"id": pid, "file": pid, "title": titles.get(pid) or nice_name(stem + ".stl"), "source": "finished",
                            "project": p.name, "when": f.stat().st_mtime, "here": p.name == current})
    out.sort(key=lambda e: -e["when"])
    for key, words in models.SAMPLES.items():
        out.append({"id": f"sample:{key}", "file": f"sample:{key}", "title": models.title_of(f"sample:{key}").capitalize(),
                    "about": words.replace("Sample: ", ""), "source": "sample", "project": "", "when": 0, "here": True})
    return out


def model_path_of(mid: str) -> Path | None:
    """The file behind a model id (checked, never trusted); None for samples and anything unknown."""
    from . import models
    mid = str(mid or "")
    if mid.startswith("project:"):
        return models.model_path(mid)
    if mid.startswith("upload:") and mid.count("/") == 1:
        proj, name = mid[7:].split("/")
        if not _SAFE.fullmatch(proj) or proj.startswith(".") or not _SAFE.fullmatch(name) or name.startswith((".", "_")):
            return None
        p = project.PROJECTS / proj / "models" / name
        return p if p.suffix.lower() == ".stl" and p.is_file() else None
    return None


def model_thumb(mid: str) -> bytes | None:
    """A small picture of a model (drawn once with Articulator's own renderer, then kept)."""
    from . import makers, models
    mid = str(mid or "")
    src = model_path_of(mid)
    if src is None and not (mid.startswith("sample:") and mid[7:] in models.SAMPLES):
        return None
    stamp = f"{src}|{src.stat().st_mtime_ns}" if src else f"{mid}|{models._sample_key()}"
    cached = MODEL_THUMBS / (hashlib.sha1(stamp.encode()).hexdigest()[:20] + ".png")
    if cached.exists():
        return cached.read_bytes()
    if src is not None:
        from . import repair
        verts, faces = repair.load_any(src)
        solid = repair.to_manifold(verts, faces)
    else:
        solid = models.load(mid)
    b = solid.bounding_box()
    solid = solid.translate((-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]))
    data = makers.picture_of([(1, solid, "model")], ["#d9c6b0"], view=0.75, width=280, height=280)
    try:
        MODEL_THUMBS.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
    except OSError:
        pass
    return data


def use_model(mid: str, folder: Path) -> str:
    """The value a tool should use for a library model: samples and finished models as they are; a model added to
    another project is copied into this one's models folder (once)."""
    mid = str(mid or "")
    if mid.startswith("sample:"):
        from . import models
        if mid[7:] not in models.SAMPLES:
            raise ValueError("I don't have that sample.")
        return mid
    src = model_path_of(mid)
    if src is None:
        raise ValueError("I couldn't find that model.")
    if mid.startswith("project:"):
        return mid
    mine = Path(folder) / "models"
    if src.parent.resolve() == mine.resolve():
        return f"file:{src.name}"
    mine.mkdir(parents=True, exist_ok=True)
    size = src.stat().st_size
    for f in mine.glob("*.stl"):
        if f.stat().st_size == size and f.read_bytes() == src.read_bytes():
            return f"file:{f.name}"
    name, n = src.name, 2
    while (mine / name).exists():
        name, n = f"{src.stem}_{n}{src.suffix}", n + 1
    shutil.copy2(src, mine / name)
    title = _model_titles().get(mid)
    if title:
        rename_model(f"upload:{Path(folder).name}/{name}", title)
    return f"file:{name}"


def rename_model(mid: str, title: str) -> str:
    if model_path_of(mid) is None:
        raise ValueError("That model can't be renamed.")
    title = re.sub(r"\s+", " ", str(title or "")).strip()[:60]
    titles = _model_titles()
    if title:
        titles[mid] = title
    else:
        titles.pop(mid, None)
    project.PROJECTS.mkdir(parents=True, exist_ok=True)
    (project.PROJECTS / MODEL_TITLES).write_text(json.dumps(titles, indent=1, ensure_ascii=False), encoding="utf-8")
    src = model_path_of(mid)
    return title or nice_name(src.name.replace("_repaired", ""))


def remove_model(mid: str) -> None:
    """Take a model you added out of the library: moved into the models folder's _removed folder, never deleted."""
    mid = str(mid or "")
    src = model_path_of(mid)
    if src is None or not mid.startswith("upload:"):
        raise ValueError("Only models you added can be removed. A finished model goes when its project is deleted.")
    folder = src.parent.parent
    for f in folder.glob("*.yaml"):
        try:
            if f"file:{src.name}" in f.read_text(encoding="utf-8", errors="ignore"):
                raise ValueError(f"The project “{folder.name.replace('_', ' ')}” still uses this model, so I've kept it.")
        except OSError:
            continue
    away = src.parent / REMOVED
    away.mkdir(exist_ok=True)
    shutil.move(str(src), str(away / f"{src.stem} ({time.strftime('%Y%m%d-%H%M%S')}){src.suffix}"))
