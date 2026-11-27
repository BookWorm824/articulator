"""Articulator - writing 3MF files that Bambu Studio opens with each body already on its own filament.

The layout is the one Bambu Studio itself writes (checked against version 2.08): the plate in
3D/3dmodel.model, each object's bodies in their own file under 3D/Objects, and
Metadata/model_settings.config saying which filament ("extruder") each body uses.
The file does not claim to be a Bambu Studio project: Bambu Studio crashes on a file that
makes that claim without carrying a whole project's settings, and reads the bodies and their
filament numbers perfectly well from one that doesn't. Nothing here needs Bambu Studio to be
installed.
"""
from __future__ import annotations

import io
import uuid
import zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

APP = "Articulator"
CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
HEAD = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="' + CORE + '" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p">\n')
TYPES = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
         ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
         ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
         ' <Default Extension="png" ContentType="image/png"/>\n</Types>\n')
REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"


def _mesh_xml(verts, faces) -> str:
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    # one format string for the whole list is filled in a single step, many times faster than writing it line by line
    return ("   <mesh>\n    <vertices>\n" + ('     <vertex x="%.5f" y="%.5f" z="%.5f"/>\n' * len(v)) % tuple(v.ravel().tolist())
            + "    </vertices>\n    <triangles>\n" + ('     <triangle v1="%d" v2="%d" v3="%d"/>\n' * len(f)) % tuple(f.ravel().tolist())
            + "    </triangles>\n   </mesh>\n")


def write(path, objects, bed=(256.0, 256.0, 256.0), title="") -> Path:
    """Write one plate. `objects` is a list of {"name": ..., "parts": [{"name", "slot", "verts", "faces"}]}:
    each object is one thing to print, each part one solid body of it, and `slot` (1 to 8) the filament that body uses.
    Positions are in mm with (0, 0) at the middle of the bed and Z = 0 on it."""
    path = Path(path)
    files, settings, items, resources, rels = {}, [], [], [], []
    next_id = 1
    for n, obj in enumerate(objects, 1):
        parts = [p for p in obj["parts"] if len(p["faces"])]
        if not parts:
            continue
        body = [HEAD, ' <resources>\n']
        ids = []
        for p in parts:
            body.append(f'  <object id="{next_id}" p:UUID="{uuid.uuid4()}" type="model">\n{_mesh_xml(p["verts"], p["faces"])}  </object>\n')
            ids.append(next_id)
            next_id += 1
        body.append(" </resources>\n <build/>\n</model>\n")
        target = f"/3D/Objects/object_{n}.model"
        files[target[1:]] = "".join(body)
        rels.append(f' <Relationship Target="{target}" Id="rel-{n}" Type="{REL}"/>\n')
        whole = next_id
        next_id += 1
        comps = "".join(f'    <component p:path="{target}" objectid="{i}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n' for i in ids)
        resources.append(f'  <object id="{whole}" p:UUID="{uuid.uuid4()}" type="model">\n   <components>\n{comps}   </components>\n  </object>\n')
        items.append(f'  <item objectid="{whole}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 {bed[0] / 2:g} {bed[1] / 2:g} 0" printable="1"/>\n')
        first = int(parts[0]["slot"])
        rows = [f'  <object id="{whole}">\n    <metadata key="name" value={quoteattr(str(obj["name"]))}/>\n    <metadata key="extruder" value="{first}"/>\n']
        for i, p in zip(ids, parts):
            rows.append(f'    <part id="{i}" subtype="normal_part">\n      <metadata key="name" value={quoteattr(str(p["name"]))}/>\n'
                        '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
                        f'      <metadata key="extruder" value="{int(p["slot"])}"/>\n    </part>\n')
        rows.append("  </object>\n")
        settings.append("".join(rows))
    model = (HEAD + f' <metadata name="Application">{APP}</metadata>\n'
             f' <metadata name="Title">{quoteattr(str(title))[1:-1]}</metadata>\n <resources>\n' + "".join(resources)
             + f' </resources>\n <build p:UUID="{uuid.uuid4()}">\n' + "".join(items) + " </build>\n</model>\n")
    relationships = '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("[Content_Types].xml", TYPES)
        z.writestr("_rels/.rels", relationships + f' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="{REL}"/>\n</Relationships>\n')
        z.writestr("3D/3dmodel.model", model)
        z.writestr("3D/_rels/3dmodel.model.rels", relationships + "".join(rels) + "</Relationships>\n")
        for name, text in files.items():
            z.writestr(name, text)
        z.writestr("Metadata/model_settings.config", '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n' + "".join(settings) + "</config>\n")
    return path


def read_back(path) -> list:
    """What a 3MF written by write() (or by Bambu Studio) holds: [{"name", "parts": [{"name", "slot", "triangles", "points"}]}].
    Used by the self-tests, and to check what Bambu Studio made of a file."""
    import re
    import xml.etree.ElementTree as ET
    out = []
    with zipfile.ZipFile(path) as z:
        sizes = {}
        for name in z.namelist():
            if name.startswith("3D/") and name.endswith(".model"):
                text = z.read(name).decode("utf-8")
                for found in re.finditer(r'<object id="(\d+)"[^>]*>\s*<mesh>(.*?)</mesh>', text, re.S):
                    sizes[int(found.group(1))] = (found.group(2).count("<triangle "), found.group(2).count("<vertex "))
        for obj in ET.fromstring(z.read("Metadata/model_settings.config")).findall("object"):
            meta = {m.get("key"): m.get("value") for m in obj.findall("metadata")}
            entry = {"name": meta.get("name"), "parts": []}
            for part in obj.findall("part"):
                pm = {m.get("key"): m.get("value") for m in part.findall("metadata")}
                tris, pts = sizes.get(int(part.get("id")), (0, 0))
                entry["parts"].append({"name": pm.get("name"), "slot": int(pm.get("extruder", meta.get("extruder", 1))),
                                       "triangles": tris, "points": pts})
            out.append(entry)
    return out


def bambu_studio():
    """Where Bambu Studio is installed on this computer, or None."""
    for folder in (r"C:\Program Files\Bambu Studio", r"C:\Program Files (x86)\Bambu Studio"):
        exe = Path(folder) / "bambu-studio.exe"
        if exe.exists():
            return exe
    return None


def through_bambu(path, work_folder, seconds=180):
    """Have Bambu Studio itself (without opening its window) read a 3MF and save it again, then report what it kept:
    the same list read_back gives, or None if Bambu Studio isn't installed. Raises RuntimeError if it refuses the file."""
    import json
    import subprocess
    exe = bambu_studio()
    if exe is None:
        return None
    work_folder = Path(work_folder)
    work_folder.mkdir(parents=True, exist_ok=True)
    out = work_folder / "bambu_saved.3mf"
    out.unlink(missing_ok=True)
    (work_folder / "result.json").unlink(missing_ok=True)
    try:
        subprocess.run([str(exe), "--export-3mf", str(out), str(Path(path).resolve())], cwd=str(work_folder), timeout=seconds,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Bambu Studio took too long to read the file.") from None
    result = work_folder / "result.json"
    said = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
    if not out.exists() or said.get("return_code", 1) != 0:
        raise RuntimeError(f"Bambu Studio would not read the file: {said.get('error_string', 'no reason given')}")
    return read_back(out)
