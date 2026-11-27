"""Articulator - code-built hinged parts.

So far there is one: the test door, a small door in a frame, joined by a print-in-place
knuckle hinge and printed lying flat. It is built entirely from CAD code (no sculpted model),
saved as STEP and STL, checked, and given its own print settings card.
"""
from __future__ import annotations

import time

import numpy as np

from . import cad, calibrate, checks, joints, repair

PIN_SPAN_MM = 15.0           # a pin bridging further than this inside a knuckle is likely to sag


def _turned(solid, axis_x, axis_z, degrees):
    """A mesh solid turned about the hinge pin (a line along Y through x = axis_x, z = axis_z), opening upwards."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])       # +x swings up towards +z
    pivot = np.array([axis_x, 0.0, axis_z])
    move = pivot - rot @ pivot
    return solid.transform(np.hstack([rot, move.reshape(3, 1)]))


def swing_test(frame, door, axis_x, axis_z, stop):
    """Open the door step by step and see where, if anywhere, it runs into the frame.
    Returns (the first angle at which it jams or None, True if something stops it just past the limit)."""
    jam = None
    for angle in list(range(10, int(stop), 10)) + [stop - 1.0]:
        if (frame ^ _turned(door, axis_x, axis_z, angle)).volume() > 0.01:
            jam = angle
            break
    stopped = (frame ^ _turned(door, axis_x, axis_z, stop + 8.0)).volume() > 0.05
    return jam, stopped


def door_checks(result, resolved, frame, door) -> list:
    d = result["dims"]
    bed = resolved["printer"]["bed"]
    out = []
    item = checks._item
    sealed = repair.manifold_ok(frame) and repair.manifold_ok(door)
    out.append(item("pass" if sealed else "warn", "Sealed solid",
                    "The frame and the door are both sealed solids." if sealed else
                    "The frame or the door did not come out as a sealed solid. Tell Claude: this is a fault in the tool."))
    free = (frame ^ door).volume() < 1e-6
    air = frame.min_gap(door, 2.0)
    out.append(item("pass" if free and air > 0.05 else "warn", "Door is separate from the frame",
                    f"The door and frame never touch as printed. The tightest place is the pin in its hole: {air:.2f} mm of air all round."
                    if free and air > 0.05 else "The door touches the frame somewhere as printed, so they would fuse."))
    jam, stopped = result["swing"]
    if jam is None and stopped:
        out.append(item("pass", "Door opens and stops", f"Opened step by step in the computer, the door swings freely to {d['stop']:g} degrees "
                                                         "and is stopped by the frame just past that, so it can't bend its own hinge."))
    elif jam is not None:
        out.append(item("warn", "Door opens and stops", f"The door runs into the frame at about {jam:g} degrees, before its {d['stop']:g} degree limit."))
    else:
        out.append(item("warn", "Door opens and stops", f"Nothing stops the door past {d['stop']:g} degrees, so it could be bent back until the hinge snaps."))
    warned = [n[len("Warning: "):] if n.startswith("Warning: ") else n for n in d["notes"]]
    if warned:
        out.append(item("warn", "Hinge size", f"{checks._plural(len(warned), 'thing')} to know about this hinge.", warned))
    else:
        out.append(item("pass", "Hinge size", f"A {d['barrel_d']:g} mm barrel with {d['knuckles']} knuckles and a {d['pin_d']:.1f} mm pin: "
                                              "inside the usual range for a small door."))
    span = d["knuckle_len"]
    if span > PIN_SPAN_MM:
        out.append(item("warn", "Overhangs at the hinge", f"Inside each of the door's knuckles the pin crosses {span:.0f} mm of thin air with nothing under it "
                                                           f"(more than {PIN_SPAN_MM:g} mm). It may sag and fuse to the knuckle. More knuckles make each crossing shorter."))
    else:
        out.append(item("pass", "Overhangs at the hinge", f"The pin crosses {span:.0f} mm of air inside each door knuckle, which a printer bridges cleanly "
                                                           f"(the limit used is {PIN_SPAN_MM:g} mm). The pin's underside still prints over a thin gap; "
                                                           "that is normal for a print-in-place hinge."))
    pts = np.vstack([repair.from_manifold(frame)[0], repair.from_manifold(door)[0]])
    fit = checks.fits_cylinder(pts)
    cyl = f"the small-parts cylinder ({checks.SMALL_ACROSS:g} mm across, {checks.SMALL_DEEP:g} mm deep)"
    note = "This is a size check only, not a safety test or a certification."
    alone = checks.fits_cylinder(repair.from_manifold(door)[0])["fits"]
    if fit["fits"]:
        out.append(item("warn", "Small parts (choking hazard for under-3s)", f"The whole print would fit completely inside {cyl}, the size used to judge "
                                                                             f"choking hazards for children under 3. Not for under-3s as it is. {note}"))
    elif alone:
        out.append(item("warn", "Small parts (choking hazard for under-3s)", f"The print does not fit inside {cyl}, but the door on its own would if the hinge ever broke. {note}"))
    else:
        out.append(item("pass", "Small parts (choking hazard for under-3s)", f"The print does not fit inside {cyl}. {note}"))
    size = result["after"]["size"]
    too_big = any(size[k] > bed[k] + 1e-6 for k in range(3))
    out.append(item("warn" if too_big else "pass", "Fits the printer",
                    (f"At {' x '.join(f'{x:g}' for x in size)} mm it is too big for the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer." if too_big
                     else f"It fits inside the {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm printer.")))
    return out


def card_text(project, result, resolved, calibrated: bool) -> str:
    d = result["dims"]
    printer = resolved["printer"]
    warns, _ = checks.summary(result["checklist"])
    source = "your printer's number, from the test strip" if calibrated else "the book number - the hinge test strip arrives in the next phase"
    gap = (f"{d['tight']:g} mm near each knuckle's ends and {d['relief']:g} mm through the middle" if d["two_stage"]
           else f"{d['clearance']:g} mm")
    return "\n".join([
        f"PRINT SETTINGS CARD - {project}", f"Made: {time.strftime('%Y-%m-%d %H:%M')}", "",
        "What to print",
        f"  {result['outputs']['print'].name}   (one print: a frame and a door, already hinged together)", "",
        "Slicer settings",
        "  Layer height    0.2 mm or finer.",
        "  Orientation     Lying flat, as the file loads. Do not stand it up: the hinge is designed to print on its side.",
        "  Supports        None at all. Supports inside the hinge would lock it solid.",
        "                  If your slicer adds them by itself, put a support blocker along the whole hinge.",
        f"  Plastic         {printer['material']} (from the recipe).",
        f"  Nozzle          {printer['nozzle']:g} mm (from the recipe).",
        f"  Hinge air gap   {gap} ({source}).",
        f"  Hole allowance  +{d['bore_comp']:g} mm on the hole's diameter, because a hole printed on its side comes out squashed.", "",
        "The first time you open it",
        "  Let it cool fully. Hold the frame flat and lift the door's free edge gently.",
        "  Work it a little way back and forth before opening it wide. It stops at "
        f"{d['stop']:g} degrees: do not push past that.", "",
        "If the hinge comes out fused",
        "  Lower the flow (extrusion multiplier) by 2 to 5 percent and print again.",
        "  If it still fuses, give the hinge a bigger air gap in Articulator.", "",
        f"Checks: {checks._plural(warns, 'warning')}." + (" Read them in the checks file next to this card before printing." if warns else " Nothing flagged."),
        ""])


def hinge_args(settings, resolved) -> dict:
    """A recipe's hinge settings turned into the numbers the knuckle hinge is built with, for this printer and plastic."""
    from mechanisms import knuckle_hinge as kh
    hinge = dict(settings)
    if hinge.get("clearance") is None:
        hinge.pop("clearance", None)
        if settings["barrel_d"] > kh.SMALL_BARREL:
            hinge["clearance"] = resolved["calibration"]["hinge"]   # the printer's own number, or the book one
    tight = hinge.pop("tight", None)
    if tight is not None:
        hinge["bearing_clearance"] = tight
    if resolved["printer"]["material"] == "PETG":           # PETG needs 0.08 mm more air, here as everywhere
        if "clearance" in hinge:
            hinge["clearance"] += calibrate.PETG_EXTRA
        hinge["bearing_clearance"] = hinge.get("bearing_clearance", kh.DEFAULTS["bearing_clearance"]) + calibrate.PETG_EXTRA
        hinge["small_clearance"] = kh.DEFAULTS["small_clearance"] + calibrate.PETG_EXTRA
    return hinge


def build(resolved, part, folder, progress=lambda m: None, write_files=True) -> dict:
    """Build one test door. Returns a result the page and the command line understand."""
    from mechanisms import knuckle_hinge as kh
    hinge = hinge_args(part["hinge"], resolved)
    progress("Building the hinge and the door…")
    frame_cad, door_cad, dims = kh.test_door(width=part["size"][0], height=part["size"][1], thickness=part["thickness"],
                                              frame=part["frame"], **hinge)
    progress("Turning it into a printable mesh…")
    frame, door = cad.to_manifold(frame_cad), cad.to_manifold(door_cad)
    # in the 3D view the panel sits in the middle of the bed
    ox, oy = dims["origin"][0] + dims["size"][0] / 2, dims["origin"][1] + dims["size"][1] / 2
    frame_v, door_v = frame.translate((-ox, -oy, 0.0)), door.translate((-ox, -oy, 0.0))
    progress("Opening the door in the computer to check it swings…")
    result = {"kind": "door", "part": part, "dims": dims, "notes": list(dims["notes"]),
              "swing": swing_test(frame_v, door_v, -ox, dims["axis_z"], dims["stop"]),
              "axis": {"x": round(-ox, 3), "z": round(dims["axis_z"], 3)}}
    v, f, owner = joints.merged([frame_v, door_v])
    result["jointed"] = {"verts": v, "faces": f, "owner": owner, "pieces": 2}
    result["after"] = {"size": [round(float(x), 1) for x in dims["size"]], "watertight": True,
                       "volume_cm3": round((frame.volume() + door.volume()) / 1000, 1), "triangles": int(len(f))}
    progress("Running the checks…")
    result["checklist"] = door_checks(result, resolved, frame_v, door_v)
    result["outputs"] = {"print": None, "step": None, "card": None, "checks_file": None, "folder": folder / "output"}
    if write_files:
        progress("Saving the door…")
        out = folder / "output"
        out.mkdir(parents=True, exist_ok=True)
        step, stl, _ = cad.save(cad.join(frame_cad, door_cad), out / part["id"])
        mine = calibrate.saved().get("hinge")
        calibrated = mine is not None and abs(mine - dims["clearance"]) < 1e-9
        result["outputs"].update(print=stl, step=step, checks_file=out / f"{part['id']}_checks.txt",
                                 card=out / f"{part['id']}_print_settings.txt")
        result["outputs"]["checks_file"].write_text(checks.checks_text(resolved["project"], result["checklist"]), encoding="utf-8")
        result["outputs"]["card"].write_text(card_text(resolved["project"], result, resolved, calibrated), encoding="utf-8")
    return result
