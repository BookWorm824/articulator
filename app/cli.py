"""Articulator - command line.

    articulator build horse_stable.yaml            build everything in the recipe
    articulator build horse_stable.yaml --part horse
    articulator check horse_stable.yaml            only check the recipe for mistakes
    articulator calibrate                          show the gaps your printer is using
    articulator calibrate ball                     make the ball-joint test strip
    articulator calibrate ball 0.30                save the number that moved best
    articulator calibrate ball 0.30 --petg         ...if the strip was printed in PETG
    articulator calibrate ball --book              go back to the book number

Uses exactly the same build road as the 3D page.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import calibrate, project, recipe, repair


def _find_recipe(text: str) -> Path:
    p = Path(text)
    if p.exists():
        return p
    stem = p.stem if p.suffix else p.name
    q = project.recipe_path(stem)
    return q if q.exists() else p


def _say(msg):
    print("  " + msg.replace("…", "..."), flush=True)


def cmd_check(args):
    path = _find_recipe(args.recipe)
    resolved, problems = recipe.read(path)
    for line in recipe.explain(problems):
        print(line)
    if resolved is None or recipe.has_errors(problems):
        print("\nThe recipe needs fixing before it can be built.")
        return 1
    print(f"The recipe is fine: {len(resolved['parts'])} part(s) ready to build.")
    return 0


def cmd_build(args):
    path = _find_recipe(args.recipe)
    print(f"Building {path.name}")
    t0 = time.time()
    try:
        out = project.build(path, progress=_say, only_part=args.part)
    except project.BuildStopped as e:
        for line in recipe.explain(e.problems):
            print(line)
        print("\nNothing was built. Fix the recipe and run the command again.")
        return 1
    except repair.RepairFailed as e:
        print(f"\nProblem - {e}")
        return 1
    for line in recipe.explain(out["problems"]):
        print(line)
    print()
    for pid, r in out["parts"].items():
        if r.get("kind") == "part":
            print(f"Part '{pid}': {r['title'].lower()}, {' x '.join(f'{x:g}' for x in r['after']['size'])} mm over all")
            print(f"  {r['facts']}")
            for note in r["notes"]:
                print(f"      {note}")
            warns = [c for c in r["checklist"] if c["level"] == "warn"]
            print(f"  Checks: {len(warns)} warning{'' if len(warns) == 1 else 's'}, {len(r['checklist']) - len(warns)} passed.")
            for c in warns:
                print(f"      Warning - {c['title']}: {c['text']}")
                for detail in c["details"]:
                    print(f"          {detail}")
            if r["outputs"]["print"]:
                for q in r["parts"]:
                    print(f"  {q['qty']} x {q['name']}: {q['file']}")
                print(f"  Print this: {r['outputs']['print']}")
                if r["outputs"]["parts_list"]:
                    print(f"  Parts list and how to put it together: {r['outputs']['parts_list']}")
                print(f"  Print settings card: {r['outputs']['card']}")
            continue
        if r.get("kind") == "door":
            d = r["dims"]
            print(f"Part '{pid}': a test door {d['door_w']:g} x {d['door_h']:g} mm in a frame, {' x '.join(f'{x:g}' for x in r['after']['size'])} mm over all")
            print(f"  Hinge: {d['knuckles']} knuckles on a {d['barrel_d']:g} mm barrel, {d['pin_d']:.2f} mm pin in a {d['bore_d']:.2f} mm hole, opens to {d['stop']:g} degrees")
            warns = [c for c in r["checklist"] if c["level"] == "warn"]
            print(f"  Checks: {len(warns)} warning{'' if len(warns) == 1 else 's'}, {len(r['checklist']) - len(warns)} passed.")
            for c in warns:
                print(f"      Warning - {c['title']}: {c['text']}")
                for detail in c["details"]:
                    print(f"          {detail}")
            if r["outputs"]["print"]:
                print(f"  Print this: {r['outputs']['print']}")
                print(f"  The same door as exact CAD: {r['outputs']['step']}")
                print(f"  Print settings card: {r['outputs']['card']}")
            continue
        a = r["after"]
        size = " x ".join(f"{x:g}" for x in a["size"])
        print(f"Part '{pid}': {a['triangles']:,} triangles, sealed solid: {'yes' if a['watertight'] else 'NO'}, {size} mm")
        if r["thin_spots"]:
            print(f"  Warning - {r['thin_spots']} thin-walled area(s).")
        if r["fused_spots"] or r["touch_spots"]:
            print(f"  Warning - {r['fused_spots'] + r['touch_spots']} fused or touching area(s).")
        print(f"  Saved  {r['saved_stl']}")
        print(f"  Report {r['saved_report']}")
        warns = [c for c in r.get("checklist", []) if c["level"] == "warn"]
        print(f"  Checks: {len(warns)} warning{'' if len(warns) == 1 else 's'}, {len(r.get('checklist', [])) - len(warns)} passed.")
        for c in warns:
            print(f"      Warning - {c['title']}: {c['text']}")
            for d in c["details"]:
                print(f"          {d}")
        if r["outputs"].get("card"):
            print(f"  Print settings card: {r['outputs']['card']}")
        plan = r.get("one_piece")
        if plan:
            for piece in plan["pieces"]:
                print(f"  How it prints: {piece['line']}")
        c = r.get("colors")
        if c and c["error"]:
            print(f"  Colours: printing in one colour - {c['error']}")
        elif c:
            print(f"  Colours: {len(c['slots'])} filament{'' if len(c['slots']) == 1 else 's'} - "
                  + ", ".join(f"{s_['n']} {s_['color']} ({s_['cover']:g}% of the surface)" for s_ in c["slots"]))
            if r["outputs"].get("colors"):
                print(f"  For Bambu Studio, every colour on its own filament: {r['outputs']['colors']['file']}")
                print(f"  The same bodies as separate STL files: {r['outputs']['colors']['folder']}")
        sp = r.get("spine")
        if sp:
            print(f"  Automatic joints: asked for {sp['asked']} along the body ({sp['along']}, {sp['length']:g} mm long), placed {sp['placed']}.")
            for note in sp["notes"]:
                print(f"      {note}")
        for j in r["joints"]:
            name = f"Automatic joint {j['number']}" if j.get("auto") else f"Joint '{j['id']}'"
            if j["ok"]:
                kind = "snaps together" if j.get("snap") else "printed in place"
                print(f"  {name}: {j['ball_d']:g} mm ball, {kind}, {j['clearance']:g} mm air gap, wall {j['wall']:g} mm")
            else:
                print(f"  {name}: NOT BUILT")
            for note in j["notes"]:
                print(f"      {note}")
        if r["outputs"]["parts"]:
            print(f"  Print these {len(r['outputs']['parts'])} parts: {r['outputs']['parts'][0].parent}")
            if r["outputs"]["fits_one_plate"]:
                print(f"  Or all of them on one plate: {r['outputs']['all_parts']}")
            print(f"  Parts list and how to put it together: {r['outputs']['parts_list']}")
            print(f"  CAD parts (STEP + STL) and joint samples are in {r['outputs']['folder']}")
        if r["outputs"]["flexi"]:
            print(f"  Print this: {r['outputs']['flexi']}")
            print(f"  CAD parts (STEP + STL) and joint samples are in {r['outputs']['folder']}")
    kit, plate = out.get("kit"), out.get("plate")
    if kit:
        print(f"\n{kit['title']} kit: {kit['facts']}")
        plan = kit.get("one_piece")
        if plan:
            print(f"  One piece unless there's a reason: printed now as {plan['now']} pieces; by this rule it would be {plan['planned']}.")
        for c in kit["checklist"]:
            print(f"  {'Warning' if c['level'] == 'warn' else 'Passed'} - {c['title']}: {c['text']}")
            for detail in c["details"]:
                print(f"      {detail}")
        if kit["assembly"]:
            print(f"  How to put it together: {kit['assembly']}")
    if plate and plate.get("plates"):
        plates = plate["plates"]
        print(f"\nThe whole project: {len(plates)} plate{'' if len(plates) == 1 else 's'}, about {project.hours_words(plate['minutes'])} of printing (a rough guess).")
        for n, pl in enumerate(plates, 1):
            what = ", ".join(pid + (f" x {q}" if q > 1 else "") for pid, q in pl["parts"].items())
            print(f"  Plate {n}, about {project.hours_words(pl['minutes'])}: {what}" + ("  (TOO BIG FOR THE PRINTER)" if pl["too_big"] else ""))
            if pl["file"]:
                print(f"      {pl['file']}")
            if pl.get("file3mf") and len(pl.get("slots") or []) > 1:
                print(f"      {pl['file3mf']}   (for a multi-colour printer: filaments {', '.join(str(n) for n in pl['slots'])})")
        if plate.get("list"):
            print(f"  Parts list: {plate['list']}")
    if out.get("solo") and out["solo"].get("file"):
        print(f"\nFor a multi-colour printer, each colour on its own filament ({', '.join(str(n) for n in out['solo']['slots'])}): {out['solo']['file']}")
    print(f"\nDone in {time.time() - t0:.0f} seconds.")
    return 0


def _show_calibration():
    print("The air gaps your printer is using (mm per side, for PLA):")
    for k in calibrate.status():
        where = "your number, from the test strip" if k["calibrated"] else "book number - not calibrated yet"
        strip = "" if k["has_strip"] else "   (test strip arrives in a later phase)"
        print(f"  {k['kind']:6}{k['value']:>6g}   {k['words']}: {where}{strip}")
    print("\nTo calibrate ball joints:  articulator calibrate ball")


def cmd_calibrate(args):
    kind = args.kind
    if kind is None:
        _show_calibration()
        return 0
    try:
        if args.book:
            calibrate.check(kind, calibrate.BOOK.get(kind, 0.25))          # complains if the kind is unknown
            calibrate.forget(kind)
            print(f"Back to the book number for {calibrate.WORDS[kind]}: {calibrate.BOOK[kind]:g} mm.")
            return 0
        if args.value is not None:
            done = calibrate.save(kind, args.value, "PETG" if args.petg else "PLA")
            print(f"Saved. New {calibrate.WORDS[kind]} will use an air gap of {done['value']:g} mm in PLA and {done['petg']:g} mm in PETG.")
            print(f"(The book number was {done['book']:g} mm.) Projects you already made keep the gap they were built with")
            print("until you change the 'calibration' lines in their recipe.")
            return 0
        t0 = time.time()
        made = calibrate.make_strip(kind, progress=_say)
    except ValueError as e:
        print(f"Problem - {e}")
        return 1
    size = " x ".join(f"{x:g}" for x in made["size"])
    print(f"\nPrint this: {made['stl']}")
    print(f"  {made['pieces']} pieces in one print, {size} mm. The same strip as exact CAD: {made['step'].name}")
    print(f"  Made in {time.time() - t0:.0f} seconds.\n")
    print(made["how_to"].read_text(encoding="utf-8"))
    print(f"From the command line, the last step is:  articulator calibrate {kind} 0.30   (with your number)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="articulator", description="Build printable articulated toys from a recipe file.")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build everything in a recipe")
    b.add_argument("recipe")
    b.add_argument("--part", help="build only this part id")
    b.set_defaults(func=cmd_build)
    c = sub.add_parser("check", help="check a recipe for mistakes without building")
    c.add_argument("recipe")
    c.set_defaults(func=cmd_check)
    k = sub.add_parser("calibrate", help="make a calibration test strip, or save the number found with it")
    k.add_argument("kind", nargs="?", help="ball (hinge, axle and fit arrive later)")
    k.add_argument("value", nargs="?", help="the number on the joint that moved best, like 0.30")
    k.add_argument("--petg", action="store_true", help="the strip was printed in PETG")
    k.add_argument("--book", action="store_true", help="go back to the book number")
    k.set_defaults(func=cmd_calibrate)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
