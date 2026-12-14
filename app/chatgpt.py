"""Articulator - pictures from ChatGPT, on your ChatGPT plan (not the API).

It goes through the Codex app (OpenAI's own program, already installed and signed in with your ChatGPT account):
Articulator asks Codex to draw a picture and save it, then keeps a copy in the project's pictures folder.

Rules this module keeps:
- It never reads Codex's sign-in file, never copies a token, and never calls ChatGPT's private web addresses.
  Everything goes through the Codex program itself.
- It never prints, logs or stores a token. Codex's own messages are not shown; problems come back as plain sentences.
- It won't run if Codex is signed in with an API key (that costs money), only with a ChatGPT account.
- It counts the pictures made today and this week, so you can pace your plan.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USAGE = ROOT / "chatgpt_usage.json"
TIMEOUT = 420                                   # seconds: a picture usually takes a minute or two
STYLE = ("Simple flat cartoon style for a chunky children's wooden jigsaw puzzle: thick dark outlines, only 4 or 5 flat colours, "
         "no shading, no gradients, no text, one character centred on a plain white background, the whole subject visible, "
         "chunky simple shapes.")
# Each tool that takes a picture wants its own kind: a puzzle wants flat colours and outlines, a lithophane a photo with
# strong light and dark, a cutter a black line drawing. A tool can also carry its own (picture_style in its template).
_PHOTO = ("A clear, sharp photograph-style picture with strong contrast between light and dark areas, the subject large and "
          "filling most of the frame, soft even light, a simple uncluttered background, no text.")
STYLES = {
    "picture_puzzle": STYLE,
    "picture_charm": ("Cute flat cartoon design for a small multicolour 3D-printed keychain charm: a bold dark outline round every part, "
                      "only 3 or 4 flat colours, no shading, no gradients, no tiny details or thin lines, one chunky subject centred on a "
                      "plain white background, no text."),
    "cookie_cutter": ("A simple bold design for a cookie cutter and stamp: one chunky silhouette with a few thick inside lines, drawn in "
                      "thick even black lines on plain white, no colour, no shading, no thin or tiny details, no text."),
    "drawn_cutter": ("A simple drawing in thick, even black lines on plain white: one closed outline with a few bold inside lines, no "
                     "colour, no fill, no shading, no tiny details, no text."),
    "stained_glass": ("A stained glass window design: bold dark lead lines of even thickness dividing the picture into simple shapes, "
                      "each shape one bright flat colour, no shading, no tiny pieces, the whole design inside one simple outline, centred "
                      "on a plain white background, no text."),
    "layered_picture": ("A flat layered paper-cut design: 4 or 5 flat colours as large, simple, overlapping shapes from back to front, "
                        "no outlines, no shading, no gradients, no thin or tiny parts, centred on a plain white background, no text."),
    "lithophane": _PHOTO, "lampshade": _PHOTO, "engrave_prep": _PHOTO,
    "ball_lamp": ("A clear, sharp photograph-style picture with strong contrast between light and dark areas, the subject large and "
                  "centred, a simple dark or plain background, no text. It will glow through a lamp, so light areas should be the subject."),
    # pictures to turn into a 3D model (Tripo or Meshy) for "Make my model move": what the owner's training videos showed
    # works, in our own words. A flexi critter has to lie flat in a straight line; a figure needs its arms clear of its body.
    "flexi_critter": ("A chunky, cute toy seen exactly from the side, orthographic, no perspective. It lies flat on its belly in one "
                      "straight line from nose to tail, chin resting on the ground, legs splayed out flat to both sides the same way. "
                      "One solid piece with no gaps, smooth matte vinyl-toy surfaces, no fur, whiskers, spikes or thin parts. "
                      "Perfectly symmetrical and not turned even a little. Plain white background, soft even light, no text."),
    "mini_flexi": ("A cute chibi figure standing straight, seen exactly from the front, orthographic, no perspective. Big round head, "
                   "short body, arms hanging down with a small gap between each arm and the body, feet slightly apart. Chunky simple "
                   "shapes, one solid piece, no loose hair strands, no thin or floating parts, smooth matte vinyl-toy surfaces. "
                   "Perfectly symmetrical. Plain white background, soft even light, no text."),
"game_piece": ("A chunky, cute toy game piece about 3 cm tall: one character or object standing on its own flat bottom, "
                   "front three-quarter view, simple rounded shapes, big friendly features as shallow shapes, no base or plinth, "
                   "no thin or floating parts, smooth matte vinyl-toy look. One subject, centred, plain white background, soft even "
                   "light, no text."),
    "character_scoop": ("One ice-cream scoop that is a cute character: a round, slightly squashed ball of ice cream with a smiling face "
                   "and simple chunky features (ears, a hat or a nose), sitting on its own flat round bottom, no cone, no bowl. "
                   "Front three-quarter view, soft rounded shapes, matte vinyl-toy look, plain white background, soft even light, no "
                   "text, no thin or floating parts."),
    "sleeve_model": ("One chunky object that is roughly a fat upright cylinder, as wide as it is tall or a little taller, so it can "
                     "be hollowed to hold a drink can: front three-quarter view, standing on a flat round bottom, nothing sticking out "
                     "far, any arms or details pressed close against the body. Matte vinyl-toy look, plain white background, soft "
                     "even light, no text, no thin or floating parts."),
    "hat_model": ("One hat on its own, no head and no person: front three-quarter view, chunky and toylike, softly rounded, open "
                 "underneath with a round rim that would sit on a head, any decoration chunky and joined to it. Matte vinyl-toy "
                 "look, plain white background, soft even light, no text, no thin or floating parts."),
    "cookie_roller": ("A simple drawing in thick, even black lines on plain white, to press into a cookie: one small closed outline "
                      "with a few bold inside lines, no colour, no fill, no shading, no tiny details, no text."),
    "cutter_set": ("One piece of a matching set of cookie cutters, drawn in thick, even black lines on plain white: one closed "
                   "outline with a few bold inside lines, no colour, no fill, no shading, no tiny details, no text."),
    "clicker": ("A cute flat cartoon design for a small chunky keychain button: one subject filling the frame, a bold simple "
                "silhouette with no thin parts, three or four flat colours, thick dark outlines, no shading, centred on a plain "
                "white background, no text."),
    "phone_stand": ("A bold flat cartoon picture for a small upright panel, taller than it is wide: one subject filling the frame, "
                    "big simple shapes, four flat colours at most, thick dark outlines, no shading, no tiny details, plain white "
                    "background, no text."),
    "tool_tray": ("A realistic photo taken from straight above of one plain white sheet of paper lying flat on a darker table, the "
                  "whole sheet showing. A few everyday hand tools lie on the paper, well apart and fully inside it. Soft even "
                  "light, no strong shadows, no text, no logos."),
}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _codex():
    return shutil.which("codex")


# ----------------------------------------------------------------------------
# More than one ChatGPT account (the owner, 4 December 2026: "my sister has 2 accounts, and once she signs in, it won't
# let her change"). The first account is the ChatGPT sign-in Codex already has on this computer; Articulator never signs
# it out (other programs may use it too). Each account added here gets its own Codex folder (CODEX_HOME), where Codex
# itself keeps that account's sign-in: Articulator never opens, reads or copies what is in it. Switching is choosing
# which folder Codex is pointed at, so nobody has to sign out and in again.
# ----------------------------------------------------------------------------
ACCOUNTS_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "Articulator" / "chatgpt_accounts"
ACCOUNTS_FILE = ACCOUNTS_DIR / "accounts.json"
MAIN = "main"
MAIN_NAME = "The ChatGPT account already on this computer"
NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
WHERE = ("In the ChatGPT window press “Change or add an account”, then “Sign in” next to it "
         "(or pick an account that is signed in).")


def _book() -> dict:
    try:
        d = json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8"))
        extra = [a for a in d.get("accounts", []) if isinstance(a, dict) and re.fullmatch(r"acct\d+", str(a.get("id", "")))]
    except (OSError, ValueError, AttributeError):
        d, extra = {}, []
    ids = {a["id"] for a in extra}
    cur = d.get("current", MAIN) if d.get("current", MAIN) in ids | {MAIN} else MAIN
    return {"current": cur, "accounts": [{"id": MAIN, "name": MAIN_NAME}] + [{"id": a["id"], "name": str(a.get("name") or a["id"])[:40]} for a in extra]}


def _save(book: dict) -> None:
    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    ACCOUNTS_FILE.write_text(json.dumps({"current": book["current"], "accounts": [a for a in book["accounts"] if a["id"] != MAIN]},
                                        indent=1), encoding="utf-8")


def _home(acct: str | None) -> Path | None:
    """The Codex folder for an account (None for the one already on this computer)."""
    acct = acct or _book()["current"]
    return None if acct == MAIN else ACCOUNTS_DIR / acct


def accounts() -> dict:
    """{"current": id, "accounts": [{id, name}]}. Says nothing about who is signed in: status(id) does that."""
    return _book()


def add_account(name: str) -> dict:
    """Make room for another ChatGPT account (it then needs signing in once). Returns the new account."""
    name = " ".join(str(name or "").split())[:40] or "Another ChatGPT account"
    book = _book()
    used = {a["id"] for a in book["accounts"]}
    n = 2
    while f"acct{n}" in used:
        n += 1
    acct = {"id": f"acct{n}", "name": name}
    (ACCOUNTS_DIR / acct["id"]).mkdir(parents=True, exist_ok=True)
    book["accounts"].append(acct)
    _save(book)
    return acct


def _known(acct: str) -> dict:
    for a in _book()["accounts"]:
        if a["id"] == acct:
            return a
    raise ValueError("I can't find that ChatGPT account. Close this window and open it again.")


def use_account(acct: str) -> dict:
    """Make pictures with this account from now on."""
    a = _known(acct)
    book = _book()
    book["current"] = a["id"]
    _save(book)
    return a


def rename_account(acct: str, name: str) -> dict:
    a = _known(acct)
    if a["id"] == MAIN:
        raise ValueError("The account already on this computer keeps its name.")
    book = _book()
    for b in book["accounts"]:
        if b["id"] == acct:
            b["name"] = " ".join(str(name or "").split())[:40] or b["name"]
            a = b
    _save(book)
    return a


def remove_account(acct: str) -> None:
    """Sign an added account out of Codex and forget it. The account already on this computer can't be removed here."""
    _known(acct)
    if acct == MAIN:
        raise ValueError("The account already on this computer stays: other programs may use it. Add another account instead.")
    home = ACCOUNTS_DIR / acct
    exe = _codex()
    if exe and home.exists():
        try:                                                  # Codex signs itself out of that folder
            subprocess.run([exe, "logout"], capture_output=True, text=True, timeout=60, env=_env(acct),
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            pass
    shutil.rmtree(home, ignore_errors=True)                   # (a folder Articulator made for this account)
    book = _book()
    book["accounts"] = [a for a in book["accounts"] if a["id"] != acct]
    if book["current"] == acct:
        book["current"] = MAIN
    _save(book)


def sign_in(acct: str) -> str:
    """Open Codex's own sign-in for this account in a window of its own: it opens ChatGPT's sign-in page in the browser,
    where the person signs in themselves. Articulator never sees the password or what Codex keeps afterwards."""
    _known(acct)
    exe = _codex()
    if not exe:
        raise ValueError("I can't find the Codex app on this computer. Install Codex from OpenAI first.")
    home = _home(acct)
    if home is not None:
        home.mkdir(parents=True, exist_ok=True)
    subprocess.Popen([exe, "login"], env=_env(acct), stdin=subprocess.DEVNULL, creationflags=NEW_CONSOLE)
    return ("A small window opened and your browser should show ChatGPT's sign-in page. Sign in there with the account you "
            "want; this list shows ✓ Signed in when it's done. (If the browser didn't open, copy the web address from the small window.)")


def _env(acct: str | None = None):
    """Codex's surroundings, minus any API key, so it can only use a ChatGPT sign-in: the account in use (or `acct`)."""
    env = dict(os.environ)
    for k in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_HOME"):
        env.pop(k, None)
    home = _home(acct)
    if home is not None:
        env["CODEX_HOME"] = str(home)
    return env


def status(acct: str | None = None) -> dict:
    """Is Codex here and signed in with ChatGPT, for the account in use (or `acct`)? Returns {"ok": bool, "text": a plain
    sentence, "account": its name}. Makes no picture."""
    try:
        who = _known(acct or _book()["current"])
    except ValueError as e:
        return {"ok": False, "text": str(e), "account": ""}
    out = {"account": who["name"], "id": who["id"]}
    exe = _codex()
    if not exe:
        return {**out, "ok": False, "text": "I can't find the Codex app on this computer. Install Codex from OpenAI and sign in with your ChatGPT account."}
    home = _home(who["id"])
    if home is not None and not home.exists():
        return {**out, "ok": False, "text": f"{who['name']} isn't signed in yet. " + WHERE}
    try:
        r = subprocess.run([exe, "login", "status"], capture_output=True, text=True, timeout=60, env=_env(who["id"]),
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return {**out, "ok": False, "text": "Codex didn't answer. Close any Codex windows and try again."}
    said = (r.stdout + " " + r.stderr).lower()
    if "logged in using chatgpt" in said:
        return {**out, "ok": True, "text": f"Connected: {who['name']} is signed in. Pictures use that ChatGPT plan, not money."}
    if "api key" in said:
        return {**out, "ok": False, "text": "Codex is signed in with a paid developer key instead of a ChatGPT account, so I won't use it (it would cost money). "
                                            "Press “Sign in” and sign in with a ChatGPT account instead."}
    return {**out, "ok": False, "text": f"{who['name']} isn't signed in. " + WHERE}


def _times():
    try:
        return [float(t) for t in json.loads(USAGE.read_text(encoding="utf-8")).get("made", [])]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def usage() -> dict:
    """Pictures made today and in the last 7 days."""
    now = time.time()
    today = dt.datetime.combine(dt.date.today(), dt.time()).timestamp()
    times = _times()
    return {"today": sum(t >= today for t in times), "week": sum(t >= now - 7 * 86400 for t in times)}


LIMIT_WORDS = re.compile(r"\b(rate[ _-]?limit(ed)?|usage limit|quota|too many requests|limit (reached|exceeded)|"
                         r"reached (your|the) (\w+ )?limit|429)\b")


def _hit_limit(said):
    """Did Codex say the plan's limit was reached? (Whole words: "rate" inside "generate" doesn't count.)"""
    return bool(LIMIT_WORDS.search(said or ""))


def _count_one():
    times = [t for t in _times() if t >= time.time() - 60 * 86400] + [time.time()]
    try:
        USAGE.write_text(json.dumps({"made": times}), encoding="utf-8")
    except OSError:
        pass


def clean_subject(text) -> str:
    """What the picture is of, as plain words (letters, numbers and simple punctuation only)."""
    t = re.sub(r"[^A-Za-z0-9 ,.'!?\-]+", " ", str(text or ""))
    return re.sub(r"\s+", " ", t).strip()[:160]


def make_picture(subject, folder, progress=lambda m: None, style=None, start_from=None) -> str:
    """Ask ChatGPT (through Codex) for a picture of `subject` in `style` (the puzzle style if none is given). With
    `start_from` (a picture file), ChatGPT is shown that picture and redraws what is in it in the style; the words are
    then optional. Keeps the new picture in the project's pictures folder and returns its name there. Raises ValueError
    with a plain sentence if anything goes wrong."""
    from . import puzzle
    subject = clean_subject(subject)
    if start_from is None and len(subject) < 3:
        raise ValueError("Type what the picture should be, for example: a friendly snowman with a scarf.")
    progress("ChatGPT is drawing your picture… this usually takes a minute or two.")
    style = style or STYLE
    if start_from is not None:
        what = ("redraw the main subject of the attached picture" + (f" ({subject})" if subject else "") + f". {style}")
        return puzzle.keep_picture(folder, "chatgpt " + (subject[:30] or "from my picture"), draw(what, start_from))
    return puzzle.keep_picture(folder, "chatgpt " + subject[:30], draw(f"{subject}. {style}"))


def draw(what, start_from=None) -> bytes:
    """Ask ChatGPT (through Codex) for one picture described by `what` (the subject and the style, in plain words).
    `start_from` is a picture file to show ChatGPT as the starting point (a copy is handed to Codex; it goes to ChatGPT).
    Returns the PNG. Raises ValueError with a plain sentence if anything goes wrong."""
    st = status()
    if not st["ok"]:
        raise ValueError(st["text"])
    work = Path(tempfile.mkdtemp(prefix="articulator_chatgpt_"))
    shown = []
    if start_from is not None:
        try:                                               # a plain copy, made smaller if it is very big
            from PIL import Image, ImageOps
            im = ImageOps.exif_transpose(Image.open(start_from)).convert("RGB")
            im.thumbnail((1400, 1400))
            im.save(work / "start_from.png")
        except (OSError, ValueError):
            shutil.rmtree(work, ignore_errors=True)
            raise ValueError("I couldn't read the picture to start from. Choose it again.") from None
        shown = ["-i", str(work / "start_from.png")]
    prompt = (f"Use your image generation tool to make ONE picture: {what} "
              "Save the finished picture as a PNG file named picture.png in the current folder. When done, reply with just: done")
    started = time.time()
    before = _codex_pictures()                         # pictures Codex already had, so an older one is never taken for this one
    out_file = work / "codex_said.txt"                 # Codex's own messages, only read for "limit" words, then deleted
    try:
        try:
            with open(out_file, "w", encoding="utf-8", errors="replace") as said_to:
                proc = subprocess.Popen([_codex(), "exec", "--enable", "image_generation", "--skip-git-repo-check", "--ephemeral",
                                         "-s", "workspace-write", "-C", str(work), "--json"] + shown + ["--", prompt],
                                        stdout=said_to, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                        env=_env(), stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
                pic = _wait_for_picture(proc, work, started, before, out_file)
        except OSError:
            raise ValueError("I couldn't start the Codex app. Try the Test button.") from None
        if pic is None:
            said = out_file.read_text(encoding="utf-8", errors="replace")[-6000:].lower() if out_file.exists() else ""
            if time.time() - started >= TIMEOUT:
                raise ValueError("ChatGPT took too long to draw the picture. Try again in a few minutes.")
            if _hit_limit(said):
                raise ValueError("Your ChatGPT plan has reached its picture limit for now. Try again later.")
            raise ValueError("ChatGPT didn't make a picture this time. Try again, or change the words a little.")
        _count_one()
        return pic.read_bytes()
    finally:
        shutil.rmtree(work, ignore_errors=True)


def ask_json(prompt, schema, timeout=600, pictures=()) -> dict:
    """Ask ChatGPT (through Codex) a question whose answer is written to fit `schema` (a JSON Schema), with no picture
    made and nothing changed on this computer (Codex runs read-only, in an empty folder). `pictures` are picture files
    shown to ChatGPT with the question (copies, made smaller if very big; they go to ChatGPT). Returns the answer.
    Raises ValueError with a plain sentence if anything goes wrong."""
    st = status()
    if not st["ok"]:
        raise ValueError(st["text"])
    work = Path(tempfile.mkdtemp(prefix="articulator_chatgpt_"))
    try:
        (work / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
        answer = work / "answer.json"
        shown = []
        for n, pic in enumerate(pictures or ()):
            try:
                from PIL import Image, ImageOps
                im = ImageOps.exif_transpose(Image.open(pic)).convert("RGB")
                im.thumbnail((1024, 1024))
                im.save(work / f"picture_{n + 1}.png")
                shown += ["-i", str(work / f"picture_{n + 1}.png")]
            except (OSError, ValueError):
                raise ValueError("I couldn't read one of the pictures to show ChatGPT.") from None
        try:
            subprocess.run([_codex(), "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", str(work),
                            "--output-schema", str(work / "schema.json"), "-o", str(answer)] + shown + ["--", prompt],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=_env(),
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired:
            raise ValueError("ChatGPT took too long to answer. Try again in a few minutes.") from None
        except OSError:
            raise ValueError("I couldn't start the Codex app. Try the Test button.") from None
        try:
            text = answer.read_text(encoding="utf-8", errors="replace")
            return json.loads(text[text.index("{"):text.rindex("}") + 1])
        except (OSError, ValueError):
            raise ValueError("ChatGPT didn't answer this time. Try again.") from None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _codex_pictures():
    made = Path.home() / ".codex" / "generated_images"
    return {f for f in made.rglob("*.png")} if made.exists() else set()


def _our_talk(said_file):
    """Which Codex conversation is ours: its id, from the first thing Codex says. None until Codex has said it."""
    try:
        m = re.search(r'"thread_id"\s*:\s*"([0-9A-Za-z-]{8,80})"', Path(said_file).read_text(encoding="utf-8", errors="replace")[:20000])
    except OSError:
        return None
    return m.group(1) if m else None


def _fresh_picture(work, started, before=frozenset(), talk=None):
    """The picture Codex just made: picture.png in its work folder, or else the newest one in Codex's own pictures folder
    that wasn't there when we asked AND is in our own conversation's folder there (`talk`, its id). Codex keeps each
    conversation's pictures in a folder named after it; without that check, a picture someone else is making with
    Codex at the same moment (another window, another program) would be taken for ours.
    Only counted once the file has stopped growing (so a half-written file isn't taken)."""
    found = work / "picture.png"
    if not found.exists():
        ours = Path.home() / ".codex" / "generated_images" / talk if talk else None
        fresh = [f for f in _codex_pictures() - set(before) if ours in f.parents and f.stat().st_mtime >= started - 5] if ours else []
        found = max(fresh, key=lambda f: f.stat().st_mtime) if fresh else None
    if found is None:
        return None
    size = found.stat().st_size
    time.sleep(1.5)
    return found if size > 1000 and found.stat().st_size == size else None


def _wait_for_picture(proc, work, started, before=frozenset(), said=None):
    """Wait for Codex to finish, or for the picture to appear, whichever comes first. Codex sometimes keeps going for
    minutes after the picture is made (tidying up, or waiting), so as soon as the picture is there we take it and
    close Codex. Gives up after TIMEOUT seconds."""
    pic, talk = None, None
    try:
        while time.time() - started < TIMEOUT:
            talk = talk or (_our_talk(said) if said else None)
            pic = _fresh_picture(work, started, before, talk)
            if pic is not None or proc.poll() is not None:
                break
            time.sleep(2)
        if pic is None and proc.poll() is not None:
            talk = talk or (_our_talk(said) if said else None)
            pic = _fresh_picture(work, started, before, talk)  # it finished: one last look
        return pic
    finally:
        if proc.poll() is None:                        # close Codex and anything it started
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, creationflags=NO_WINDOW)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
