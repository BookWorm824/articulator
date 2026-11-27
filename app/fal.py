"""fal.ai: turning a picture into a 3D model.

Pictures come from ChatGPT (or your own files). fal runs picture-to-3D services (Tripo, Meshy, Hunyuan3D and others)
on its own computers and sends back a model file, which Articulator then repairs and finishes like any model.

fal costs money for each model it makes. So:
  - nothing is sent until you have pasted your own fal key into Articulator (it is kept in your own user folder, not
    in the project folder, and is never shown, logged or written anywhere else);
  - every time, Articulator says what it will cost first, and makes nothing until you say yes.

The picture is sent to fal (and through fal to the service that makes the model).
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

QUEUE = "https://queue.fal.run"
KEY_FILE = Path(os.environ.get("APPDATA") or Path.home()) / "Articulator" / "fal_key.txt"
TIMEOUT = 15 * 60            # the longest a model is waited for (seconds)

# The picture-to-3D services offered, the usual one first. "price" is what fal charges for one model (US dollars), as
# fal lists it; "options" are sent with every request. Checked against fal's own pages (see the plan notes for the date).
SERVICES = {
    "tripo": {"name": "Tripo 3.1", "model": "tripo3d/h3.1/image-to-3d", "price": 0.30,
              "options": {"texture": True, "pbr": False, "texture_quality": "standard"},
              "words": "Good all-round shapes and colours; what you use on Tripo's own site."},
    "hunyuan": {"name": "Hunyuan3D 3.1 Pro", "model": "fal-ai/hunyuan-3d/v3.1/pro/image-to-3d", "price": 0.375,
                "picture_field": "input_image_url", "options": {"generate_type": "Normal"},
                "words": "Very detailed shapes, with colours."},
    "trellis": {"name": "Trellis 2", "model": "fal-ai/trellis-2", "price": 0.30, "options": {"resolution": 1024, "remesh": True},
                "words": "Clean, tidy surfaces that print well, with colours."},
    "meshy": {"name": "Meshy 7.1", "model": "meshy/v7.1/image-to-3d", "price": 1.20,
              "options": {"should_texture": True, "enable_pbr": False, "should_remesh": True},
              "words": "Smooth, even surfaces, with colours. Costs most."},
}
CHECKED = "20 November 2026"          # when the prices above were read from fal's own pages


def has_key() -> bool:
    return bool(_key())


def _key():
    if os.environ.get("FAL_KEY"):
        return os.environ["FAL_KEY"].strip()
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def save_key(key: str):
    """Keep your fal key in your own user folder (Articulator never shows it again)."""
    key = (key or "").strip()
    if not key:
        KEY_FILE.unlink(missing_ok=True)
        return
    if len(key) < 20 or any(ch.isspace() for ch in key):
        raise ValueError("That doesn't look like a fal key. Copy it again from fal.ai (Dashboard, then Keys).")
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(key, encoding="utf-8")


def services() -> list:
    """The services to choose from, for the page: [{"id", "name", "price", "words"}], without anything secret."""
    return [{"id": sid, "name": s["name"], "price": s["price"], "words": s["words"]} for sid, s in SERVICES.items()]


def _call(method, url, body=None):
    key = _key()
    if not key:
        raise ValueError("Paste your fal key first (it is on fal.ai, under Dashboard, then Keys).")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Authorization": f"Key {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise ValueError("fal didn't accept the key. Paste it again from fal.ai.") from None
        if e.code == 402:
            raise ValueError("Your fal account is out of credit. Add some on fal.ai, then try again.") from None
        if e.code == 422:
            raise ValueError("fal couldn't use that picture. Try a clearer picture of one thing on a plain background.") from None
        raise ValueError(f"fal said no (error {e.code}). Try again in a few minutes.") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ValueError("I couldn't reach fal. Check the internet connection and try again.") from None


def _upload(path) -> str:
    """Put the picture where fal can fetch it (fal's own file store), made smaller if it is very big. Returns its address.
    If the store can't be reached, the picture is sent inside the request instead."""
    from io import BytesIO
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    im.thumbnail((1600, 1600))
    buf = BytesIO()
    im.save(buf, "PNG")
    data = buf.getvalue()
    try:
        where = _call("POST", "https://rest.fal.ai/storage/upload/initiate?storage_type=fal-cdn-v3",
                      {"content_type": "image/png", "file_name": "picture.png"})
        req = urllib.request.Request(where["upload_url"], data=data, method="PUT", headers={"Content-Type": "image/png"})
        with urllib.request.urlopen(req, timeout=120):
            pass
        return where["file_url"]
    except (KeyError, ValueError, urllib.error.URLError, TimeoutError, OSError):
        return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _picture_uri(path) -> str:
    """The picture as a data address (fal accepts a picture sent this way), made smaller if it is very big."""
    from io import BytesIO
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    im.thumbnail((1600, 1600))
    buf = BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _model_file(found):
    """The model file's address in fal's answer (a GLB if there is one)."""
    for key in ("model_mesh", "model_glb", "glb", "model", "mesh", "base_model", "pbr_model", "model_file"):
        v = found.get(key)
        if isinstance(v, dict) and v.get("url"):
            return v["url"], (v.get("file_name") or "model.glb")
        if isinstance(v, str) and v.startswith("http"):
            return v, "model.glb"
    urls = found.get("model_urls") or {}
    for key in ("glb", "obj", "fbx"):
        v = urls.get(key)
        if isinstance(v, dict) and v.get("url"):
            return v["url"], f"model.{key}"
        if isinstance(v, str) and v.startswith("http"):
            return v, f"model.{key}"
    raise ValueError("fal finished but sent back no model file. Try again.")


def make_model(service, picture, progress=lambda m: None, note=None):
    """Have fal make a 3D model from a picture file. Returns (the model file's bytes, its file name).
    Only call this once you have said yes to the price. Raises ValueError with a plain sentence if anything goes wrong.
    `note(where)` is told where fal is making it as soon as fal takes the request, so a model that is paid for can always be
    collected later (collect()), even if waiting gives up or the internet drops."""
    s = SERVICES.get(service)
    if s is None:
        raise ValueError("I don't know that service. Pick one from the list.")
    progress(f"Sending the picture to {s['name']}…")
    sent = _call("POST", f"{QUEUE}/{s['model']}", {s.get("picture_field", "image_url"): _upload(picture), **s.get("options", {})})
    status_url, result_url = sent.get("status_url"), sent.get("response_url")       # (fal's own addresses: built ones can fail)
    if not status_url or not result_url:
        raise ValueError("fal didn't take the request. Try again in a few minutes.")
    where = {"service": service, "status_url": status_url, "result_url": result_url, "picture": Path(str(picture)).name}
    if note is not None:
        note(where)
    return _wait_and_fetch(where, s, progress)


def collect(where, progress=lambda m: None):
    """Fetch a model fal was making earlier (already paid for). Same answer as make_model."""
    s = SERVICES.get(where.get("service")) or {"name": "fal"}
    return _wait_and_fetch(where, s, progress, patience=60.0)


def _wait_and_fetch(where, s, progress, patience=None):
    status_url, result_url = where["status_url"], where["result_url"]
    started = time.time()
    misses = 0
    while True:
        try:
            st = _call("GET", status_url)
            misses = 0
        except ValueError:
            misses += 1                                  # a dropped connection: try again a few times before giving up
            if misses >= 5:
                raise ValueError(f"I lost touch with fal. Your model isn't lost: press 'Collect the model' in a few minutes "
                                 "(you won't pay again).") from None
            time.sleep(5)
            continue
        state = st.get("status")
        if state == "COMPLETED":
            if st.get("error"):                              # (a request that failed is still "completed", with an error)
                raise ValueError(f"{s['name']} couldn't make a model from that picture. Try a clearer picture of one thing.")
            break
        if state in ("FAILED", "ERROR", "CANCELLED"):
            raise ValueError(f"{s['name']} couldn't make a model from that picture. Try a clearer picture.")
        if time.time() - started > (patience or TIMEOUT):
            raise ValueError(f"{s['name']} is still making it. Your model isn't lost: press 'Collect the model' in a few minutes "
                             "(you won't pay again).")
        waited = int(time.time() - started)
        progress(f"{s['name']} is making the model ({waited // 60}:{waited % 60:02d} so far; it usually takes a minute or three)…")
        time.sleep(3)
    url, name = _model_file(_call("GET", result_url))
    progress("Fetching the model…")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return r.read(), name
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(3)
    raise ValueError("I couldn't fetch the finished model from fal. It isn't lost: press 'Collect the model' to try again "
                     "(you won't pay again).")
