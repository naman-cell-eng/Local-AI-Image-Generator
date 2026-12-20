"""Loopback-only Darkroom studio. No web framework or build step required."""
import base64
import io
import json
import os
import secrets
import sqlite3
import subprocess
import threading
import time
import webbrowser
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

if __name__ == "__main__":
    import argparse
    from studio_runtime import ensure_runtime

    parser = argparse.ArgumentParser(description="Start Darkroom Studio locally.")
    parser.add_argument("--check", action="store_true", help="Check Python and CUDA, then exit.")
    parser.add_argument("--studio-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    ensure_runtime(__file__)
    if args.check:
        print("Environment check passed. No model loaded.")
        raise SystemExit(0)

import darkroom_engine as engine
from PIL import Image
from prompt_studio import build_prompt, presets
from prompt_studio.negatives import DEFAULT_NEGATIVE_PROMPT

ASSETS = Path(__file__).parent / "studio"
TYPES = {"index.html": "text/html", "studio.css": "text/css",
         "studio.js": "text/javascript", "landscape.js": "text/javascript"}
CHOICES = dict(style=engine.STYLES, quality=presets.QUALITY_PRESETS,
               lighting=presets.LIGHTING_PRESETS, camera=presets.CAMERA_PRESETS,
               detail=presets.DETAIL_PRESETS)
slot = engine.ModelSlot()
stop = threading.Event()
state = dict(busy=False, message="Ready", progress=0, images=[], warning="", error="")


def models():
    return [*engine.MODELS, *engine.local_checkpoints()]


def output(name):
    if not name or any(x in name for x in ("/", "\\", ":", "\0")) or not name.lower().endswith(".png"):
        raise ValueError("Invalid image name.")
    path = engine.ROOT / "outputs" / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Image no longer available.")
    return path


def favorites(name=None, enabled=False):
    with closing(sqlite3.connect(engine.ROOT / ".studio.sqlite3")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS favorites(name TEXT PRIMARY KEY)")
        if name:
            output(name)
            db.execute("INSERT OR IGNORE INTO favorites VALUES (?)" if enabled else
                       "DELETE FROM favorites WHERE name=?", (name,))
        return {row[0] for row in db.execute("SELECT name FROM favorites")}


def gallery():
    stars = favorites()
    items = []
    for path in (engine.ROOT / "outputs").glob("*.png"):
        try:
            with Image.open(output(path.name)) as im:
                if im.format != "PNG":
                    continue
                settings = engine.saved_settings(im)
                meta = {k: str(im.info.get(k, "")) for k in (
                    "prompt", "model", "seed", "seconds", "peak_allocated_gib",
                    "mode", "edit_box_percent", "face_guidance")}
                items.append(dict(name=path.name, favorite=path.name in stars, settings=settings,
                                  date=path.stat().st_mtime, size=im.size, **meta))
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            continue
    return sorted(items, key=lambda item: -item["date"])


def compose(data):
    if not data["idea"].strip():
        raise ValueError("Describe an image first.")
    text = engine.compose_prompt(data["idea"], data["model"], data["style"])
    return build_prompt(text, data["quality"], data["lighting"], data["camera"],
                        data["detail"], use_default_negative=False)[0]


def plan(d):
    prompt = compose(d)
    model, count, seed = d["model"], d["steps"], d["seed"]
    width, height = d["width"], d["height"]
    compare = d.get("compare", "")
    turbo = model == engine.TURBO_MODEL
    available = models()
    if (model not in available or width not in engine.DIMENSIONS or height not in engine.DIMENSIONS
            or any(type(v) is not int for v in (width, height, count, seed, d["variations"]))
            or not -1 <= seed < engine.SEED_LIMIT or d["variations"] not in (1, 2, 4)
            or not 0.1 <= d["strength"] <= 1 or not 1 <= d["cfg"] <= 15
            or not isinstance(d["negative"], str)):
        raise ValueError("Check your canvas, seed and generation settings.")
    if turbo:
        if compare or d.get("source") or (width, height) != (512, 512) or not 1 <= count <= 4:
            raise ValueError("SD-Turbo requires a 512 × 512 text draft with 1–4 steps.")
    elif not 20 <= count <= 100:
        raise ValueError("Choose 20–100 steps.")
    if d.get("face") and (model != engine.PORTRAIT_MODEL or d.get("source") or compare in available):
        raise ValueError("Face guidance requires epiCRealism text mode.")
    if d.get("box") is not None:
        if not d.get("source") or any(type(x) is not int for x in d["box"]):
            raise ValueError("Check the region and starting image.")
        engine.region_mask((512, 512), d["box"])
    if seed == -1:
        seed = secrets.randbelow(engine.SEED_LIMIT)
    if compare == "steps":
        runs = [(model, n, seed) for n in (20, 30, 50)]
    elif compare:
        if compare not in available or compare == model or d.get("source"):
            raise ValueError("Choose a different model in text mode.")
        runs = [(model, count, seed), (compare, 2 if compare == engine.TURBO_MODEL else count, seed)]
    else:
        runs = [(model, count, (seed + i) % engine.SEED_LIMIT) for i in range(d["variations"])]
    return prompt, (512, 512) if compare else (width, height), runs


def source(value):
    if not value:
        return None
    if value.startswith("data:"):
        return engine.read_source(io.BytesIO(base64.b64decode(value.split(",", 1)[1], validate=True)))
    return engine.read_source(output(value))


class Cancelled(Exception):
    pass


def check_cancel():
    if stop.is_set():
        raise Cancelled()


def render(data, prompt, size, runs):
    try:
        initial, face = source(data.get("source")), source(data.get("face"))
        if face:
            face.thumbnail((768, 768))
        for index, (model, steps, seed) in enumerate(runs):
            check_cancel()
            state.update(message=f"Loading {model}…")
            pipe = slot.select(model, face is not None, initial is not None,
                               bool(data.get("low")), data.get("box") is not None)
            check_cancel()
            cfg = 0 if model == engine.TURBO_MODEL else data["cfg"]
            for label, used, limit in engine.prompt_overflow(pipe.tokenizer, prompt, data["negative"], cfg):
                state.update(warning=f"{label} uses {used} tokens. Only the first {limit} are read.")

            def progress(done, total):
                check_cancel()
                state.update(message=f"Image {index+1}/{len(runs)} · Step {done}/{total}",
                             progress=(index + done / total) / len(runs))

            progress(0, steps)
            path, metrics = engine.generate(pipe, prompt, data["negative"], *size, steps, cfg,
                                            seed, model, face, initial, data["strength"],
                                            progress, edit_box=data.get("box"))
            state.update(images=[*state["images"], path.name], message=metrics)
            del pipe
        state.update(progress=1)
    except Exception as exc:
        if isinstance(exc, Cancelled):
            state.update(message="Cancelled")
        else:
            reason = str(exc) or type(exc).__name__
            if type(exc).__name__ == "OutOfMemoryError":
                reason = "VRAM full. Try Lower VRAM or a smaller canvas."
            elif isinstance(exc, (OSError, ImportError)) or "download" in reason.lower():
                reason = "Check the local model, configuration, input and Python environment. " + reason
            state.update(message="Stopped", error=reason[:700])
        if slot.pipe is not None:
            slot.clear()
    finally:
        state.update(busy=False)
        slot.lock.release()


def gpu():
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits", "-i", "0"], text=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), stderr=subprocess.DEVNULL)
        return line.strip().split(", ")
    except (OSError, subprocess.SubprocessError):
        return []


def action(route, data):
    if route == "/compose":
        return compose(data)
    if route == "/favorite":
        favorites(data["name"], data["enabled"])
        return True
    if route == "/cancel":
        stop.set()
        return True
    if route not in ("/generate", "/unload"):
        raise ValueError("Unknown action.")
    if not slot.lock.acquire(False):
        raise ValueError("A render is already running.")
    worker_started = False
    try:
        if route == "/unload":
            if slot.pipe is not None:
                slot.clear()
            return True
        args = plan(data)
        stop.clear()
        state.update(busy=True, started=time.monotonic(), message="Preparing…", progress=0, images=[], error="", warning="")
        threading.Thread(target=render, args=(data, *args), daemon=False).start()
        worker_started = True
        return True
    except Exception:
        state.update(busy=False)
        raise
    finally:
        if not worker_started:
            slot.lock.release()


class Handler(BaseHTTPRequestHandler):
    def log_request(self, *args):
        pass

    def reply(self, content, mime="application/json", status=200):
        if mime == "application/json":
            content = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def request_local(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Origin", "http://" + host) != "http://" + host:
            return self.send_error(403)
        try:
            if self.command == "POST":
                if self.headers.get("Content-Type") != "application/json":
                    return self.send_error(415)
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 40 * 1024**2:
                    raise ValueError("Choose a smaller upload (under 29 MB).")
                return self.reply(action(self.path, json.loads(self.rfile.read(length))))
            asset = self.path[1:] or "index.html"
            if asset in TYPES:
                return self.reply((ASSETS / asset).read_bytes(), TYPES[asset])
            if self.path.startswith("/image/"):
                return self.reply(output(unquote(self.path[7:])).read_bytes(), "image/png")
            if self.path == "/config":
                return self.reply(dict(models=models(), dimensions=engine.DIMENSIONS,
                                       negative=DEFAULT_NEGATIVE_PROMPT,
                                       choices={k: list(v) for k, v in CHOICES.items()}))
            if self.path == "/state":
                snapshot = dict(state, loaded=slot.name)
                started = snapshot.pop("started", None)
                snapshot["elapsed"] = int(time.monotonic() - started) if started is not None and snapshot["busy"] else 0
                return self.reply(snapshot)
            if self.path == "/gallery":
                return self.reply(gallery())
            if self.path == "/gpu":
                return self.reply(gpu())
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.reply(dict(error=str(exc)), status=400)

    do_GET = do_POST = request_local


if __name__ == "__main__":
    url = "http://127.0.0.1:8765"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    except OSError as error:
        raise SystemExit(f"Could not start at {url}. Check for an existing Studio window "
                         f"or stop the previous server with Ctrl+C.\n{error}") from None
    with server:
        print(f"Darkroom Studio · {url} · Ctrl+C to stop", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            stop.set()
