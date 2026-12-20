import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
from PIL.PngImagePlugin import PngInfo

import studio_server as studio


class Studio(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.enterContext(patch.object(studio.engine, "ROOT", root))
        self.server = studio.ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler)
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.d = dict(idea="Lake", model=studio.engine.BASE_MODEL, seed=42, steps=30,
                      cfg=8.5, strength=.55, negative="", width=384, height=512,
                      variations=2, **{k: next(iter(v)) for k, v in studio.CHOICES.items()})

    def request(self, path, data=None, **headers):
        body = None if data is None else json.dumps(data).encode()
        req = Request(self.url + path, body, {"Content-Type": "application/json", **headers})
        with urlopen(req, timeout=3) as response:
            return response.read()

    def test_local_api(self):
        self.assertIn(b"Darkroom", self.request("/"))
        self.assertIn(b"Lake", self.request("/compose", self.d))
        for url in ["/image/..%2Ffoo.png", "/image/..%5Cfoo.png", "/studio_server.py"]:
            with self.assertRaises(HTTPError):
                self.request(url)
        with self.assertRaises(HTTPError):
            self.request("/generate", self.d, Origin="https://example.org")
        with self.assertRaises(HTTPError):
            self.request("/generate", dict(self.d, seed=-2))
        self.assertFalse(studio.slot.lock.locked())

    def test_plans(self):
        _, size, runs = studio.plan(self.d)
        self.assertEqual(size, (384, 512))
        self.assertEqual([r[2] for r in runs], [42, 43])
        _, size, runs = studio.plan(dict(self.d, compare="steps"))
        self.assertEqual(size, (512, 512))
        self.assertEqual([r[1] for r in runs], [20, 30, 50])
        self.assertEqual(studio.plan(dict(self.d, compare="SD-Turbo"))[2][-1], ("SD-Turbo", 2, 42))
        with self.assertRaises(ValueError):
            studio.plan(dict(self.d, model="SD-Turbo"))

    def test_history(self):
        path = studio.engine.ROOT / "outputs" / "test.png"
        path.parent.mkdir()
        meta = PngInfo()
        for key in ("model", "steps", "cfg", "seed"):
            meta.add_text(key, str(self.d[key]))
        meta.add_text("prompt", "Lake")
        Image.new("RGB", (384, 512)).save(path, pnginfo=meta)
        self.request("/favorite", dict(name="test.png", enabled=True))
        item = json.loads(self.request("/gallery"))[0]
        self.assertTrue(item["favorite"])
        self.assertEqual(item["settings"]["seed"], 42)
        self.assertEqual(self.request("/image/test.png"), path.read_bytes())

    def test_progress_cancellation_and_recovery(self):
        ready, resume = threading.Event(), threading.Event()

        def fake(*args, **kwargs):
            progress = args[12]
            progress(1, 2)
            ready.set()
            resume.wait(3)
            progress(2, 2)
            return Path("result.png"), "Done"

        self.enterContext(patch.object(studio.slot, "select", return_value=SimpleNamespace(tokenizer=None)))
        self.enterContext(patch.object(studio.engine, "prompt_overflow", return_value=[]))
        self.enterContext(patch.object(studio.engine, "generate", fake))
        self.request("/generate", self.d)
        self.assertTrue(ready.wait(2))
        status = json.loads(self.request("/state"))
        self.assertEqual(status["progress"], .25)
        self.assertGreaterEqual(status["elapsed"], 0)
        self.assertNotIn("started", status)
        with self.assertRaises(HTTPError):
            self.request("/generate", self.d)
        self.request("/cancel", {})
        resume.set()
        self.assertTrue(studio.slot.lock.acquire(timeout=3))
        studio.slot.lock.release()
        self.assertEqual(studio.state["message"], "Cancelled")
        self.request("/generate", self.d)
        self.assertTrue(studio.slot.lock.acquire(timeout=3))
        studio.slot.lock.release()
        self.assertEqual(studio.state["images"], ["result.png"] * 2)
