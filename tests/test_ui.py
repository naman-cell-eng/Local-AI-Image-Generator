import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from PIL.PngImagePlugin import PngInfo

import darkroom_engine

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "Streamlit is required for UI tests")
class DarkroomUI(unittest.TestCase):
    def test_saved_turbo_draft_can_be_polished_and_masked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outputs = root / "outputs"
            outputs.mkdir()
            checkpoints = root / "models" / "checkpoints"
            checkpoints.mkdir(parents=True)
            (checkpoints / "custom.safetensors").touch()
            metadata = PngInfo()
            for key, value in {
                "model": darkroom_engine.TURBO_MODEL, "prompt": "a street at dusk",
                "seed": "7", "steps": "2", "cfg": "0",
            }.items():
                metadata.add_text(key, value)
            Image.new("RGB", (512, 512)).save(outputs / "draft.png", pnginfo=metadata)

            with patch.object(darkroom_engine, "ROOT", root):
                app = AppTest.from_file("app.py").run()
                self.assertFalse(app.exception)
                self.assertIn(f"{darkroom_engine.LOCAL_MODEL_PREFIX}custom.safetensors",
                              app.radio(key="model").options)
                app.session_state["results"] = [(outputs / "draft.png", "Draft preview")]
                app.run()
                self.assertFalse(app.exception)
                self.assertIn("768", app.button(key="polish_draft").label)
                app.toggle(key="library").set_value(True).run()
                app.text_input(key="gallery_search").set_value("does not match").run()
                self.assertTrue(any("No saved images match" in item.value for item in app.info))
                app.text_input(key="gallery_search").set_value("DUSK 7").run()
                app.button(key="reuse_saved").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.radio(key="model").value, darkroom_engine.TURBO_MODEL)
                self.assertEqual(app.slider(key="turbo_steps").value, 2)

                app.button(key="polish_saved").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.radio(key="mode").value, "Refine an image")
                self.assertEqual(app.radio(key="model").value, darkroom_engine.ART_MODEL)
                self.assertEqual(app.selectbox(key="width").value, 768)
                self.assertTrue(app.toggle(key="low_vram").value)
                self.assertEqual(app.text_area(key="idea").value, "a street at dusk")

                app.toggle(key="edit_region").set_value(True).run()
                self.assertFalse(app.exception)
                self.assertTrue(any("shaded part" in caption.value for caption in app.caption))
