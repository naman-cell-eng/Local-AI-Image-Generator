import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

import darkroom_engine as engine


class RenderWorkflows(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root = patch.object(engine, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        torch = Mock()
        torch.cuda.max_memory_allocated.return_value = 2**30
        modules = patch.dict(sys.modules, torch=torch)
        modules.start()
        self.addCleanup(modules.stop)

    def render(self, pipe, **options):
        return engine.generate(pipe, "street at dusk", "blur", 384, 256, 30, 7.5,
                               42, engine.BASE_MODEL, **options)

    def test_refine_progress_crop_and_reuse(self):
        progress = Mock()
        source = Image.new("RGB", (80, 80), "blue")

        def refine(prompt, *, image, strength, callback_on_step_end, **kwargs):
            self.assertEqual(image.size, (384, 256))
            self.assertEqual(strength, 0.35)
            self.assertNotIn("width", kwargs)
            callback_on_step_end(SimpleNamespace(num_timesteps=10), 4, 0, {})
            return SimpleNamespace(images=[image])

        path, _ = self.render(refine, source=source, strength=0.35, on_progress=progress)
        progress.assert_called_once_with(5, 10)
        self.assertEqual(source.size, (80, 80))
        with Image.open(path) as image:
            self.assertEqual(image.info["mode"], "refine")
            settings = engine.saved_settings(image)
            self.assertEqual((settings["width"], settings["height"]), (384, 256))
            self.assertEqual(settings["strength"], 0.35)
            self.assertEqual(engine.compose_prompt(settings["idea"], settings["model"],
                                                   settings["style"]), "street at dusk")
            self.assertEqual(settings["seed"], 42)

    def test_portrait_and_plain_text(self):
        pipe = Mock(return_value=SimpleNamespace(images=[Image.new("RGB", (384, 256))]))
        face = Image.new("RGB", (32, 32))
        first, _ = self.render(pipe, face=face)
        self.assertIs(pipe.call_args.kwargs["ip_adapter_image"], face)
        second, _ = self.render(pipe)
        self.assertNotIn("ip_adapter_image", pipe.call_args.kwargs)
        self.assertNotIn("image", pipe.call_args.kwargs)
        self.assertEqual(pipe.call_args.kwargs["width"], 384)
        self.assertNotEqual(first, second)
        with Image.open(second) as image:
            del image.info["mode"]
            self.assertEqual(engine.saved_settings(image)["model"], engine.BASE_MODEL)
            image.info["steps"] = "invalid"
            self.assertIsNone(engine.saved_settings(image))

    def test_model_switches_for_four_gb_card(self):
        torch = sys.modules["torch"]
        torch.cuda.get_device_properties.return_value.total_memory = 4 * 1024**3
        diffusion = Mock()
        checkpoint = self.root / "checkpoint.safetensors"
        checkpoint.touch()
        with patch.dict(sys.modules, diffusers=diffusion), patch.object(
            engine, "CHECKPOINT", checkpoint
        ), patch.object(engine, "model_snapshot", return_value=str(self.root)):
            slot = engine.ModelSlot()
            for name in (engine.BASE_MODEL, engine.PHOTO_MODEL, *engine.HUB_MODELS):
                for refine in (False, True):
                    with self.subTest(name=name, refine=refine):
                        cls = (diffusion.StableDiffusionImg2ImgPipeline if refine
                               else diffusion.StableDiffusionPipeline)
                        loader = (cls.from_single_file if name == engine.PHOTO_MODEL
                                  else cls.from_pretrained)
                        loader.reset_mock()
                        pipe = slot.select(name, refine=refine)
                        self.assertIs(slot.select(name, refine=refine), pipe)
                        loader.assert_called_once()
                        pipe.enable_model_cpu_offload.assert_called_once()
                        self.assertEqual(slot.refine, refine)

    def test_failed_save_leaves_no_gallery_entry(self):
        broken = Mock()
        broken.save.side_effect = OSError("disk full")
        with self.assertRaises(OSError):
            self.render(Mock(return_value=SimpleNamespace(images=[broken])))
        self.assertEqual(list((self.root / "outputs").iterdir()), [])

    def test_plain_png_usable_as_source(self):
        path = self.root / "old.png"
        Image.new("RGBA", (64, 64)).save(path)
        image = engine.read_source(path)
        self.assertEqual(image.mode, "RGB")
        self.assertIsNone(engine.saved_settings(image))


if __name__ == "__main__":
    unittest.main()
