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
        torch.cuda.get_device_properties.return_value.total_memory = 4 * 1024**3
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
        diffusion = Mock()
        checkpoint = self.root / "checkpoint.safetensors"
        checkpoint.touch()
        with patch.dict(sys.modules, diffusers=diffusion), patch.object(
            engine, "CHECKPOINT", checkpoint
        ), patch.object(engine, "model_snapshot", return_value=str(self.root)):
            slot = engine.ModelSlot()
            for name in engine.MODELS:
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

    def test_turbo_manifest_only_requests_fp16_weights(self):
        with patch.object(engine, "cached_hub_file", side_effect=lambda repo, file, revision:
                          self.root / revision / file) as fetch:
            snapshot = Path(engine.model_snapshot(engine.TURBO_MODEL))
        self.assertEqual(snapshot.parent, self.root)
        files = [call.args[1] for call in fetch.call_args_list]
        self.assertEqual([file for file in files if file.endswith(".safetensors")], [
            "text_encoder/model.fp16.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ])
        self.assertNotIn("feature_extractor/preprocessor_config.json", files)

    def test_turbo_parameters_and_reuse(self):
        pipe = Mock(return_value=SimpleNamespace(images=[Image.new("RGB", (512, 512))]))
        path, _ = engine.generate(pipe, "street at dusk", "blur", 512, 512, 2, 8.5,
                                  42, engine.TURBO_MODEL)
        self.assertEqual(pipe.call_args.kwargs["guidance_scale"], 0)
        self.assertEqual(pipe.call_args.kwargs["negative_prompt"], "")
        with Image.open(path) as image:
            settings = engine.saved_settings(image)
        self.assertEqual(settings["turbo_steps"], 2)
        self.assertEqual(settings["model"], engine.TURBO_MODEL)
        self.assertNotIn("cfg", settings)
        with self.assertRaises(ValueError):
            engine.generate(pipe, "street at dusk", "", 768, 768, 2, 0, 42, engine.TURBO_MODEL)

    def test_large_low_memory_render_settings(self):
        diffusion = Mock()
        pipe = diffusion.StableDiffusionImg2ImgPipeline.from_pretrained.return_value
        with patch.dict(sys.modules, diffusers=diffusion):
            slot = engine.ModelSlot()
            self.assertIs(slot.select(engine.BASE_MODEL, refine=True, low_vram=True), pipe)
            pipe.enable_sequential_cpu_offload.assert_called_once()
            pipe.enable_model_cpu_offload.assert_not_called()
            pipe.vae.enable_tiling.assert_called_once()
            self.assertFalse(slot.matches(engine.BASE_MODEL, False, True, False))
        pipe.return_value = SimpleNamespace(images=[Image.new("RGB", (768, 576))])
        path, _ = engine.generate(pipe, "street at dusk", "blur", 768, 576, 30, 8.5,
                                  42, engine.BASE_MODEL, source=Image.new("RGB", (512, 384)))
        with Image.open(path) as image:
            self.assertEqual((engine.saved_settings(image)["width"], image.height), (768, 576))
        canvas = pipe.call_args.kwargs["image"]
        self.assertEqual(canvas.size, (768, 576))

    def test_prompt_budget_skips_unused_negative_prompt(self):
        tokenizer = Mock(model_max_length=77, return_value=SimpleNamespace(input_ids=[1] * 80))
        self.assertEqual(list(engine.prompt_overflow(tokenizer, "positive", "negative", 0)),
                         [("Prompt", 80, 77)])
        tokenizer.assert_called_once_with("positive", truncation=False, verbose=False)

    def test_custom_checkpoint_presets_and_reloading(self):
        models = self.root / "models" / "checkpoints"
        models.mkdir(parents=True)
        path = models / "illustration.safetensors"
        path.touch()
        (models / engine.CHECKPOINT.name.upper()).touch()
        name = f"{engine.LOCAL_MODEL_PREFIX}{path.name}"
        self.assertEqual(engine.local_checkpoints(), {name: path})
        diffusion = Mock()
        with patch.dict(sys.modules, diffusers=diffusion), patch.object(engine, "validate_local_checkpoint") as check:
            slot = engine.ModelSlot()
            pipe = slot.select(name, refine=True)
            check.assert_called_once_with(path)
            self.assertEqual(diffusion.StableDiffusionImg2ImgPipeline.from_single_file.call_args.args, (str(path),))
            pipe.return_value = SimpleNamespace(images=[Image.new("RGB", (384, 256))])
            output, _ = engine.generate(pipe, "street at dusk", "", 384, 256, 30, 7.5, 42, name)
            with Image.open(output) as image:
                self.assertEqual(engine.saved_settings(image)["model"], name)
                path.unlink()
                self.assertIsNone(engine.saved_settings(image))

    def test_region_edit_dispatches_mask_and_preserves_surrounding_pixels(self):
        diffusion = Mock()
        slot = engine.ModelSlot()
        with patch.dict(sys.modules, diffusers=diffusion):
            pipe = slot.select(engine.BASE_MODEL, refine=True, inpaint=True)
            self.assertIs(pipe, diffusion.StableDiffusionInpaintPipeline.from_pretrained.return_value)
            self.assertFalse(slot.matches(engine.BASE_MODEL, False, True, False))

        original = Image.new("RGB", (384, 256), "blue")
        pipe.return_value = SimpleNamespace(images=[Image.new("RGB", original.size, "red")])
        path, _ = self.render(pipe, source=original, edit_box=(25, 25, 75, 75))
        mask = pipe.call_args.kwargs["mask_image"]
        self.assertEqual(mask.getbbox(), (96, 64, 288, 192))
        with Image.open(path) as image:
            self.assertEqual(image.getpixel((95, 128)), (0, 0, 255))
            self.assertEqual(image.getpixel((192, 128)), (255, 0, 0))
            self.assertEqual(image.info["edit_box_percent"], "25,25,75,75")
        with self.assertRaises(ValueError):
            self.render(pipe, source=original, edit_box=(25, 25, 25, 75))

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
