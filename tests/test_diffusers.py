import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import darkroom_engine as engine


@unittest.skipUnless(
    os.getenv("DARKROOM_TEST_DIFFUSERS") == "1",
    "Set DARKROOM_TEST_DIFFUSERS=1 to exercise the installed Diffusers pipelines",
)
class DiffusersRendering(unittest.TestCase):
    def test_local_checkpoint_header(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "model.safetensors"
            weights = {
                "model.diffusion_model.input_blocks.0.0.weight": torch.zeros(1, 4, 1, 1),
                "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight": torch.zeros(1, 768),
                "first_stage_model.encoder.conv_in.weight": torch.zeros(1, 3, 1, 1),
            }
            save_file(weights, str(checkpoint))
            engine.validate_local_checkpoint(checkpoint)
            weights["model.diffusion_model.input_blocks.0.0.weight"] = torch.zeros(1, 9, 1, 1)
            save_file(weights, str(checkpoint))
            with self.assertRaisesRegex(ValueError, "full Stable Diffusion 1.x"):
                engine.validate_local_checkpoint(checkpoint)

    def test_text_refinement_and_region_edit(self):
        import torch
        from diffusers import (
            AutoencoderKL, DDIMScheduler, StableDiffusionImg2ImgPipeline,
            StableDiffusionInpaintPipeline, StableDiffusionPipeline, UNet2DConditionModel,
        )
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            vocab = root / "vocab.json"
            vocab.write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1}))
            merges = root / "merges.txt"
            merges.write_text("#version: 0.2\n")
            tokenizer = CLIPTokenizer(vocab_file=str(vocab), merges_file=str(merges),
                                      model_max_length=8)
            text_encoder = CLIPTextModel(CLIPTextConfig(
                vocab_size=2, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, max_position_embeddings=8, bos_token_id=0,
                eos_token_id=1, pad_token_id=1,
            ))
            vae = AutoencoderKL(
                block_out_channels=(16, 32), down_block_types=("DownEncoderBlock2D",) * 2,
                up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=4, norm_num_groups=4,
            )
            unet = UNet2DConditionModel(
                sample_size=32, in_channels=4, out_channels=4, block_out_channels=(16, 32),
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), layers_per_block=1,
                cross_attention_dim=16, attention_head_dim=4, norm_num_groups=4,
            )
            text = StableDiffusionPipeline(
                vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                scheduler=DDIMScheduler(steps_offset=1, clip_sample=False),
                safety_checker=None, feature_extractor=None, requires_safety_checker=False,
            )
            refine = StableDiffusionImg2ImgPipeline.from_pipe(text)
            edit = StableDiffusionInpaintPipeline.from_pipe(text)

            source = Image.new("RGB", (64, 64), "blue")
            for pipe, starting_image, box in (
                (text, None, None), (refine, source, None), (edit, source, (25, 25, 75, 75)),
            ):
                with self.subTest(pipeline=type(pipe).__name__), patch.object(engine, "ROOT", root), \
                     patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "reset_peak_memory_stats"), \
                     patch.object(torch.cuda, "max_memory_allocated", return_value=0):
                    progress = []
                    path, _ = engine.generate(
                        pipe, "tree", "", 64, 64, 2, 5.0, 7, engine.BASE_MODEL,
                        source=starting_image, strength=0.75,
                        on_progress=lambda done, total: progress.append((done, total)), edit_box=box,
                    )
                    with Image.open(path) as image:
                        self.assertEqual(image.size, (64, 64))
                        self.assertEqual(image.info["seed"], "7")
                        if box:
                            self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))
                    self.assertTrue(progress)
                    self.assertEqual(progress[-1][0], progress[-1][1])
