import gc
import os
import threading
import time
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from PIL.PngImagePlugin import PngInfo


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models/checkpoints/realisticVisionV60B1_v60B1VAE.safetensors"
BASE_MODEL = "Stable Diffusion 1.5"
PHOTO_MODEL = "Realistic Vision V6"
ART_MODEL = "DreamShaper 8"
PORTRAIT_MODEL = "epiCRealism"
TURBO_MODEL = "SD-Turbo"
LOCAL_MODEL_PREFIX = "Local · "
HUB_MODELS = {
    ART_MODEL: "Lykon/dreamshaper-8",
    PORTRAIT_MODEL: "emilianJR/epiCRealism",
    TURBO_MODEL: "stabilityai/sd-turbo",
}
MODELS = (BASE_MODEL, PHOTO_MODEL, *HUB_MODELS)
DIMENSIONS = (256, 384, 512, 576, 768)
POLISH_DIMENSIONS = {256: 384, 384: 576, 512: 768}
SEED_LIMIT = 2**32
STYLES = {"Auto": "", "As written": "", "Anime": "anime illustration", "Photo": "natural photography"}


def local_checkpoints():
    directory = ROOT / "models" / "checkpoints"
    return {f"{LOCAL_MODEL_PREFIX}{path.name}": path
            for path in sorted(directory.glob("*.safetensors"), key=lambda file: file.name.casefold())
            if path.is_file() and path.name.casefold() != CHECKPOINT.name.casefold()}


def validate_local_checkpoint(path):
    from safetensors import SafetensorError, safe_open

    # A full SD 1.x checkpoint has a 4-channel U-Net and a 768-wide CLIP encoder.
    unet_input = "model.diffusion_model.input_blocks.0.0.weight"
    clip_embedding = "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"
    vae_input = "first_stage_model.encoder.conv_in.weight"
    message = f"{path.name} is not a full Stable Diffusion 1.x text-to-image checkpoint."
    try:
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            keys = set(weights.keys())
            if not {unet_input, clip_embedding, vae_input}.issubset(keys):
                raise ValueError(message)
            conv_shape = weights.get_slice(unet_input).get_shape()
            text_shape = weights.get_slice(clip_embedding).get_shape()
            if len(conv_shape) != 4 or conv_shape[1] != 4 or len(text_shape) != 2 or text_shape[1] != 768:
                raise ValueError(message)
    except (OSError, SafetensorError) as error:
        raise ValueError(f"Could not open checkpoint {path.name}: {error}") from error


def compose_prompt(idea, model, style):
    detail = STYLES[style]
    if style == "Auto":
        detail = "balanced composition"
        if model in (PHOTO_MODEL, PORTRAIT_MODEL):
            detail = "natural lighting, realistic textures"
    return ", ".join(filter(None, [idea.strip(), detail]))


def model_snapshot(name):
    repo = HUB_MODELS[name]
    if name == ART_MODEL:
        revision = "63591bedbcae5cab9fbda622f523d79bcdc92ac9"
        suffix = ".fp16.safetensors"
    elif name == TURBO_MODEL:
        revision = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
        suffix = ".fp16.safetensors"
    else:
        revision = "6522cf856b8c8e14638a0aaa7bd89b1b098aed17"
        suffix = ".safetensors"
    files = (
        "model_index.json",
        "scheduler/scheduler_config.json", "tokenizer/merges.txt",
        "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "text_encoder/config.json", f"text_encoder/model{suffix}",
        "unet/config.json", f"unet/diffusion_pytorch_model{suffix}",
        "vae/config.json", f"vae/diffusion_pytorch_model{suffix}",
    )
    if name != TURBO_MODEL:
        files += ("feature_extractor/preprocessor_config.json",)
    for filename in files:
        try:
            cached = cached_hub_file(repo, filename, revision)
        except Exception as error:
            cause = error.__cause__ or error
            raise RuntimeError(f"Download failed for {filename}. {type(cause).__name__}: {cause}") from error
        if filename == "model_index.json":
            snapshot = Path(cached).parent
    return str(snapshot)


def cached_hub_file(repo, filename, revision):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return hf_hub_download(repo, filename, revision=revision, local_files_only=True, token=False)
    except LocalEntryNotFoundError:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise FileNotFoundError(f"Not cached locally: {repo}/{filename}")
        return hf_hub_download(repo, filename, revision=revision, token=False)


def load_face_adapter(pipe):
    repo = "h94/IP-Adapter"
    weight = "ip-adapter-plus-face_sd15.safetensors"
    adapter = cached_hub_file(repo, f"models/{weight}", "main")
    for filename in ("config.json", "model.safetensors"):
        cached_hub_file(repo, f"models/image_encoder/{filename}", Path(adapter).parent.parent.name)
    pipe.load_ip_adapter(str(Path(adapter).parent), subfolder="", weight_name=weight,
                         image_encoder_folder="image_encoder", local_files_only=True)
    pipe.set_ip_adapter_scale(0.7)


class ModelSlot:
    """Serialize model switches and inference across Streamlit sessions."""

    def __init__(self):
        self.lock = threading.Lock()
        self.refine = False
        self.inpaint = False
        self.with_face = False
        self.low_vram = False
        self.name = None
        self.pipe = None

    def matches(self, name, with_face, refine, low_vram, inpaint=False):
        return (self.name, self.with_face, self.refine, self.low_vram, self.inpaint) == (
            name, with_face, refine, low_vram, inpaint
        )

    def clear(self):
        import torch

        self.pipe = None
        self.name = None
        gc.collect()
        torch.cuda.empty_cache()

    def select(self, name, with_face=False, refine=False, low_vram=False, inpaint=False):
        import torch
        from diffusers import (DPMSolverMultistepScheduler, StableDiffusionPipeline,
                               StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline)

        if inpaint:
            pipeline_class = StableDiffusionInpaintPipeline
        elif refine:
            pipeline_class = StableDiffusionImg2ImgPipeline
        else:
            pipeline_class = StableDiffusionPipeline

        if self.matches(name, with_face, refine, low_vram, inpaint):
            return self.pipe
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Launch the app from your CUDA-enabled PyTorch environment.")
        if name == PHOTO_MODEL and not CHECKPOINT.is_file():
            raise FileNotFoundError(f"Place the Realistic Vision checkpoint at {CHECKPOINT}")
        custom = None
        if name not in MODELS:
            custom = local_checkpoints().get(name)
            if custom is None:
                raise FileNotFoundError("The selected local checkpoint is missing.")
            validate_local_checkpoint(custom)

        self.clear()
        if name == BASE_MODEL:
            try:
                pipe = pipeline_class.from_pretrained(
                    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16, local_files_only=True,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
            except OSError:
                pipe = pipeline_class.from_pretrained(
                    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16,
                    local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
                    safety_checker=None,
                    requires_safety_checker=False,
                )
        elif name == PORTRAIT_MODEL:
            pipe = pipeline_class.from_pretrained(
                model_snapshot(name), local_files_only=True, safety_checker=None,
                requires_safety_checker=False, torch_dtype=torch.float16, use_safetensors=True
            )
        elif name in (ART_MODEL, TURBO_MODEL):
            pipe = pipeline_class.from_pretrained(
                model_snapshot(name), local_files_only=True, variant="fp16",
                torch_dtype=torch.float16, use_safetensors=True,
                safety_checker=None,
                requires_safety_checker=False,
            )
        else:
            pipe = pipeline_class.from_single_file(
                str(custom or CHECKPOINT), torch_dtype=torch.float16, use_safetensors=True,
                local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
                safety_checker=None,
                requires_safety_checker=False,
            )
        if name not in (ART_MODEL, TURBO_MODEL):
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        if with_face:
            load_face_adapter(pipe)
        pipe.vae.enable_tiling()
        gpu_bytes = torch.cuda.get_device_properties(0).total_memory
        if low_vram:
            pipe.enable_sequential_cpu_offload()
            self.pipe = pipe
        elif name in HUB_MODELS or gpu_bytes <= 4 * 1024**3:
            pipe.enable_model_cpu_offload()
            self.pipe = pipe
        else:
            self.pipe = pipe.to("cuda")
        self.name = name
        self.refine = refine
        self.inpaint = inpaint
        self.with_face = with_face
        self.low_vram = low_vram
        return self.pipe


def image_canvas(source, size):
    return ImageOps.fit(source, size, method=Image.Resampling.LANCZOS)


def region_mask(size, edit_box):
    width, height = size
    left, top, right, bottom = edit_box
    if not (0 <= left < right <= 100 and 0 <= top < bottom <= 100):
        raise ValueError("Choose an edit region with positive width and height.")
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rectangle((
        left * width // 100, top * height // 100,
        right * width // 100 - 1, bottom * height // 100 - 1,
    ), fill=255)
    return mask


def generate(pipe, prompt, negative, width, height, steps, cfg, seed, model, face=None,
             source=None, strength=0.55, on_progress=None, edit_box=None):
    import torch

    if model == TURBO_MODEL:
        if source is not None or (width, height) != (512, 512) or not 1 <= steps <= 4:
            raise ValueError("SD-Turbo in Darkroom supports text drafts at 512 × 512 with 1–4 steps.")
        cfg, negative = 0.0, ""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if source is None:
        if edit_box is not None:
            raise ValueError("Choose a starting image for region editing.")
        inputs = dict(width=width, height=height)
    else:
        canvas = image_canvas(source, (width, height))
        inputs = dict(image=canvas, strength=strength)
    if edit_box is not None:
        mask = region_mask(canvas.size, edit_box)
        inputs.update(mask_image=mask, width=width, height=height)
    if face is not None:
        inputs["ip_adapter_image"] = face
    if on_progress is not None:
        def report_step(pipeline, index, timestep, values):
            total = pipeline.num_timesteps
            on_progress(index + 1, total)
            return values
        inputs["callback_on_step_end"] = report_step
    image = pipe(prompt, negative_prompt=negative, num_inference_steps=steps,
                 guidance_scale=cfg, generator=generator, **inputs).images[0]
    if edit_box is not None:
        # Soften the seam inside the region without changing pixels outside it.
        interior = ImageChops.multiply(mask, mask.filter(ImageFilter.GaussianBlur(3)))
        image = Image.composite(image, canvas, interior)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 1024**3
    metadata = PngInfo()
    for key, value in dict(prompt=prompt, negative_prompt=negative, model=model, seed=seed,
                           steps=steps, cfg=cfg, seconds=seconds, peak_allocated_gib=peak).items():
        metadata.add_text(key, str(value))
    metadata.add_text("mode", "refine" if source is not None else "text")
    if source is not None:
        metadata.add_text("strength", str(strength))
    if edit_box is not None:
        metadata.add_text("edit_box_percent", ",".join(map(str, edit_box)))
    if face is not None:
        metadata.add_text("face_guidance", "yes")
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    path = folder / f"image_{uuid4().hex}.png"
    temporary = path.with_suffix(".part")
    try:
        image.save(temporary, format="PNG", pnginfo=metadata)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path, f"{steps} steps · {seconds:.1f} s · {peak:.2f} GiB peak allocated · seed {seed}"


def read_source(file):
    with Image.open(file) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("Choose an image of 24 megapixels or smaller.")
        return ImageOps.exif_transpose(image).convert("RGB")


def prompt_overflow(tokenizer, prompt, negative, cfg):
    texts = {"Prompt": prompt}
    if cfg > 1 and negative:
        texts["Negative prompt"] = negative
    for label, value in texts.items():
        tokens = tokenizer(value, truncation=False, verbose=False).input_ids
        if len(tokens) > tokenizer.model_max_length:
            yield label, len(tokens), tokenizer.model_max_length


def saved_settings(image):
    info = image.info
    model = info.get("model")
    if not isinstance(model, str) or not info.get("prompt"):
        return None
    if model not in MODELS and (not model.startswith(LOCAL_MODEL_PREFIX) or model not in local_checkpoints()):
        return None
    try:
        seed, steps, cfg = int(info["seed"]), int(info["steps"]), float(info["cfg"])
        strength = float(info.get("strength", 0.55))
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    if model == TURBO_MODEL:
        valid_parameters = 1 <= steps <= 4 and cfg == 0 and image.size == (512, 512)
    else:
        valid_parameters = 20 <= steps <= 100 and 1 <= cfg <= 15
    if not (valid_parameters and 0 <= seed < SEED_LIMIT and 0.1 <= strength <= 1
            and all(n in DIMENSIONS for n in image.size)):
        return None
    settings = dict(model=model, idea=info["prompt"], seed=seed, style="As written",
                    width=image.width, height=image.height, compare=False, strength=strength,
                    variations=1, quality="None", lighting="None", camera="None", detail="Normal")
    if model == TURBO_MODEL:
        settings["turbo_steps"] = steps
    else:
        settings.update(steps=steps, cfg=cfg, negative=info.get("negative_prompt", ""))
    return settings
