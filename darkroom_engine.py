import gc
import threading
import time
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo



ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models/checkpoints/realisticVisionV60B1_v60B1VAE.safetensors"
BASE_MODEL = "Stable Diffusion 1.5"
PHOTO_MODEL = "Realistic Vision V6"
ART_MODEL = "DreamShaper 8"
PORTRAIT_MODEL = "epiCRealism"
HUB_MODELS = {ART_MODEL: "Lykon/dreamshaper-8", PORTRAIT_MODEL: "emilianJR/epiCRealism"}
STYLES = {"Auto": "", "As written": "", "Anime": "anime illustration", "Photo": "natural photography"}


def compose_prompt(idea, model, style):
    detail = STYLES[style]
    if style == "Auto":
        detail = "balanced composition"
        if model in (PHOTO_MODEL, PORTRAIT_MODEL):
            detail = "natural lighting, realistic textures"
    return ", ".join(filter(None, [idea.strip(), detail]))


def model_snapshot(name):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo = HUB_MODELS[name]
    if name == ART_MODEL:
        revision = "63591bedbcae5cab9fbda622f523d79bcdc92ac9"
        suffix = ".fp16.safetensors"
    else:
        revision = "6522cf856b8c8e14638a0aaa7bd89b1b098aed17"
        suffix = ".safetensors"
    files = (
        "model_index.json", "feature_extractor/preprocessor_config.json",
        "scheduler/scheduler_config.json", "tokenizer/merges.txt",
        "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "text_encoder/config.json", f"text_encoder/model{suffix}",
        "unet/config.json", f"unet/diffusion_pytorch_model{suffix}",
        "vae/config.json", f"vae/diffusion_pytorch_model{suffix}",
    )
    for filename in files:
        try:
            try:
                cached = hf_hub_download(repo, filename, revision=revision, local_files_only=True)
            except LocalEntryNotFoundError:
                cached = hf_hub_download(repo, filename, revision=revision, token=False)
        except Exception as error:
            cause = error.__cause__ or error
            raise RuntimeError(f"Download failed for {filename}. {type(cause).__name__}: {cause}") from error
        if filename == "model_index.json":
            snapshot = Path(cached).parent
    return str(snapshot)


def load_face_adapter(pipe):
    from huggingface_hub import hf_hub_download

    repo = "h94/IP-Adapter"
    weight = "ip-adapter-plus-face_sd15.safetensors"
    adapter = hf_hub_download(repo, f"models/{weight}", token=False)
    for filename in ("config.json", "model.safetensors"):
        hf_hub_download(repo, f"models/image_encoder/{filename}",
                        revision=Path(adapter).parent.parent.name, token=False)
    pipe.load_ip_adapter(str(Path(adapter).parent), subfolder="", weight_name=weight,
                         image_encoder_folder="image_encoder", local_files_only=True)
    pipe.set_ip_adapter_scale(0.7)


class ModelSlot:
    """Serialize model switches and inference across Streamlit sessions."""

    def __init__(self):
        self.lock = threading.Lock()
        self.refine = False
        self.with_face = False
        self.name = None
        self.pipe = None

    def select(self, name, with_face=False, refine=False):
        import torch
        from diffusers import (DPMSolverMultistepScheduler, StableDiffusionPipeline,
                               StableDiffusionImg2ImgPipeline)

        pipeline_class = StableDiffusionImg2ImgPipeline if refine else StableDiffusionPipeline

        if self.name == name and self.with_face == with_face and self.refine == refine:
            return self.pipe
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Launch the app from your CUDA-enabled PyTorch environment.")
        if name == PHOTO_MODEL and not CHECKPOINT.is_file():
            raise FileNotFoundError(f"Place the Realistic Vision checkpoint at {CHECKPOINT}")

        self.pipe = None
        self.name = None
        gc.collect()
        torch.cuda.empty_cache()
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
                    safety_checker=None,
                    requires_safety_checker=False,
                )
        elif name == PORTRAIT_MODEL:
            pipe = pipeline_class.from_pretrained(
                model_snapshot(name), local_files_only=True, safety_checker=None,
                requires_safety_checker=False, torch_dtype=torch.float16, use_safetensors=True
            )
        elif name == ART_MODEL:
            pipe = pipeline_class.from_pretrained(
                model_snapshot(name), local_files_only=True, variant="fp16",
                torch_dtype=torch.float16, use_safetensors=True,
                safety_checker=None,
                requires_safety_checker=False,
            )
        else:
            pipe = pipeline_class.from_single_file(
                str(CHECKPOINT), torch_dtype=torch.float16, use_safetensors=True,
                safety_checker=None,
                requires_safety_checker=False,
            )
        if name != ART_MODEL:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        if with_face:
            load_face_adapter(pipe)
        gpu_bytes = torch.cuda.get_device_properties(0).total_memory
        if name in HUB_MODELS or gpu_bytes <= 4 * 1024**3:
            pipe.enable_model_cpu_offload()
            self.pipe = pipe
        else:
            self.pipe = pipe.to("cuda")
        self.name = name
        self.refine = refine
        self.with_face = with_face
        return self.pipe


def generate(pipe, prompt, negative, width, height, steps, cfg, seed, model, face=None,
             source=None, strength=0.55, on_progress=None):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if source is None:
        inputs = dict(width=width, height=height)
    else:
        canvas = ImageOps.fit(source, (width, height), method=Image.Resampling.LANCZOS)
        inputs = dict(image=canvas, strength=strength)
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


def saved_settings(image):
    info = image.info
    model = info.get("model")
    if model not in (BASE_MODEL, PHOTO_MODEL, *HUB_MODELS) or not info.get("prompt"):
        return None
    try:
        seed, steps, cfg = int(info["seed"]), int(info["steps"]), float(info["cfg"])
        strength = float(info.get("strength", 0.55))
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    if not (0 <= seed < 2**32 and 20 <= steps <= 100 and 1 <= cfg <= 15
            and 0.1 <= strength <= 1 and all(n in (256, 384, 512) for n in image.size)):
        return None
    return dict(model=model, idea=info["prompt"], negative=info.get("negative_prompt", ""),
                seed=seed, steps=steps, cfg=cfg, style="As written", width=image.width,
                height=image.height, compare=False, strength=strength)
