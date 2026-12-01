import gc
import secrets
import threading
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st
from PIL.PngImagePlugin import PngInfo

from prompt_studio import build_prompt
from prompt_studio.negatives import DEFAULT_NEGATIVE_PROMPT
from prompt_studio.presets import CAMERA_PRESETS, DETAIL_PRESETS, LIGHTING_PRESETS, QUALITY_PRESETS


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models/checkpoints/realisticVisionV60B1_v60B1VAE.safetensors"
BASE_MODEL = "Stable Diffusion 1.5"
PHOTO_MODEL = "Realistic Vision V6"
ART_MODEL = "DreamShaper 8"
PORTRAIT_MODEL = "epiCRealism"
HUB_MODELS = {ART_MODEL: "Lykon/dreamshaper-8", PORTRAIT_MODEL: "emilianJR/epiCRealism"}
STYLES = {"Neutral": "", "Anime": "anime illustration", "Photo": "natural photography"}


def portrait_snapshot():
    from huggingface_hub import hf_hub_download

    repo = HUB_MODELS[PORTRAIT_MODEL]
    revision = "6522cf856b8c8e14638a0aaa7bd89b1b098aed17"
    files = (
        "model_index.json", "feature_extractor/preprocessor_config.json",
        "scheduler/scheduler_config.json", "tokenizer/merges.txt",
        "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json", "safety_checker/config.json", "safety_checker/model.safetensors",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    )
    for filename in files:
        try:
            cached = hf_hub_download(repo, filename, revision=revision, token=False)
        except Exception as error:
            cause = error.__cause__ or error
            raise RuntimeError(f"Download failed for {filename}. {type(cause).__name__}: {cause}") from error
        if filename == "model_index.json":
            snapshot = Path(cached).parent
    return str(snapshot)


class ModelSlot:
    """Serialize model switches and inference across Streamlit sessions."""

    def __init__(self):
        self.lock = threading.Lock()
        self.name = None
        self.pipe = None

    def select(self, name):
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

        if self.name == name:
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
                pipe = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16, local_files_only=True
                )
            except OSError:
                pipe = StableDiffusionPipeline.from_pretrained(
                    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
                )
        elif name in HUB_MODELS:
            pipe = StableDiffusionPipeline.from_pretrained(
                portrait_snapshot() if name == PORTRAIT_MODEL else HUB_MODELS[name],
                local_files_only=name == PORTRAIT_MODEL, variant="fp16" if name == ART_MODEL else None,
                torch_dtype=torch.float16, use_safetensors=True
            )
        else:
            pipe = StableDiffusionPipeline.from_single_file(
                str(CHECKPOINT), torch_dtype=torch.float16, use_safetensors=True
            )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        if name in HUB_MODELS:
            pipe.enable_model_cpu_offload()
            self.pipe = pipe
        else:
            self.pipe = pipe.to("cuda")
        self.name = name
        return self.pipe


@st.cache_resource
def model_slot():
    return ModelSlot()


def generate(pipe, prompt, negative, width, height, steps, cfg, seed, model):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image = pipe(prompt, negative_prompt=negative, width=width, height=height,
                 num_inference_steps=steps, guidance_scale=cfg, generator=generator).images[0]
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 1024**3
    metadata = PngInfo()
    for key, value in dict(prompt=prompt, negative_prompt=negative, model=model, seed=seed,
                           steps=steps, cfg=cfg, seconds=seconds, peak_allocated_gib=peak).items():
        metadata.add_text(key, str(value))
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    path = folder / f"image_{uuid4().hex}.png"
    image.save(path, pnginfo=metadata)
    return path, f"{steps} steps · {seconds:.1f} s · {peak:.2f} GiB peak allocated · seed {seed}"


st.set_page_config(page_title="AI Image Generator", layout="wide")
st.title("AI Image Generator")
with st.sidebar:
    st.header("Generation settings")
    model = st.radio("Model", [BASE_MODEL, PHOTO_MODEL, *HUB_MODELS])
    model_status = st.container()
    width = st.selectbox("Width", [256, 384, 512], index=2)
    height = st.selectbox("Height", [256, 384, 512], index=2)
    steps = st.slider("Inference steps", 20, 100, 50)
    cfg = st.slider("CFG scale", 1.0, 15.0, 8.5)
    seed_input = st.number_input("Seed (−1 for random)", -1, 2**32 - 1, -1)

user_prompt = st.text_area("Prompt")
style = st.selectbox("Style", list(STYLES))
with st.expander("Prompt Studio"):
    quality = st.selectbox("Quality", list(QUALITY_PRESETS))
    lighting = st.selectbox("Lighting", list(LIGHTING_PRESETS))
    camera = st.selectbox("Camera", list(CAMERA_PRESETS))
    detail = st.selectbox("Detail", list(DETAIL_PRESETS))
    negative = st.text_area("Negative prompt", value=DEFAULT_NEGATIVE_PROMPT)

slot = model_slot()
with model_status:
    if st.session_state.get("failed_model") == model:
        st.error(st.session_state.load_error)
        if st.button("Retry loading model"):
            del st.session_state.failed_model
            st.rerun()
        st.stop()
    st.session_state.pop("failed_model", None)
    try:
        with slot.lock:
            if slot.name != model:
                with st.spinner(f"Loading {model}…"):
                    slot.select(model)
    except Exception as error:
        st.session_state.failed_model = model
        st.session_state.load_error = f"Could not load {model}. {type(error).__name__}: {error}"
        st.rerun()
    st.success(f"{model} ready")

single = st.button("Generate art", type="primary")
compare = st.button("Compare 20, 30 and 50 steps at 512 × 512")
if single or compare:
    if not user_prompt.strip():
        st.warning("Enter a prompt first.")
    else:
        prompt, negative = build_prompt(user_prompt.strip(), quality, lighting, camera,
                                        detail, use_default_negative=False, custom_negative=negative)
        prompt = ", ".join(filter(None, [prompt, STYLES[style]]))
        seed = secrets.randbits(32) if seed_input == -1 else seed_input
        import torch

        st.session_state.results = []
        try:
            with slot.lock, st.spinner("Generating artwork…"):
                slot.select(model)
                for count in ([20, 30, 50] if compare else [steps]):
                    result = generate(slot.pipe, prompt, negative, 512 if compare else width,
                                      512 if compare else height, count, cfg, seed, model)
                    st.session_state.results.append(result)
        except torch.cuda.OutOfMemoryError:
            st.error("GPU memory ran out. Close other GPU applications or try a smaller image.")
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            st.error(str(error))

results = st.session_state.get("results", [])
if results:
    for column, (path, caption) in zip(st.columns(len(results)), results):
        column.image(str(path), caption=caption)
        column.download_button("Download PNG", path.read_bytes(), file_name=path.name,
                               mime="image/png", key=path.stem)
