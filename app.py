import gc
import secrets
import threading
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from prompt_studio.negatives import DEFAULT_NEGATIVE_PROMPT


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
        self.with_face = False
        self.name = None
        self.pipe = None

    def select(self, name, with_face=False):
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

        if self.name == name and self.with_face == with_face:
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
                    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16, local_files_only=True,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
            except OSError:
                pipe = StableDiffusionPipeline.from_pretrained(
                    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
        elif name == PORTRAIT_MODEL:
            pipe = StableDiffusionPipeline.from_pretrained(
                model_snapshot(name), local_files_only=True, safety_checker=None,
                requires_safety_checker=False, torch_dtype=torch.float16, use_safetensors=True
            )
        elif name == ART_MODEL:
            pipe = StableDiffusionPipeline.from_pretrained(
                model_snapshot(name), local_files_only=True, variant="fp16",
                torch_dtype=torch.float16, use_safetensors=True,
                safety_checker=None,
                requires_safety_checker=False,
            )
        else:
            pipe = StableDiffusionPipeline.from_single_file(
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
        self.with_face = with_face
        return self.pipe


@st.cache_resource
def model_slot():
    return ModelSlot()


def generate(pipe, prompt, negative, width, height, steps, cfg, seed, model, face=None):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image = pipe(prompt, negative_prompt=negative, width=width, height=height,
                 num_inference_steps=steps, guidance_scale=cfg, generator=generator, ip_adapter_image=face).images[0]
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


st.set_page_config(page_title="Darkroom · Local image studio", layout="wide")
st.html("""
<style>
[data-testid="stMainBlockContainer"] { max-width: 78rem; padding-top: 3rem; }
h1 { font-family: "Instrument Serif", Georgia, serif; letter-spacing: -.045em;
     font-size: clamp(2.8rem, 6vw, 4.8rem); font-weight: 500; line-height: 1.04; }
.st-key-preview { border: 1px solid #64645e; padding: clamp(.8rem, 2vw, 1.5rem); }
.empty-frame { display: grid; place-items: center; min-height: clamp(12rem, 34vh, 23rem);
    border: 1px dashed #77756f; font: .85rem ui-monospace, monospace; }
.st-key-compose textarea { font-size: 1.05rem; line-height: 1.55; }
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] { padding: 3rem 1rem 2rem; }
}
</style>
""")
st.title("Darkroom")
st.divider()
with st.sidebar:
    st.header("Studio settings")
    model = st.radio("Model", [BASE_MODEL, PHOTO_MODEL, *HUB_MODELS])
    with st.expander("Advanced settings"):
        width = st.selectbox("Width", [256, 384, 512], index=2)
        height = st.selectbox("Height", [256, 384, 512], index=2)
        steps = st.slider("Inference steps", 20, 100, 30,
                          help="Try 20 for a quick draft. Use the comparison below to judge extra steps.")
        cfg = st.slider("CFG scale", 1.0, 15.0, 8.5)
        seed_input = st.number_input("Seed (−1 for random)", -1, 2**32 - 1, -1)
        style = st.selectbox("Prompt style", list(STYLES))
        negative = st.text_area("Negative prompt", value=DEFAULT_NEGATIVE_PROMPT)
        compare = st.checkbox("Compare 20, 30 and 50 steps at 512 × 512")

editor, viewer = st.columns([2, 3], gap="large")
with editor.container(key="compose"):
    user_prompt = st.text_area("Describe your image", height=150,
                               placeholder="A cyclist in the rain, Hyderabad at dusk")
    reference = None
    if model == PORTRAIT_MODEL:
        with st.expander("Reference face (optional)"):
            reference = st.file_uploader("Choose a cropped, single-face portrait", type=["jpg", "jpeg", "png"])
    single = st.button("Generate", type="primary", use_container_width=True)
with viewer.container(key="preview"):
    st.subheader("Preview")
    preview = st.empty()
    if not st.session_state.get("results"):
        preview.html('<div class="empty-frame">Your image will appear here</div>')

if single:
    if not user_prompt.strip():
        st.warning("Enter a prompt first.")
    else:
        prompt = compose_prompt(user_prompt, model, style)
        seed = secrets.randbits(32) if seed_input == -1 else seed_input
        slot = model_slot()
        try:
            face = None
            if reference is not None:
                reference.seek(0)
                with Image.open(reference) as photo:
                    face = ImageOps.exif_transpose(photo).convert("RGB")
                    face.thumbnail((768, 768))
            with_face = face is not None
            with slot.lock:
                if slot.name != model or slot.with_face != with_face:
                    with st.spinner(f"Loading {model}…"):
                        slot.select(model, with_face)
                with st.spinner("Generating artwork…"):
                    batch = []
                    for count in ([20, 30, 50] if compare else [steps]):
                        result = generate(slot.pipe, prompt, negative, 512 if compare else width,
                                          512 if compare else height, count, cfg, seed, model, face)
                        batch.append(result)
                        st.session_state.results = batch.copy()
        except Exception as error:
            st.error(f"{model} · {type(error).__name__}: {error}")

results = st.session_state.get("results", [])
if len(results) == 1:
    path, caption = results[0]
    with preview.container():
        st.image(str(path), caption=caption, use_container_width=True)
        st.download_button("Save PNG", path.read_bytes(), file_name=path.name,
                           mime="image/png", key=path.stem)
elif results:
    preview.caption("Step comparison below")
    for column, (path, caption) in zip(st.columns(len(results)), results):
        column.image(str(path), caption=caption, use_container_width=True)
        column.download_button("Save PNG", path.read_bytes(), file_name=path.name,
                               mime="image/png", key=path.stem)
