import secrets
from datetime import datetime
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from darkroom_engine import (
    ART_MODEL, CHECKPOINT, DIMENSIONS, MODELS, POLISH_DIMENSIONS, PORTRAIT_MODEL, ROOT,
    SEED_LIMIT, STYLES, TURBO_MODEL,
    LOCAL_MODEL_PREFIX, ModelSlot, compose_prompt, generate, image_canvas, local_checkpoints,
    prompt_overflow, read_source, region_mask, saved_settings,
)
from prompt_studio import build_prompt
from prompt_studio.negatives import DEFAULT_NEGATIVE_PROMPT
from prompt_studio.presets import CAMERA_PRESETS, DETAIL_PRESETS, LIGHTING_PRESETS, QUALITY_PRESETS


@st.cache_resource
def model_slot():
    return ModelSlot()


def select_starting_image(path, polish_size=None):
    if not path.is_file():
        st.session_state["source_error"] = "That PNG is no longer in the output folder."
        return
    if polish_size:
        try:
            with Image.open(path) as image:
                settings = saved_settings(image)
        except OSError:
            st.session_state["source_error"] = "Darkroom could not read that PNG."
            return
        if settings:
            st.session_state.update(settings)
        width, height = polish_size
        st.session_state.update(width=width, height=height, strength=0.30, compare=False,
                                variations=1, low_vram=True)
    st.session_state["mode"] = "Refine an image"
    st.session_state["starting_path"] = str(path)
    st.session_state["edit_region"] = False
    st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1
    if st.session_state.get("model") == TURBO_MODEL:
        st.session_state["model"] = ART_MODEL


def polish_button(path, size, key):
    width, height = size
    if width in POLISH_DIMENSIONS and height in POLISH_DIMENSIONS:
        target = POLISH_DIMENSIONS[width], POLISH_DIMENSIONS[height]
        st.button(f"Polish at {target[0]} × {target[1]}", key=key,
                  on_click=select_starting_image, args=(path, target))


@st.cache_data(max_entries=1024, show_spinner=False)
def searchable_png_text(path, modified_ns):
    terms = [path.stem]
    try:
        with Image.open(path) as image:
            terms.extend(str(image.info.get(field, "")) for field in ("prompt", "model", "seed"))
    except (OSError, Image.DecompressionBombError):
        pass
    return " ".join(terms).casefold()


def browse_outputs():
    folder = ROOT / "outputs"
    timestamps = {}
    for path in folder.glob("*.png"):
        try:
            timestamps[path] = path.stat().st_mtime_ns
        except FileNotFoundError:
            continue
    paths = sorted(timestamps, key=timestamps.get, reverse=True)
    if not paths:
        st.info("Your saved PNGs will appear here after your first generation.")
        return

    terms = st.text_input("Find by prompt, model, seed or filename", key="gallery_search").casefold().split()
    if terms:
        matches = []
        for path in paths:
            description = searchable_png_text(path, timestamps[path])
            if all(term in description for term in terms):
                matches.append(path)
        paths = matches
        if not paths:
            st.info("No saved images match your search.")
            return

    def label(item):
        when = datetime.fromtimestamp(timestamps[item] / 1e9).strftime("%d %b · %H:%M")
        return f"{when} · {item.stem.removeprefix('image_')[:20]}"

    path = st.selectbox("Saved PNGs · newest first", paths, format_func=label)
    try:
        with Image.open(path) as image:
            if image.width * image.height > 24_000_000:
                st.warning("Choose a PNG of 24 megapixels or smaller.")
                return
            settings = saved_settings(image)
            size = image.size
            image.thumbnail((512, 512))
            st.image(image)
    except (OSError, Image.DecompressionBombError) as error:
        st.warning(f"Could not read this PNG: {error}")
        return
    if settings:
        steps = settings.get("steps", settings.get("turbo_steps"))
        st.caption(f"{settings['model']} · {steps} steps · seed {settings['seed']}")
        st.text(settings["idea"])
        if st.button("Reuse generation settings", key="reuse_saved"):
            st.session_state.update(settings)
            if settings["model"] == TURBO_MODEL:
                st.session_state["mode"] = "Text to image"
    else:
        st.caption("This PNG has no compatible generation settings.")
    st.button("Use as starting image", key="refine_saved",
              on_click=select_starting_image, args=(path,))
    polish_button(path, size, key="polish_saved")


def show_gpu():
    try:
        import torch
    except ImportError:
        st.error("PyTorch is missing from this environment. Use the Windows setup in the README.")
        return
    if not torch.cuda.is_available():
        st.error(f"CUDA is unavailable in PyTorch {torch.__version__}. Check your NVIDIA driver "
                 "and launch with the CUDA-enabled project environment.")
        return
    free, total = torch.cuda.mem_get_info(0)
    st.write(torch.cuda.get_device_name(0))
    st.caption(f"{free / 1024**3:.2f} of {total / 1024**3:.2f} GiB VRAM free · PyTorch {torch.__version__}")
    st.caption("Realistic Vision checkpoint found." if CHECKPOINT.is_file()
               else "Realistic Vision checkpoint missing. See the README for its file path.")
    st.caption(f"Additional local checkpoints found: {len(local_checkpoints())}.")
    slot = model_slot()
    with slot.lock:
        if slot.name and st.button("Unload model", help="Free the GPU memory used by Darkroom."):
            slot.clear()
            st.success("Model unloaded.")


def region_controls(source_file, size):
    st.caption("The shaded part of the starting image will be edited.")
    left, right = st.slider("Horizontal range (%)", 0, 100, (25, 75), step=5)
    top, bottom = st.slider("Vertical range (%)", 0, 100, (25, 75), step=5)
    box = (left, top, right, bottom)
    try:
        if not isinstance(source_file, Path):
            source_file.seek(0)
        canvas = image_canvas(read_source(source_file), size)
        mask = region_mask(size, box)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        st.warning(str(error))
        return None
    overlay = Image.new("RGB", size, "#E3A87F")
    preview = Image.composite(Image.blend(canvas, overlay, 0.45), canvas, mask)
    preview.thumbnail((512, 512))
    st.image(preview, caption="Edit region")
    return box


st.set_page_config(page_title="Darkroom · Local image studio", layout="wide")
st.html("""
<style>
[data-testid="stMainBlockContainer"] { max-width: 78rem; padding-top: 3rem; }
h1 { font-family: "Instrument Serif", Georgia, serif; letter-spacing: -.045em;
     font-size: clamp(2.8rem, 6vw, 4.8rem); font-weight: 500; line-height: 1.04; }
.st-key-preview { border: 1px solid #64645e; padding: clamp(.8rem, 2vw, 1.5rem); }
.st-key-preview [data-testid="stImage"] { margin-bottom: .35rem; }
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
    if st.toggle("Browse saved images", key="library"):
        browse_outputs()
    mode = st.radio("Workflow", ["Text to image", "Refine an image"], key="mode")
    if mode == "Refine an image" and st.session_state.get("model") == TURBO_MODEL:
        st.session_state["model"] = ART_MODEL
    models = (*MODELS, *local_checkpoints())
    if mode == "Refine an image":
        models = tuple(name for name in models if name != TURBO_MODEL)
    selected = st.session_state.get("model")
    if selected and selected not in models:
        st.session_state["model"] = MODELS[0]
        if selected.startswith(LOCAL_MODEL_PREFIX):
            st.warning("The selected local checkpoint is missing from the models folder.")
    model = st.radio("Model", models, key="model")
    turbo = model == TURBO_MODEL
    with st.expander("Advanced settings"):
        if turbo:
            width, height, cfg, negative, compare = 512, 512, 0.0, "", False
            steps = st.slider("Draft steps", 1, 4, 2, key="turbo_steps")
            st.caption("SD-Turbo drafts at 512 × 512 using the positive prompt.")
        else:
            width = st.selectbox("Width", DIMENSIONS, index=2, key="width")
            height = st.selectbox("Height", DIMENSIONS, index=2, key="height")
            steps = st.slider("Inference steps", 20, 100, 30, key="steps",
                              help="Try 20 for a draft or compare step counts below.")
            cfg = st.slider("CFG scale", 1.0, 15.0, 8.5, key="cfg")
            negative = st.text_area("Negative prompt", value=DEFAULT_NEGATIVE_PROMPT, key="negative")
            compare = st.checkbox("Compare 20, 30 and 50 steps at 512 × 512", key="compare")
        seed_input = st.number_input("Seed (−1 for random)", -1, SEED_LIMIT - 1, -1, key="seed")
        style = st.selectbox("Prompt style", list(STYLES), key="style")
        second_model = None
        if mode == "Text to image" and not (turbo or compare):
            second_model = st.selectbox(
                "Compare with model", [None, *(name for name in models if name != model)],
                format_func=lambda value: value or "Off",
                help="Compare models at 512 × 512 using the same prompt and seed.",
            )
        variations = st.selectbox("Variations", [1, 2, 4], disabled=compare or second_model is not None,
                                  key="variations",
                                  help="Render one at a time, using a different seed for each image.")
        low_vram = st.toggle("Lower VRAM", key="low_vram",
                             help="Moves smaller parts of the model through the GPU. Rendering takes longer.")
    if st.toggle("GPU and setup"):
        show_gpu()

editor, viewer = st.columns([2, 3], gap="large")
with editor.container(key="compose"):
    if message := st.session_state.pop("source_error", None):
        st.warning(message)
    user_prompt = st.text_area("Describe your image", height=150, key="idea",
                               placeholder="A cyclist in the rain, Hyderabad at dusk")
    with st.expander("Prompt Studio"):
        lighting_col, camera_col = st.columns(2)
        lighting = lighting_col.selectbox("Lighting", list(LIGHTING_PRESETS), key="lighting")
        camera = camera_col.selectbox("Camera", list(CAMERA_PRESETS), key="camera")
        quality_col, detail_col = st.columns(2)
        quality = quality_col.selectbox("Quality", list(QUALITY_PRESETS), key="quality")
        detail = detail_col.selectbox("Detail", list(DETAIL_PRESETS), key="detail")
        prompt = ""
        if user_prompt.strip():
            prompt, _ = build_prompt(compose_prompt(user_prompt, model, style),
                                     quality, lighting, camera, detail, use_default_negative=False)
            st.code(prompt, language=None, wrap_lines=True)
    source_file = None
    edit_box = None
    edit_region = False
    strength = 0.55
    if mode == "Refine an image":
        source_file = st.file_uploader("Starting image", type=["jpg", "jpeg", "png"],
                                       key=f"source_{st.session_state.get('upload_version', 0)}")
        if source_file is None and st.session_state.get("starting_path"):
            source_file = Path(st.session_state.starting_path)
            st.caption(f"Starting from {source_file.name}")
            if st.button("Clear starting image"):
                del st.session_state["starting_path"]
                st.rerun()
        strength = st.slider("Change strength", 0.1, 1.0, 0.55, 0.05, key="strength",
                             help="Lower values preserve more of the original composition.")
        if source_file is not None:
            edit_region = st.toggle("Edit only a region", key="edit_region")
            if edit_region:
                edit_box = region_controls(source_file, (512, 512) if compare else (width, height))
    reference = None
    if model == PORTRAIT_MODEL and mode == "Text to image" and not second_model:
        with st.expander("Reference face (optional)"):
            reference = st.file_uploader("Choose a cropped, single-face portrait", type=["jpg", "jpeg", "png"])
    single = st.button("Generate", type="primary", use_container_width=True,
                       disabled=edit_region and edit_box is None)
with viewer.container(key="preview"):
    st.subheader("Preview")
    preview = st.empty()
    if not st.session_state.get("results"):
        preview.html('<div class="empty-frame">Your image will appear here</div>')

if single:
    if not user_prompt.strip():
        st.warning("Enter a prompt first.")
    elif mode == "Refine an image" and source_file is None:
        st.warning("Choose a starting image first.")
    else:
        seed = secrets.randbelow(SEED_LIMIT) if seed_input == -1 else seed_input
        caption = "Prompt variations"
        if compare:
            caption = "Step comparison"
            width, height = 512, 512
            runs = [(model, count, seed) for count in (20, 30, 50)]
        elif second_model:
            caption = "Model comparison"
            width, height = 512, 512
            other_steps = 2 if second_model == TURBO_MODEL else steps
            runs = [(model, steps, seed), (second_model, other_steps, seed)]
        else:
            runs = [(model, steps, (seed + offset) % SEED_LIMIT) for offset in range(variations)]
        slot = model_slot()
        with_face = False
        refine = False
        try:
            if source_file is not None and not isinstance(source_file, Path):
                source_file.seek(0)
            source = read_source(source_file) if source_file is not None else None
            face = None
            if reference is not None:
                reference.seek(0)
                face = read_source(reference)
                face.thumbnail((768, 768))
            with_face = face is not None
            refine = source is not None
            inpaint = edit_box is not None
            with slot.lock:
                progress = st.progress(0.0, text="Preparing render…")
                before = None
                if source is not None:
                    before = image_canvas(source, (width, height))
                    before.thumbnail((512, 512))
                try:
                    batch = []
                    for run, (run_model, count, run_seed) in enumerate(runs, start=1):
                        if not slot.matches(run_model, with_face, refine, low_vram, inpaint):
                            with st.spinner(f"Loading {run_model}…"):
                                slot.select(run_model, with_face, refine, low_vram, inpaint)
                        run_cfg = 0.0 if run_model == TURBO_MODEL else cfg
                        if run == 1 or second_model:
                            for label, used, limit in prompt_overflow(slot.pipe.tokenizer, prompt,
                                                                       negative, run_cfg):
                                st.warning(f"{run_model} · {label} uses {used} tokens including "
                                           f"special tokens. The model reads the first {limit}.")

                        def show_progress(done, total):
                            fraction = (run - 1 + done / total) / len(runs)
                            progress.progress(min(fraction, 1.0),
                                              text=f"Image {run}/{len(runs)} · Denoising {done}/{total}")

                        path, metrics = generate(slot.pipe, prompt, negative, width, height, count, run_cfg,
                                                 run_seed, run_model, face, source, strength, show_progress,
                                                 edit_box=edit_box)
                        batch.append((path, f"{run_model} · {metrics}"))
                        st.session_state.results = batch.copy()
                        st.session_state["result_caption"] = caption
                        st.session_state["before_image"] = before
                except Exception as error:
                    if type(error).__name__ == "OutOfMemoryError" and slot.pipe is not None:
                        # Drop the failed pipeline while we still hold its lock.
                        slot.clear()
                    raise
                finally:
                    progress.empty()
        except Exception as error:
            if type(error).__name__ == "OutOfMemoryError":
                st.error("The GPU ran out of memory. Turn on Lower VRAM or choose a smaller canvas.")
            else:
                st.error(f"{type(error).__name__}: {error}")

def show_result(path, caption):
    try:
        with Image.open(path) as image:
            size = image.size
        data = path.read_bytes()
    except OSError as error:
        st.warning(f"Could not open this result: {error}")
        return
    st.image(BytesIO(data), caption=caption, width="stretch")
    st.download_button("Save PNG", data, file_name=path.name, mime="image/png", key=path.stem)
    st.button("Use as starting image", key=f"refine_{path.stem}",
              on_click=select_starting_image, args=(path,))
    polish_button(path, size, key=f"polish_{path.stem}")


results = [(path, caption) for path, caption in st.session_state.get("results", [])
           if path.is_file()]
if len(results) == 1:
    with preview.container():
        if before := st.session_state.get("before_image"):
            result_tab, source_tab = st.tabs(["Result", "Starting image"])
            with result_tab:
                show_result(*results[0])
            with source_tab:
                st.image(before)
        else:
            show_result(*results[0])
elif results:
    with preview.container():
        st.caption(st.session_state.get("result_caption", "Renders"))
        for index in range(0, len(results), 2):
            for column, result in zip(st.columns(2), results[index:index + 2]):
                with column:
                    show_result(*result)
