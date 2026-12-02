import secrets
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

from darkroom_engine import (
    BASE_MODEL, HUB_MODELS, PHOTO_MODEL, PORTRAIT_MODEL, ROOT, STYLES,
    ModelSlot, compose_prompt, generate, read_source, saved_settings,
)
from prompt_studio.negatives import DEFAULT_NEGATIVE_PROMPT


@st.cache_resource
def model_slot():
    return ModelSlot()


def browse_outputs():
    folder = ROOT / "outputs"
    timestamps = {}
    for path in folder.glob("*.png"):
        try:
            timestamps[path] = path.stat().st_mtime
        except FileNotFoundError:
            continue
    paths = sorted(timestamps, key=timestamps.get, reverse=True)
    if not paths:
        st.info("Your saved PNGs will appear here after your first generation.")
        return
    def label(item):
        when = datetime.fromtimestamp(timestamps[item]).strftime("%d %b · %H:%M")
        return f"{when} · {item.stem.removeprefix('image_')[:20]}"

    path = st.selectbox("Saved PNGs · newest first", paths, format_func=label)
    try:
        with Image.open(path) as image:
            if image.width * image.height > 24_000_000:
                st.warning("Choose a PNG of 24 megapixels or smaller.")
                return
            settings = saved_settings(image)
            image.thumbnail((512, 512))
            st.image(image)
    except (OSError, Image.DecompressionBombError) as error:
        st.warning(f"Could not read this PNG: {error}")
        return
    if settings:
        st.caption(f"{settings['model']} · {settings['steps']} steps · seed {settings['seed']}")
        st.text(settings["idea"])
        if st.button("Reuse generation settings"):
            st.session_state.update(settings)
    else:
        st.caption("This PNG has no compatible generation settings.")
    if st.button("Use as starting image"):
        st.session_state["mode"] = "Refine an image"
        st.session_state["starting_path"] = str(path)
        st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1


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
    if st.toggle("Browse saved images"):
        browse_outputs()
    mode = st.radio("Workflow", ["Text to image", "Refine an image"], key="mode")
    model = st.radio("Model", [BASE_MODEL, PHOTO_MODEL, *HUB_MODELS], key="model")
    with st.expander("Advanced settings"):
        width = st.selectbox("Width", [256, 384, 512], index=2, key="width")
        height = st.selectbox("Height", [256, 384, 512], index=2, key="height")
        steps = st.slider("Inference steps", 20, 100, 30, key="steps",
                          help="Try 20 for a quick draft. Use the comparison below to judge extra steps.")
        cfg = st.slider("CFG scale", 1.0, 15.0, 8.5, key="cfg")
        seed_input = st.number_input("Seed (−1 for random)", -1, 2**32 - 1, -1, key="seed")
        style = st.selectbox("Prompt style", list(STYLES), key="style")
        negative = st.text_area("Negative prompt", value=DEFAULT_NEGATIVE_PROMPT, key="negative")
        compare = st.checkbox("Compare 20, 30 and 50 steps at 512 × 512", key="compare")

editor, viewer = st.columns([2, 3], gap="large")
with editor.container(key="compose"):
    user_prompt = st.text_area("Describe your image", height=150, key="idea",
                               placeholder="A cyclist in the rain, Hyderabad at dusk")
    source_file = None
    strength = 0.55
    if mode == "Refine an image":
        source_file = st.file_uploader("Starting image", type=["jpg", "jpeg", "png"],
                                       key=f"source_{st.session_state.get('upload_version', 0)}")
        if source_file is None and st.session_state.get("starting_path"):
            source_file = Path(st.session_state.starting_path)
            st.caption(f"Starting from {source_file.name}")
        strength = st.slider("Change strength", 0.1, 1.0, 0.55, 0.05, key="strength",
                             help="Lower values preserve more of the original composition.")
    reference = None
    if model == PORTRAIT_MODEL and mode == "Text to image":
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
    elif mode == "Refine an image" and source_file is None:
        st.warning("Choose a starting image first.")
    else:
        prompt = compose_prompt(user_prompt, model, style)
        seed = secrets.randbits(32) if seed_input == -1 else seed_input
        slot = model_slot()
        try:
            source = read_source(source_file) if source_file is not None else None
            face = None
            if reference is not None:
                reference.seek(0)
                face = read_source(reference)
                face.thumbnail((768, 768))
            with_face = face is not None
            with slot.lock:
                if slot.name != model or slot.with_face != with_face or slot.refine != (source is not None):
                    with st.spinner(f"Loading {model}…"):
                        slot.select(model, with_face, refine=source is not None)
                with st.spinner("Generating artwork…"):
                    progress = st.progress(0.0, text="Preparing render…")

                    def show_progress(done, total):
                        progress.progress(min(done / total, 1.0), text=f"Denoising · {done}/{total}")

                    batch = []
                    for count in ([20, 30, 50] if compare else [steps]):
                        result = generate(slot.pipe, prompt, negative, 512 if compare else width,
                                          512 if compare else height, count, cfg, seed, model, face,
                                          source, strength, show_progress)
                        batch.append(result)
                        st.session_state.results = batch.copy()
                    progress.empty()
        except Exception as error:
            if type(error).__name__ == "OutOfMemoryError":
                st.error("The GPU ran out of memory. Try 384 × 384 under Advanced settings "
                         "and close other apps that are using the GPU.")
            else:
                st.error(f"{model} · {type(error).__name__}: {error}")

results = [(path, caption) for path, caption in st.session_state.get("results", [])
           if path.is_file()]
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
