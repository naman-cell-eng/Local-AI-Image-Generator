# ==========================================
# IMPORTS
# ==========================================
from prompt_studio import build_prompt
import streamlit as st
import torch
import time
import os

from diffusers import StableDiffusionPipeline
from PIL import Image
from io import BytesIO


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Image Generator",
    page_icon="🎨",
    layout="wide"
)


# ==========================================
# CONSTANTS
# ==========================================

MODEL_ID = "runwayml/stable-diffusion-v1-5"

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512

MAX_WIDTH = 512
MAX_HEIGHT = 512

OUTPUT_FOLDER = "outputs"

BASE_PROMPT = """
masterpiece,
best quality,
highly detailed illustration,
anime style,
beautiful lighting,
sharp focus,
vibrant colors
"""

DEFAULT_NEGATIVE_PROMPT = """
photorealistic,
realistic,
3d,
render,
doll,
plastic skin,
wax skin,
uncanny,
lifeless eyes,
bad anatomy,
deformed face,
extra limbs,
extra fingers,
blurry,
lowres,
watermark,
text,
signature,
worst quality,
low quality
"""


# ==========================================
# MODEL LOADER
# ==========================================

@st.cache_resource
def load_model():

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16
    )

    pipe = pipe.to("cuda")

    def disabled_safety_checker(images, **kwargs):
        return images, [False] * len(images)

    pipe.safety_checker = disabled_safety_checker
    pipe.requires_safety_checker = False

    return pipe


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_gpu_name():

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)

    return "CUDA Not Available"


def get_vram_used():

    if torch.cuda.is_available():

        return round(
            torch.cuda.memory_allocated() / 1024 ** 3,
            2
        )

    return 0


def create_output_folder():

    os.makedirs(
        OUTPUT_FOLDER,
        exist_ok=True
    )


# ==========================================
# LOAD MODEL
# ==========================================

pipe = load_model()


# ==========================================
# PAGE TITLE
# ==========================================

st.title("🎨 AI Image Generator")

st.write(
    "Generate beautiful AI artwork locally using Stable Diffusion and your RTX GPU."
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("⚙ Generation Settings")

    width = st.selectbox(
        "Image Width",
        [256, 384, 512],
        index=2
    )

    height = st.selectbox(
        "Image Height",
        [256, 384, 512],
        index=2
    )

    steps = st.slider(
        "Inference Steps",
        20,
        100,
        50
    )

    cfg_scale = st.slider(
        "CFG Scale",
        1.0,
        15.0,
        8.5
    )

    st.divider()

    st.subheader("🖥 GPU Status")

    st.success(get_gpu_name())

    st.write(
        "VRAM Used: "
        + str(get_vram_used())
        + " GB"
    )


# ==========================================
# MAIN PAGE
# ==========================================

prompt = st.text_area(
    "🎨 Prompt",
    height=150,
    placeholder="Describe the artwork you want to generate..."
)

#---------- ADD ----------

st.divider()

st.subheader("🎨 Prompt Studio")

quality = st.selectbox(
    "Quality",
    ["None", "Best Quality", "Masterpiece", "Ultra Detailed"]
)

lighting = st.selectbox(
    "Lighting",
    ["None", "Soft Light", "Golden Hour", "Studio", "Cinematic", "Neon"]
)

camera = st.selectbox(
    "Camera",
    ["None", "Portrait", "Wide Angle", "Macro", "Close Up"]
)

detail = st.selectbox(
    "Detail",
    ["Normal", "Detailed", "Extreme"]
)

use_default_negative = st.checkbox(
    "Use Recommended Negative Prompt",
    value=True
)

# ---------- END ----------


negative_prompt = st.text_area(
    "🚫 Negative Prompt",
    value=DEFAULT_NEGATIVE_PROMPT,
    height=150
)

generate = st.button(
    "🎨 Generate Art",
    use_container_width=True
)

# ==========================================
# IMAGE GENERATION
# ==========================================

if generate:

    if prompt.strip() == "":

        st.warning("Please enter an artwork description.")

    else:

        # Hardware protection (Project 2)
        if width > MAX_WIDTH:
            width = MAX_WIDTH

        if height > MAX_HEIGHT:
            height = MAX_HEIGHT

        #final_prompt = BASE_PROMPT + ", " + prompt #BEFORE PROMPT STUDIO

        prompt, negative_prompt = build_prompt(
        user_prompt=prompt,
        quality=quality,
        lighting=lighting,
        camera=camera,
        detail=detail,
        use_default_negative=use_default_negative,
        custom_negative=negative_prompt,
        )

        final_prompt = BASE_PROMPT + ", " + prompt

        create_output_folder()

        start_time = time.time()

        with st.spinner("🎨 GPU is generating your artwork..."):

            image = pipe(

                final_prompt,

                negative_prompt=negative_prompt,

                width=width,

                height=height,

                num_inference_steps=steps,

                guidance_scale=cfg_scale

            ).images[0]

        end_time = time.time()

        filename = os.path.join(

            OUTPUT_FOLDER,

            "image_" + str(int(time.time())) + ".png"

        )

        image.save(filename)

        generation_time = round(
            end_time - start_time,
            2
        )

        st.success("✅ Image generated successfully!")

        st.image(
            image,
            caption="Generated Artwork",
            use_container_width=True
        )

        st.info(
            "Generation Time : "
            + str(generation_time)
            + " seconds"
        )

        st.info(
            "Image saved to : "
            + filename
        )

        buffer = BytesIO()

        image.save(
            buffer,
            format="PNG"
        )

        st.download_button(

            label="⬇ Download Image",

            data=buffer.getvalue(),

            file_name="generated_image.png",

            mime="image/png",

            use_container_width=True

        )