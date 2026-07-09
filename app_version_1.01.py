# ==========================================
# IMPORTS
# ==========================================

import streamlit as st
import torch
import time
import os
from diffusers import DPMSolverMultistepScheduler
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

MODELS = {
    "Stable Diffusion 1.5": {
        "type": "pretrained",
        "path": "runwayml/stable-diffusion-v1-5"
    },

    "Realistic Vision V6": {
        "type": "checkpoint",
        "path": "models/checkpoints/realisticVisionV60B1_v60B1VAE.safetensors"
    }
}

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512

MAX_WIDTH = 512
MAX_HEIGHT = 512

OUTPUT_FOLDER = "outputs"

PROMPTS = {

    "Stable Diffusion 1.5": {

        "base":
        "masterpiece, best quality, highly detailed illustration, anime style, beautiful lighting, sharp focus, vibrant colors",

        "negative":
        "photorealistic, realistic, 3d, render, doll, plastic skin, wax skin, bad anatomy, blurry, lowres, watermark, text"

    },

    "Realistic Vision V6": {

        "base":
        "RAW photo, masterpiece, best quality, ultra realistic, professional photography, DSLR, 85mm lens, cinematic lighting, skin pores, sharp focus",

        "negative":
        "anime, cartoon, painting, illustration, blurry, low quality, bad anatomy, watermark, text"

    }

}


# ==========================================
# MODEL LOADER
# ==========================================

@st.cache_resource
def load_model(model_name):

    model = MODELS[model_name]

    if model["type"] == "pretrained":

        pipe = StableDiffusionPipeline.from_pretrained(
            model["path"],
            torch_dtype=torch.float16
        )

    else:
        print(model["path"])
        pipe = StableDiffusionPipeline.from_single_file(
            model["path"],
            torch_dtype=torch.float16,
            use_safetensors=True
        )

    pipe = pipe.to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
    )

    print(pipe.scheduler)
    print(type(pipe.scheduler))


    #pipe.enable_attention_slicing()
    #pipe.enable_vae_slicing()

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

selected_model = st.sidebar.selectbox(
    "Choose Model",
    list(MODELS.keys())
)

pipe = load_model(selected_model)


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

negative_prompt = st.text_area(
    "🚫 Negative Prompt",
    value=PROMPTS[selected_model]["negative"],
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

        final_prompt = PROMPTS[selected_model]["base"] + ", " + prompt

        create_output_folder()

        start_time = time.time()

        with st.spinner("🎨 GPU is generating your artwork..."):

            print("Prompt:", final_prompt)
            print("Negative:", negative_prompt)
            print("Steps:", steps)
            print("CFG:", cfg_scale)
            print("Size:", width, height)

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
