import streamlit as st
import torch
from diffusers import StableDiffusionPipeline

model_id = "runwayml/stable-diffusion-v1-5"

@st.cache_resource
def load_model():
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16
    )

    pipe = pipe.to("cuda")

    def disabled_safety_checker(images, **kwargs):
        return images, [False] * len(images)

    pipe.safety_checker = disabled_safety_checker
    pipe.requires_safety_checker = False

    return pipe


pipe = load_model()

st.title("AI Image Generator")

prompt = st.text_input("Describe your artwork")

base_prompt = """
masterpiece, best quality,
highly detailed illustration,
anime style,
beautiful lighting,
sharp focus,
vibrant colors
"""

negative_prompt = """
photorealistic, realistic, 3d, render,
doll, plastic skin, wax skin,
uncanny, lifeless eyes,
bad anatomy, deformed face,
asymmetrical eyes, cross-eyed,
extra limbs, extra fingers,
blurry, lowres,
watermark, text, signature,
worst quality, low quality
"""

if st.button("Generate Art"):

    if prompt != "":

        final_prompt = base_prompt + ", " + prompt

        with st.spinner("GPU processing text elements..."):

            image = pipe(
                final_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=50,
                guidance_scale=8.5
            ).images[0]

        st.success("Image generated successfully!")

        st.image(
            image,
            caption="Generated Artwork",
            use_container_width=True
        )

    else:
        st.warning("Please enter your artwork description.")