from diffusers import StableDiffusionPipeline

print("Downloading model...")

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

print("Done!")