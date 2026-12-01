import os
import time
import torch
from diffusers import StableDiffusionPipeline

print("=" * 50)
print("TERMINAL AI IMAGE GENERATOR")
print("=" * 50)

# Get prompt from user
prompt = input("Enter your image prompt: ")

print("\nLoading Stable Diffusion model...")

# Load model
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
)

# Move model to GPU
pipe = pipe.to("cuda")

print("Model loaded successfully!")
print("Generating image...\n")

start_time = time.time()

# Generate image
image = pipe(prompt).images[0]

end_time = time.time()

# Create output folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)

# Create filename
filename = "outputs/image_" + str(int(time.time())) + ".png"

# Save image
image.save(filename)

print("Image generated successfully!")
print("Image saved as: " + filename)
print("Generation time:", round(end_time - start_time, 2), "seconds")