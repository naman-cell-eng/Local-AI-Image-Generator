import os
import time
import torch
from diffusers import StableDiffusionPipeline

print("=" * 50)
print("EXECUTION STRESS TESTER")
print("=" * 50)

prompt = input("Enter image prompt: ")

count = int(input("How many images do you want to generate? "))

print("\nLoading Stable Diffusion model...")

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
)

pipe = pipe.to("cuda")

print("Model loaded successfully!\n")

os.makedirs("outputs", exist_ok=True)

start = time.time()

for i in range(count):

    print("Generating image", i + 1, "of", count, "...")

    image = pipe(prompt).images[0]

    filename = "outputs/image_" + str(i + 1) + ".png"

    image.save(filename)

    print("Saved:", filename)
    print()

end = time.time()

print("=" * 50)
print("Stress test completed successfully!")
print("Total images generated:", count)
print("Total time:", round(end - start, 2), "seconds")
print("=" * 50)