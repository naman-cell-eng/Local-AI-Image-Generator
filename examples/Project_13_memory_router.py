
import torch
from diffusers import StableDiffusionPipeline

model_id = "runwayml/stable-diffusion-v1-5"

# 1. Load the pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

# 2. DISABLE THE SAFETY CHECKER HERE (Before generation)
def disabled_safety_checker(images, **kwargs):
    return images, [False] * len(images)

pipe.safety_checker = disabled_safety_checker
pipe.requires_safety_checker = False

# Check VRAM allocation
vram = torch.cuda.memory_allocated() / 1024**3
print(f"VRAM Used: {vram:.2f} GB")

# 3. Set up your prompts
prompt = """
masterpiece, best quality,
1girl, solo, anime girl,
cute, expressive face,
large detailed eyes,
detailed irises, eye shine,
natural smile, soft blush,
slightly messy hair,
anime proportions,
kyoto animation style,
beautiful anime girl,
feminine face,
cute girl,
clean lineart,
vibrant colors,
warm lighting,
upper body portrait,
highly detailed illustration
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

# 4. Generate the image (Now it will bypass the filter)
image = pipe(
    prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=50,
    guidance_scale=8.5
).images[0]

# 5. Save and cleanup
image.save("anime_girl.png")
print("Image saved successfully.")

del pipe
torch.cuda.empty_cache()
print("GPU memory released.")
