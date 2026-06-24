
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
1girl, solo, cute anime girl, moe aesthetic, beautiful expressive eyes, 
blushing, soft smile, highly detailed face, clean lineart, flat shading, 
vibrant colors, kyoto animation style, masterpiece, best quality, 
sharp focus, dynamic lighting, warm atmosphere, digital illustration,bigboobs,tits,nipples,fully naked,hips,pelvic area,waist,full body
"""

negative_prompt = """
photorealistic, realistic, 3d, render, live action, dark, moody, 
bad anatomy, bad hands, deformed face, distorted eyes, mutation, 
extra limbs, lowres, text, error, cropped, worst quality, low quality, 
jpeg artifacts, signature, watermark, blurry
"""

# 4. Generate the image (Now it will bypass the filter)
image = pipe(
    prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=50,
    guidance_scale=7.5
).images[0]

# 5. Save and cleanup
image.save("anime_girl.png")
print("Image saved successfully.")

del pipe
torch.cuda.empty_cache()
print("GPU memory released.")
