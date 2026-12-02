# Local AI Image Generator

I built this project to generate images locally on my RTX 3050 laptop GPU with 4 GB of VRAM. It started as a Python script that turned a text prompt into a PNG. The latest version, **Darkroom**, is a Streamlit app with four models for general images, photography, illustration and portraits.

The original generator is on `main`. [Open the Darkroom branch](https://github.com/naman-cell-eng/Local-AI-Image-Generator/tree/codex/local-generator-benchmark) for the four-model app.

## How it evolved

1. **First image in the terminal.** After learning Python and image processing with Pillow, I checked CUDA access, loaded Stable Diffusion 1.5 with Hugging Face Diffusers, and ran repeated generations to see how GPU memory behaved.
2. **From script to app.** A Streamlit interface made it possible to enter prompts, change image size and inference steps, and preview and save the result. Realistic Vision V6 added a local checkpoint for photography. Prompt Studio added presets for lighting, camera and detail.
3. **Darkroom.** DreamShaper 8 added a choice for illustration and anime. epiCRealism added portrait generation with an optional reference face. Both use CPU offloading to reduce GPU memory use.

## What you can do in Darkroom

| Model | What to try |
| --- | --- |
| Stable Diffusion 1.5 | Generate a baseline image to compare with the other models. |
| Realistic Vision V6 | Turn a scene description into a photograph. |
| DreamShaper 8 | Render the same scene as an illustration or anime frame. |
| epiCRealism | Describe a portrait, optionally adding a cropped face photo to guide the likeness. |

To see what extra inference steps buy you, Darkroom can render the same prompt and seed at **20, 30 and 50 steps** at 512 × 512. Each result shows render time and peak GPU memory allocated by PyTorch. Saved PNGs in `outputs/` include the prompt, model, seed and generation settings.

## Run Darkroom on Windows

From an existing clone, with your Python 3.11 environment active and CUDA-enabled PyTorch installed, run the following commands.

```powershell
git fetch origin
git switch codex/local-generator-benchmark
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Stable Diffusion 1.5, DreamShaper 8 and epiCRealism download their weights on first use if needed. Realistic Vision V6 uses a local checkpoint. [First-time setup and checkpoint location](https://github.com/naman-cell-eng/Local-AI-Image-Generator/blob/codex/local-generator-benchmark/README.md#first-time-setup)

Built by **Naman Upadhyay**, Chemical Engineering, BITS Pilani, Hyderabad Campus.
