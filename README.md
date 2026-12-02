# Darkroom · Local AI Image Generator

Darkroom turns a text prompt into a PNG on your own NVIDIA GPU. I built it around an RTX 3050 laptop with 4 GB of VRAM, using Streamlit, PyTorch and Hugging Face Diffusers. Type a scene, choose a model and click **Generate**. The app loads the selected model on the first generation.

## Choose a model

| Model | Try it for | Weights |
| --- | --- | --- |
| Stable Diffusion 1.5 | A baseline for trying a new prompt | Uses a cached pipeline or downloads it |
| Realistic Vision V6 | Photographic scenes | Requires the local checkpoint below |
| DreamShaper 8 | Illustration and anime | Downloads on first use |
| epiCRealism | Portraits, optionally guided by a cropped face photo | Downloads on first use, with extra weights for face guidance |

## Run on Windows

If your project environment is already active, run `python -m streamlit run app.py`. For a fresh install, use Python 3.11 and an NVIDIA driver that supports the CUDA build of PyTorch you install. The example below uses CUDA 12.8.

```powershell
git clone https://github.com/naman-cell-eng/Local-AI-Image-Generator.git
cd Local-AI-Image-Generator
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Allow several GB for model downloads. To use Realistic Vision V6, place its checkpoint at `models/checkpoints/realisticVisionV60B1_v60B1VAE.safetensors` inside the project folder.

## Try a first generation

Enter *a cyclist crossing a rain-soaked Hyderabad street at dusk*. Choose **DreamShaper 8** for an illustration, or **Realistic Vision V6** for a photograph. Under **Advanced settings**, choose **As written** to keep your wording or select a prompt style. [Prompt Studio guide](prompt_studio/README.md)

To see how inference steps affect the result, select **Compare 20, 30 and 50 steps at 512 × 512**. Darkroom holds the prompt and seed fixed and reports render time and peak GPU memory for each image. It saves PNGs to `outputs/` with the final prompt, model, seed and generation settings embedded.

## How it evolved

The first terminal scripts checked CUDA, loaded Stable Diffusion 1.5 and tested repeated generations. The Streamlit app added previews and PNG downloads, then Realistic Vision V6 and Prompt Studio’s lighting, camera and detail presets. Darkroom added DreamShaper 8, epiCRealism with optional face guidance, and CPU offloading for those two models. The [earlier app](extras/archive/previous_app.py) and [small working examples](extras/examples/) trace that progression.

Built by **Naman Upadhyay**, Chemical Engineering, BITS Pilani, Hyderabad Campus.
