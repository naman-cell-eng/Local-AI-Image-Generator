# Darkroom

A local image studio for Windows and NVIDIA GPUs, built around an RTX 3050 laptop with 4 GB of VRAM. Choose a model, describe an image in a few words, and click **Generate**. Darkroom renders it on your GPU and saves a PNG with the settings used to make it.

## Run Darkroom

From the project folder, with your existing virtual environment active:

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal. Try *a cyclist in the rain, Hyderabad at dusk*. You can switch models and edit the prompt before pressing **Generate**. The first generation loads the selected pipeline. Subsequent generations reuse it until a different model or reference mode is requested.

## First-time setup

Use Python 3.11 and a CUDA-capable NVIDIA GPU. For a fresh Windows checkout of the Darkroom branch, run:

```powershell
git clone --branch codex/local-generator-benchmark https://github.com/naman-cell-eng/Local-AI-Image-Generator.git
cd Local-AI-Image-Generator
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

Install a CUDA build of PyTorch compatible with your NVIDIA driver, then install the app dependencies. This example uses CUDA 12.8. Other supported wheel combinations are listed in the [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/).

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
python -m streamlit run app.py
```

The CUDA check should print `True`. If it prints `False`, check that the terminal is using the intended virtual environment and CUDA build.

## Choose a model

| Model | Try it for | First use |
| --- | --- | --- |
| Stable Diffusion 1.5 | General text-to-image and baseline comparisons | Uses an existing SD 1.5 cache or downloads the pipeline |
| Realistic Vision V6 | Photographic subjects and scenes | Place the local checkpoint at the path below |
| DreamShaper 8 | Illustration, anime and stylized scenes | Downloads FP16 components and uses its native DEIS scheduler |
| epiCRealism | Portraits, optionally guided by a reference face | Downloads the portrait pipeline and loads the face adapter when a reference is supplied |

Realistic Vision expects this filename relative to `app.py`:

```text
models/checkpoints/realisticVisionV60B1_v60B1VAE.safetensors
```

Allow several GB of disk space for first-use downloads. Downloaded files are reused from the Hugging Face cache. DreamShaper and epiCRealism use CPU offloading to reduce GPU memory demand. Model inference and reference-image processing run locally. The pipelines load with the image safety checker disabled. Model weights have their own licenses.

## Portraits and generation controls

- **Reference face** appears under the prompt when epiCRealism is selected. Upload a cropped, single-face JPG or PNG, describe the scene, and click **Generate**. The first reference-guided run downloads the IP-Adapter face weights and image encoder. The reference guides appearance, so likeness can vary with pose and lighting.
- **Advanced settings** exposes width, height, steps, guidance scale (CFG), seed, prompt style and negative prompt. The default canvas is 512 × 512. Choose **As written** to use your prompt verbatim. A seed of `-1` picks a new seed for each run.
- **Compare 20, 30 and 50 steps** renders three 512 × 512 images using the same prompt and seed. Each result shows generation time and peak GPU memory allocated by PyTorch. Model loading time is excluded.
- **Save PNG** downloads the result from the preview. Darkroom also writes each image to `outputs/` with the final prompt, negative prompt, model, seed, steps, CFG, generation time and peak memory embedded as PNG metadata.

## Repository layout

| Location | Contents |
| --- | --- |
| `app.py` | Streamlit interface, model loading, generation and PNG export |
| `.streamlit/config.toml` | Darkroom theme |
| `prompt_studio/` | Shared negative prompt and the original preset builder |
| `requirements.txt` | Application dependencies, installed after CUDA-enabled PyTorch |
| `extras/examples/` | Terminal and Streamlit learning projects |
| `extras/tools/` | GPU checks, benchmarks and model-cache utilities |
| `extras/archive/` | Earlier app and dependency snapshot |
| `models/checkpoints/`, `outputs/` | Local checkpoints and generated images, excluded from Git |

## Author

**Naman Upadhyay**

Chemical Engineering, BITS Pilani, Hyderabad Campus.
