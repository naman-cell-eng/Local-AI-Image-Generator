# Darkroom Studio · Local AI Image Generator

Generate, refine and compare images on your Windows laptop. The offline studio runs on your computer and opens in your browser. The existing Streamlit app remains available separately.

## Launch on Windows

Open PowerShell in the project folder. With an existing `venv`, run

```powershell
.\venv\Scripts\python.exe .\studio_server.py
```

This runs the project's Python directly, even when the global Python has no PyTorch. No activation or package installation is needed for a working environment. Keep PowerShell open. Once the terminal prints [http://127.0.0.1:8765](http://127.0.0.1:8765), the studio is ready. Press **Ctrl+C** to stop it.

| Task | PowerShell command |
| --- | --- |
| Check Python, CUDA and libraries without starting a server | `.\venv\Scripts\python.exe .\studio_server.py --check` |
| Start with an environment named `.venv` | `.\.venv\Scripts\python.exe .\studio_server.py` |
| Start from an already activated environment | `python .\studio_server.py` |
| Show command options | `python .\studio_server.py --help` |

If the selected Python fails the runtime check, Studio tries the project's `venv` and `.venv` interpreters. A **Trying** line means a fallback is being tested. Look for the PyTorch version and GPU name to confirm success. The check does not load weights or generate an image.

![Darkroom Studio in dark mode, with the built-in Ember Valley illustration](docs/studio.jpg)

[Light theme screenshot](docs/light.jpg) · [Development status](DEVELOPMENT.md) · [Prompt Studio guide](prompt_studio/README.md)

## Privacy Mode

**Privacy is on by default** in each browser profile. Studio starts on the built-in artwork without requesting your gallery or saved PNGs. Recent images stay hidden, and prompt drafts are no longer saved or restored. Enabling Privacy clears both prompt fields, removes their stored drafts and clears the current input previews. Copy any draft you want to keep first.

Open **Gallery** to search or filter your saved work. Covered cards show timestamps and favorite status. Select one to reveal only that image and its prompt. New generations you start in this tab still appear on the canvas. Refresh the page to hide them again.

The shield button in the header toggles Privacy. Turning it off restores gallery thumbnails and enables prompt saving and automatic display of the latest output on startup. The browser remembers your choice. Privacy Mode controls what appears on screen. Anyone with access to this computer can still open the gallery or read PNG files and their metadata in `outputs/`. Your saved images stay intact.

## Update your existing Windows installation

Close the running server with Ctrl+C. Open PowerShell **inside your existing clone** and run the block below. The checks stop on local changes, a different branch or an unexpected remote. If the check stops, keep your edits and review them before updating.

```powershell
$root = git rev-parse --show-toplevel
if ($LASTEXITCODE -ne 0) { throw "Open PowerShell inside Local-AI-Image-Generator." }
Set-Location -LiteralPath $root
git status --short --branch
if ((git remote get-url origin) -notmatch 'github\.com[:/]naman-cell-eng/Local-AI-Image-Generator(\.git)?$') { throw "Check origin." }
if ((git branch --show-current) -ne 'main') { throw "Expected main. Review your branch first." }
$changes = git status --porcelain
if ($LASTEXITCODE -ne 0 -or $changes) { throw "Review local changes before pulling." }
git pull --ff-only origin main
if ($LASTEXITCODE -ne 0) { throw "Pull failed. No reset or force pull needed." }
$py = if (Test-Path .\venv\Scripts\python.exe) { '.\venv\Scripts\python.exe' } elseif (Test-Path .\.venv\Scripts\python.exe) { '.\.venv\Scripts\python.exe' } else { 'python' }
& $py .\studio_server.py
```

No npm, pip, database migration or model download is needed for an existing working installation with cached model files and configs. Use the Python launch commands above for subsequent sessions. The studio performs no Git fetch. Use the commands above for later updates.

## Use the studio

1. Open [127.0.0.1:8765](http://127.0.0.1:8765) if your browser does not open. Keep the terminal running. Start with Stable Diffusion 1.5, 512 × 512 and 30 steps.
2. Write a prompt or choose **Use prompt** on an inspiration study. The five landscapes are built-in illustrations. Generated images are saved to **Gallery**. Recent images are available when Privacy is off. A blank seed or -1 picks a random seed.
3. Choose a creative preset and open **Prompt Studio** to check the composed text. Set exclusions under **Negative prompt**. Advanced settings include comparisons and Lower VRAM. Comparisons override canvas size and variations. SD-Turbo uses 512 × 512, 1–4 steps and zero guidance.
4. Press **Ctrl+Enter** in the prompt field or use **Generate image**. The timer includes model loading. The percentage tracks denoising across the batch. **Finishing** covers the last decode and PNG save. Cancel requests take effect between denoising steps or after model loading. Decoding and saving an image already in progress can finish. Earlier completed images stay on disk. Click the GPU reading to check memory or unload the model.
5. Search the gallery by prompt, model, seed or filename. Select an image for fullscreen, PNG download, favorites, reuse, refinement or 1.5× polish where supported. To recreate a guided edit, supply the original image, region or face again.
6. Use Ctrl+C in the terminal to stop the server. Closing a browser tab alone leaves it running.

## How it works

The HTML, CSS, JavaScript, SVG icons and canvas illustrations in `studio/` run locally with no build step. Motion follows the system reduced-motion setting. Python's loopback HTTP server in `studio_server.py` serializes renders through the existing ModelSlot. It uses the same prompt builder, float16 pipelines, schedulers, CPU offload and VAE tiling as Streamlit. GPU telemetry comes from nvidia-smi every five seconds while visible.

The gallery reads PNG metadata directly from `outputs/`. Favorites are stored in an automatically created, Git-ignored SQLite file, `.studio.sqlite3`. This browser profile stores the theme, privacy preference, generation controls and any drafts allowed by that preference in local storage. PNGs include prompt and generation data, so review metadata before sharing. Do not expose this single-user server on a network.

## Troubleshooting

**No module named 'torch'** means the Python process could not import PyTorch. GPU telemetry uses a separate program, so the VRAM display can work even when generation fails. Stop the old server with Ctrl+C and restart using the updated command above. If the original working environment lives elsewhere, activate it first. Check the interpreter with

```powershell
.\venv\Scripts\python.exe .\studio_server.py --check
```

Look for the intended Python path and `Environment check passed`. Check which interpreter ran the original Streamlit project before considering package changes.

- **GPU unavailable** means nvidia-smi did not return telemetry. Check your environment with `nvidia-smi` and `.\venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. Substitute `.venv` if that is your environment.
- **Missing weights or configuration**. Use the same Windows account and Hugging Face cache as before. Studio sets offline mode. The table below describes initial provisioning through the classic app. To stay offline, copy any missing files from your own existing installation.
- **Out of memory**. Close other GPU apps and the classic server, turn on Lower VRAM or reduce the canvas. 768 pixels may exceed available memory.
- **Address already in use**. Check the existing tab at the local URL or stop your previous server with Ctrl+C.
- **Older PNG has no settings**. Use it as a starting image. Full reuse requires compatible embedded settings and an available model.

## Classic Streamlit workflow and fresh setup

The instructions below describe the original interface, whose model loaders may download missing assets. For offline Studio use, run `python .\studio_server.py` from your activated environment after setup.

### Choose a model

| Model | Try it for | Weights |
| --- | --- | --- |
| Stable Diffusion 1.5 | A baseline for trying a new prompt | Uses a cached pipeline or downloads it |
| Realistic Vision V6 | Photographic scenes | Requires the local checkpoint below |
| DreamShaper 8 | Illustration and anime | Downloads on first use |
| epiCRealism | Portraits, optionally guided by a cropped face photo | Downloads on first use, with extra weights for face guidance |
| SD-Turbo | Text-to-image drafts at 512 × 512 in 1–4 steps | Downloads about 2.6 GB on first use. [Model card and terms](https://huggingface.co/stabilityai/sd-turbo) |

You can add a full **Stable Diffusion 1.x** `.safetensors` checkpoint to `models/checkpoints/`. Reopen Darkroom and select the file under **Model**. Custom checkpoints work with text-to-image, refinement and region editing. Use a complete SD 1.x checkpoint containing the U-Net, text encoder and VAE. Darkroom may download model configuration files on the first use of a checkpoint.

### Fresh installation on Windows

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

### Try a first generation

Enter *a cyclist crossing a rain-soaked Hyderabad street at dusk*. Choose **DreamShaper 8** for an illustration, or **Realistic Vision V6** for a photograph. Under **Advanced settings**, choose **As written** to keep your wording or select a prompt style. [Prompt Studio guide](prompt_studio/README.md)

Open **Prompt Studio** below the description to add lighting, camera, quality and detail presets. The preview shows the exact positive prompt that Darkroom sends to the selected model.

Start at **512 × 512 and 30 steps**, or choose **SD-Turbo** for a quick draft with a positive prompt. Darkroom warns when a prompt exceeds the loaded model's token budget. For a guided portrait, select **epiCRealism**, upload a cropped single-face photo under **Reference face**, and describe the scene and lighting you want.

Set **Variations** to 2 or 4 to render the same prompt with consecutive seeds, one image at a time. A seed of `-1` picks a random starting seed. Enter a fixed seed to repeat the same sequence. For the four standard models, **Compare 20, 30 and 50 steps at 512 × 512** holds the prompt and seed fixed and varies the step count. In **Text to image**, **Compare with model** holds the composed prompt, seed and canvas fixed while loading each model in turn. An SD-Turbo comparison uses two draft steps and zero guidance.

The progress bar counts denoising steps after model loading. Each result reports render time and peak GPU memory allocated by PyTorch. The PNG in `outputs/` includes the final prompt, model, seed, and sampling settings.

### Refine an image

Select **Refine an image**, upload a JPG or PNG, and describe the result you want. For example, start with a street scene and enter *the same street at dusk, warm lights reflected on wet pavement*. Try **0.35** change strength to preserve the layout or **0.70** to give the prompt more influence. The input is center-cropped to the selected width and height. Each render creates a new PNG.

For a larger version, select **Polish at 768 × 768** on a 512 × 512 result, then click **Generate**. This uses your image as the starting point for another diffusion pass at 1.5× its original dimensions, with 0.30 change strength and **Lower VRAM** enabled. Polishing an SD-Turbo draft selects **DreamShaper 8** for that pass. You can choose one of the other refinement models before generating.

To change just one part of the image, turn on **Edit only a region**. Set the horizontal and vertical ranges until the shaded rectangle covers the part you want to replace. Describe the intended result and click **Generate**. Darkroom keeps the pixels outside the rectangle from the starting canvas and blends the seam inside the edit. Region editing uses the selected refinement model's existing weights.

### GPU memory

Darkroom uses CPU offloading on a 4 GB card and tiles VAE encoding and decoding for larger canvases. **Lower VRAM** offloads smaller model parts and can increase render time. If a 768-pixel render still runs out of memory, try 576 or 512 pixels. Open **GPU and setup** to check CUDA, see free VRAM and unload the cached model.

### Revisit a previous result

Turn on **Browse saved images** in the sidebar. Search by prompt, model, seed or filename and select a PNG from `outputs/` to preview it. **Reuse generation settings** restores the final prompt, negative prompt, model, seed, dimensions, steps and guidance when the PNG contains compatible Darkroom metadata. The style switches to **As written** so the original style is applied only once. **Use as starting image** sends the selected picture into the refinement workflow. Older PNGs without settings can still be used as starting images.

Starting images and optional face references stay on your computer. To repeat a reference-based render, supply the original input again. Models and adapter weights may need internet access on first use.

## How it evolved

1. **Terminal prototype.** I started by checking CUDA access and loading Stable Diffusion 1.5. Once the first prompt produced a PNG, I ran several generations in a row to see how the laptop handled GPU memory. The [GPU checks and stress-test scripts](extras/tools/) are still in the repo.
2. **Streamlit and Prompt Studio.** A browser interface made it easier to adjust settings, preview an image and save it. Realistic Vision V6 introduced local checkpoint loading, while Prompt Studio let me combine lighting, camera and detail presets in a Python script. The [earlier app](extras/archive/previous_app.py) preserves that stage.
3. **Darkroom.** DreamShaper 8 added a model for illustration and epiCRealism added portraits with optional face guidance. Both use CPU offloading to move model components onto the GPU as needed. The step comparison grew out of the original memory tests and now makes the cost of extra steps visible in the app.

Built by **Naman Upadhyay**, Chemical Engineering, BITS Pilani, Hyderabad Campus.
