#  Local AI Image Generator

An end-to-end **local AI image generation application** built using **Python, PyTorch, Hugging Face Diffusers, Stable Diffusion, Streamlit, and NVIDIA CUDA**.

The project is designed to run entirely on consumer hardware without relying on paid APIs or cloud inference services. Images are generated locally using GPU acceleration, allowing complete control over the generation process while maintaining user privacy.

This repository represents a **2-month deep learning journey**—starting from Python fundamentals, progressing through image processing and GPU acceleration, and finally integrating everything into a complete desktop AI application. :contentReference[oaicite:0]{index=0}

---

#  Features

- Local AI image generation
- Stable Diffusion v1.5 support
- Realistic Vision V6 checkpoint support
- Streamlit-based graphical interface
- NVIDIA CUDA GPU acceleration
- FP16 (Half Precision) inference
- Automatic image saving
- Download generated images
- Adjustable image dimensions
- Configurable inference steps
- Adjustable CFG Scale
- Prompt and Negative Prompt support
- VRAM-friendly optimizations
- No external API required
- Runs completely offline after model download

---

#  Supported Models

| Model | Type | Purpose |
|-------|------|---------|
| Stable Diffusion v1.5 | Hugging Face Diffusers | General image generation |
| Realistic Vision V6 | Local `.safetensors` Checkpoint | High-quality photorealistic image generation |

The application is capable of loading either the official Stable Diffusion pipeline or a locally stored checkpoint depending on the selected model.

---

#  What This Project Does

The application allows users to generate AI images locally by entering a text prompt through a browser interface.

Internally the application performs the following steps:

1. Accepts user prompts
2. Applies prompt modifiers
3. Loads the selected AI model
4. Performs GPU inference
5. Generates an image
6. Displays the generated result
7. Saves the image locally
8. Allows downloading the final image

Everything executes locally on the user's GPU.

---

#  Technology Stack

## Programming

- Python

## Deep Learning

- PyTorch
- Hugging Face Diffusers
- Transformers
- Accelerate

## AI Models

- Stable Diffusion v1.5
- Realistic Vision V6

## Interface

- Streamlit

## Image Processing

- Pillow (PIL)

## Hardware Acceleration

- NVIDIA CUDA
- CUDA-enabled PyTorch

---

#  Project Structure

```text
Local-AI-Image-Generator/
│
├── app.py
├── prompt_studio/      # Prompt builder and presets
├── tools/              # GPU checks and model setup
├── examples/           # Learning projects
├── archive/            # Previous app and dependency snapshot
├── requirements.txt
├── README.md
│
├── models/
│   └── checkpoints/
│       └── realisticVisionV60B1_v60B1VAE.safetensors
│
└── outputs/
```

---

#  Hardware Optimization

This application was designed specifically for consumer GPUs with limited VRAM.

Current optimization techniques include:

- FP16 Half Precision
- CUDA Acceleration
- Attention Slicing
- VAE Slicing
- 512×512 default resolution
- GPU Memory Monitoring
- Automatic output saving

These optimizations allow Stable Diffusion to run efficiently even on an RTX 3050 Laptop GPU with only 4 GB of VRAM.

---

#  Example Workflow

```
User Prompt
      │
      ▼
Prompt Processing
      │
      ▼
Load AI Model
      │
      ▼
CUDA GPU Inference
      │
      ▼
Generated Image
      │
      ▼
Display + Save + Download
```

---
#  Development Journey

This repository was not built in a single step.

Instead, it was developed through **19 independent mini-projects**, with each project introducing one major concept required for the final AI image generation application. This progressive approach helped build a strong understanding of Python, image processing, GPU computing, and deep learning before integrating everything into one complete system. :contentReference[oaicite:0]{index=0}

---

#  Development Phases

## Phase 1 — Python Foundations

The first phase focused on building core Python skills and understanding program structure.

Projects completed:

- Input handling and validation
- Hardware safety boundaries
- Modular programming
- Prompt processing
- Git & GitHub fundamentals

---

## Phase 2 — Image Processing & Development Environment

The second phase introduced image manipulation and Python development workflows.

Projects completed:

- Virtual environments
- Prompt history management
- Pillow (PIL)
- Image resizing
- Watermarking

---

## Phase 3 — AI Pipeline & GPU Acceleration

This phase connected Python applications with modern Generative AI libraries.

Key topics learned:

- PyTorch
- CUDA
- Hugging Face Diffusers
- Stable Diffusion
- FP16 inference
- GPU memory optimization
- Local model execution

---

## Phase 4 — Full Application Development

The final phase integrated all previous concepts into a complete desktop AI application.

Major additions included:

- Streamlit interface
- Interactive controls
- Real-time image generation
- Automatic image saving
- GPU status monitoring
- Download support

---

#  AI Models

## Stable Diffusion v1.5

Stable Diffusion v1.5 is the default diffusion model used by the application.

It provides:

- General-purpose image generation
- Anime artwork
- Digital illustrations
- Fantasy artwork
- Concept art
- Stylized images

It is loaded directly through Hugging Face Diffusers.

---

## Realistic Vision V6

Realistic Vision V6 is an enhanced Stable Diffusion checkpoint focused on photorealistic image generation.

Compared to the base model, it generally produces:

- Better skin textures
- Improved facial details
- More natural lighting
- Higher realism
- Better photographic quality

The model is loaded locally from a `.safetensors` checkpoint, allowing completely offline inference after setup.

---

#  Generation Settings

The interface exposes several generation controls.

## Prompt

Describes the image that should be generated.

Example:

```

A futuristic city at sunset, cinematic lighting, ultra detailed

```

---

## Negative Prompt

Describes what should be removed or avoided during generation.

Examples include:

- blurry
- watermark
- text
- low quality
- bad anatomy
- deformed
- extra limbs

Using a good negative prompt usually produces cleaner images.

---

## Inference Steps

Controls how many denoising steps are performed.

Typical values:

| Steps | Result |
|--------|--------|
| 20–25 | Fast generation |
| 28–35 | Balanced quality |
| 40–50 | Higher quality with diminishing returns |

---

## CFG Scale

Controls how strongly the model follows the prompt.

Typical values:

| CFG | Usage |
|------|-------|
| 6–7 | More natural results |
| 7–9 | Balanced |
| 10+ | Strong prompt adherence but may introduce artifacts |

---

## Image Resolution

The current application is optimized for:

```
512 × 512
```

This resolution provides the best balance between image quality and VRAM usage on consumer GPUs.

---

#  Hardware Requirements

Minimum:

- Windows 10 / 11
- Python 3.11+
- NVIDIA GPU
- CUDA-enabled PyTorch
- 4 GB VRAM

Recommended:

- RTX 3050 Laptop GPU or better
- 8 GB+ RAM
- SSD Storage

---

#  Performance

Typical generation performance on an RTX 3050 Laptop GPU:

| Setting | Approximate Time |
|----------|-----------------:|
| 20 Steps | ~8–12 seconds |
| 30 Steps | ~12–18 seconds |
| 50 Steps | ~20–30 seconds |

Generation time depends on GPU, model, and prompt complexity.

---
#  Installation

## 1. Clone the Repository

```bash
git clone https://github.com/naman-cell-eng/Local-AI-Image-Generator.git
cd Local-AI-Image-Generator
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Install CUDA-enabled PyTorch

Install the correct PyTorch build for your CUDA version from the official PyTorch website.

Example:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

---

## 5. Download the Models

### Stable Diffusion v1.5

The application downloads the model automatically from Hugging Face the first time it is used.

---

### Realistic Vision V6

Download the `.safetensors` checkpoint and place it inside:

```text
models/
└── checkpoints/
    └── realisticVisionV60B1_v60B1VAE.safetensors
```

---

## 6. Launch the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

---

#  Using the Application

1. Launch the application.
2. Select the AI model.
3. Enter a prompt.
4. (Optional) Modify the negative prompt.
5. Choose image dimensions.
6. Adjust inference steps.
7. Set the CFG Scale.
8. Click **Generate Art**.
9. Wait for image generation.
10. Download or save the generated image.

---

#  Prompt Engineering Tips

A good prompt generally contains:

- Subject
- Environment
- Lighting
- Camera
- Quality descriptors

Example:

```text
A futuristic cyberpunk street at night, neon lights, rain, cinematic lighting, ultra detailed, masterpiece, 8k, highly detailed
```

---

A good negative prompt helps remove unwanted artifacts.

Example:

```text
blurry, low quality, watermark, text, bad anatomy, deformed, extra fingers, extra limbs, cropped, duplicate
```

---

#  Output

Generated images are automatically saved inside:

```text
outputs/
```

Every generated image receives a unique filename based on the current timestamp.

---

#  Current Optimizations

The application currently includes:

- CUDA GPU acceleration
- FP16 inference
- Attention slicing
- VAE slicing
- Local checkpoint loading
- Automatic output saving
- Streamlit caching
- GPU memory monitoring
- VRAM-safe image resolution
- Offline image generation after setup

These optimizations allow efficient image generation even on GPUs with limited VRAM.

---

#  Future Roadmap

Planned improvements include:

- Image-to-Image generation
- Inpainting support
- ControlNet integration
- LoRA support
- SDXL support
- Multiple checkpoint management
- Image history gallery
- Prompt templates
- Seed control
- Batch image generation
- Scheduler selection
- ESRGAN upscaling
- Metadata viewer
- Performance benchmarking
- Dark mode UI
- Better model management
- Plugin architecture

---

#  Contributing

Suggestions, improvements, and bug reports are always welcome.

If you have ideas for improving the application, feel free to open an issue or submit a pull request.

---

#  License

This project is intended for educational and learning purposes.

Please ensure that any AI models used with this project comply with their respective licenses.

---

# ‍ Author

**Naman Upadhyay**

Chemical Engineering Undergraduate at **BITS Pilani, Hyderabad Campus**

Passionate about Deep Learning, Generative AI, Computer Vision, and building AI applications from scratch.

---

## ⭐ If you found this project interesting, consider giving it a star!

It helps support the project and encourages future development.
---

#  Learning Outcomes

This project was much more than building an AI image generator. It served as a practical introduction to modern AI application development and software engineering.

Throughout the development process, I gained hands-on experience with:

- Python application development
- Git and GitHub version control
- Virtual environments
- Image processing with Pillow
- PyTorch fundamentals
- CUDA GPU acceleration
- Hugging Face Diffusers
- Stable Diffusion pipelines
- Local checkpoint loading (`.safetensors`)
- Streamlit application development
- GPU memory optimization
- Prompt engineering
- Debugging and problem solving
- Organizing a real-world software project

Every feature in this repository was implemented as part of a structured learning journey, gradually progressing from basic Python programs to a complete AI-powered desktop application.

---

# ️ Known Limitations

Current limitations of the project include:

- Optimized primarily for 512 × 512 image generation.
- Limited by the VRAM available on consumer GPUs.
- Supports text-to-image generation only.
- No seed control in the current version.
- No batch image generation.
- No Image-to-Image or Inpainting support.
- Some checkpoints may require different prompt styles for optimal results.

These limitations are planned to be addressed in future versions.

---

#  Version History

## Version 1.0

- Stable Diffusion v1.5 integration
- Local GPU inference
- Streamlit interface
- Prompt and Negative Prompt support
- Automatic image saving
- Download functionality
- CUDA acceleration

### Version 1.1

- Added support for Realistic Vision V6 checkpoints
- Local `.safetensors` model loading
- Multiple model support
- Improved prompt presets
- GPU memory optimizations
- Attention slicing
- VAE slicing
- Better generation settings
- Cleaner project structure

Future releases will focus on expanding model support and introducing advanced generation features.

---

#  Acknowledgements

This project would not have been possible without the open-source AI community.

Special thanks to:

- Hugging Face
- Stability AI
- PyTorch
- Streamlit
- The creators of Realistic Vision V6
- All contributors to the Diffusers ecosystem

Their tools and research made this learning journey possible.

---

##  Final Note

This repository represents my first complete end-to-end AI application.

From writing simple Python scripts to running Stable Diffusion locally on my GPU, every stage of development helped me better understand deep learning, software engineering, and AI deployment.

While there is still a lot to learn, this project marks an important milestone in my journey toward building larger and more advanced AI systems.

Thank you for visiting this repository. I hope you find it useful, and I welcome any feedback or suggestions for improvement.

---