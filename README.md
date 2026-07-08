# Local AI Image Generator

An end-to-end local AI image generation system built using Stable Diffusion, PyTorch, and Streamlit, optimized to run on consumer-grade GPU hardware.

This repository represents a 2-month deep learning journey — starting from Python fundamentals, moving through image processing and GPU acceleration, and finally combining everything into a complete AI application powered by `app.py`.

**Note:** Projects 1-19 were developed as independent learning projects, each focusing on a specific concept required to build this final AI image generator. Some projects are maintained in separate repositories for better organization and understanding.

---

# Project Development Phases

## Phase 1: Python Foundations (Projects 1 - 5)

* **Project 1: The Input Dashboard**
  Built terminal-based user input systems, layout prompts, image dimension handling, and string processing foundations.

* **Project 2: Hardware Boundary Shield**
  Developed safety conditions to automatically limit image resolution requests and prevent GPU memory overload.

* **Project 3: Code Isolation Package**
  Learned modular programming concepts, separated functional components, and structured project files.

* **Project 4: Script Style Loop Engine**
  Created continuous execution loops that automatically appended style parameters to prompts.

* **Project 5: GitHub Cloud Archive**
  Learned Git version control, repository management, commits, branches, and remote GitHub synchronization.

---

# Phase 2: Virtualization & Image Manipulation (Projects 6 - 10)

* **Project 6: Virtual Sandboxing**
  Created isolated Python environments using virtual environments and implemented secure `.gitignore` practices.

* **Project 7: Persistent History Log**
  Developed file handling systems to store and retrieve previous prompts dynamically.

* **Project 8: External Package Processor**
  Used Pillow (PIL) to analyze image properties, dimensions, and metadata.

* **Project 9: Local Pixel Manipulator**
  Built image transformation functions for resizing, cropping, and canvas manipulation.

* **Project 10: Canvas Watermarker**
  Implemented alpha-channel overlays to apply transparent watermark layers onto generated images.

---

# Phase 3: Core AI Pipeline & Hardware Optimization (Projects 11 - 15)

* **Project 11: CUDA Hardware Connector**
  Verified GPU acceleration using PyTorch and connected AI workloads with NVIDIA CUDA.

* **Project 12: Weight Downloader Sandbox**
  Integrated Hugging Face model downloading and caching systems for Stable Diffusion weights.

* **Project 13: GPU Memory Router**
  Applied FP16 half-precision inference using `torch.float16` to optimize Stable Diffusion for limited VRAM.

* **Project 14: Terminal AI Image Generation**
  Built the complete text-to-image generation pipeline running directly through Python.

* **Project 15: Execution Stress Tester**
  Tested stability, GPU memory handling, and resource cleanup during repeated generations.

---

# Phase 4: Interface Design & Application Integration (Projects 16 - 19)

* **Project 16: Visual Window Drawer**
  Converted terminal workflows into a browser-based interface using Streamlit.

* **Project 17: Interactive Component Setup**
  Added UI controls, buttons, and user input handling.

* **Project 18: Core System Integration**
  Connected Streamlit inputs directly with the Stable Diffusion backend pipeline.

* **Project 19: Final AI Image Generator Application**
  Combined all components into a complete application inside `app.py` with UI feedback and generation status indicators.

---

# Core Application (app.py)

`app.py` is the main entry point and combines all previous concepts into a complete local AI image generation application.

## Key Features

* **Interactive UI**

  * Built using Streamlit components.
  * Provides browser-based controls for prompt input and generation.

* **Real-Time Input Handling**

  * Captures user prompts and converts them into Stable Diffusion generation parameters.

* **GPU Acceleration**

  * Uses PyTorch CUDA support.
  * Runs inference using FP16 precision for improved memory efficiency.

* **AI Image Generation**

  * Uses Hugging Face Diffusers with Stable Diffusion v1.5.
  * Generates images locally without external APIs.

* **Image Processing**

  * Converts generated tensors into displayable images using Pillow.

---

# Technology Stack

### Programming

* Python

### Deep Learning

* PyTorch
* Hugging Face Diffusers
* Transformers

### AI Model

* Stable Diffusion v1.5
  (`runwayml/stable-diffusion-v1-5`)

### Hardware Acceleration

* NVIDIA CUDA
* CUDA-enabled PyTorch

### Interface

* Streamlit

### Image Processing

* Pillow (PIL)

---

# Hardware Optimization Strategy

This project was designed specifically for:

**GPU:** NVIDIA GeForce RTX 3050 Laptop GPU
**VRAM:** 4GB

Optimization techniques used:

* 512×512 resolution limitation
* FP16 half precision inference
* CUDA acceleration
* GPU memory monitoring
* Cache cleanup using PyTorch CUDA utilities

These optimizations allow Stable Diffusion inference to run efficiently on limited consumer hardware.

---

# Installation & Setup

## 1. Clone Repository

```bash
git clone https://github.com/naman-cell-eng/Local-AI-Image-Generator.git

cd Local-AI-Image-Generator
```

---

## 2. Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### macOS/Linux

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run Application

```bash
streamlit run app.py
```

---

# Requirements

Example dependencies:

```txt
torch
torchvision
torchaudio
diffusers
transformers
accelerate
streamlit
Pillow
```

Install the CUDA-enabled PyTorch version according to your GPU configuration from the official PyTorch installation instructions.

---

# Future Improvements

Possible upgrades:

* Better prompt engineering system
* Image history gallery
* Multiple Stable Diffusion models
* Advanced generation controls
* LoRA model support
* Automatic model management
* Deployment optimization

---

# License

This project is created for educational and learning purposes.

# Author

**Naman**

Deep Learning & Generative AI Learning Journey
