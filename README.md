# Project 11: CUDA Hardware Connector

A simple project to verify that PyTorch, CUDA, and Diffusers are correctly installed and configured for GPU-accelerated AI development.

## Technologies

- Python 3.11
- PyTorch
- CUDA
- Diffusers
- NVIDIA RTX 3050

## Files

### main.py
Checks PyTorch and CUDA configuration.

### gpu_test.py
Runs a matrix multiplication on the GPU to verify CUDA acceleration.

### diffusers_check.py
Verifies that the Diffusers library is installed correctly.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
python gpu_test.py
python diffusers_check.py
```

## Sample Output

```text
Torch Version: 2.x.x
CUDA Available: True
GPU Name: NVIDIA GeForce RTX 3050
```

## What I Learned

- Virtual environments
- PyTorch basics
- CUDA setup and GPU detection
- Running computations on a GPU
- Preparing an AI development environment