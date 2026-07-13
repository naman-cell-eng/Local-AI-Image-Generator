# Prompt Studio

Prompt Studio is a modular prompt enhancement engine for the AI Image Generator. It improves Stable Diffusion prompts by combining preset options with the user's input before image generation.

## Features

- Quality Presets (Best Quality, Masterpiece, Ultra Detailed)
- Lighting Presets (Soft Light, Golden Hour, Studio, Cinematic, Neon)
- Camera Presets (Portrait, Wide Angle, Macro, Close Up)
- Detail Levels (Normal, Detailed, Extreme)
- Recommended Negative Prompt
- Modular and reusable architecture

## Folder Structure

```text
prompt_studio/
│
├── __init__.py
├── builder.py
├── presets.py
├── negatives.py
└── README.md
```

## How It Works

```text
User Prompt
      ↓
Selected Presets
      ↓
Prompt Builder
      ↓
Enhanced Prompt
      ↓
Stable Diffusion
```

## Future Improvements

- Style Presets
- Prompt Templates
- Prompt History
- Prompt Randomizer
- LLM-powered Prompt Expansion