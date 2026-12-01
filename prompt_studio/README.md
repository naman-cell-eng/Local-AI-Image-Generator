# Prompt Studio

Darkroom uses the default negative prompt from `negatives.py`. The active app composes its short prompt in `app.py`, where the **Auto**, **As written**, **Anime**, and **Photo** options are defined.

The original preset builder is available as `prompt_studio.build_prompt`. It uses the quality, lighting, camera and detail presets in `presets.py` and returns a positive and a negative prompt.

For setup and usage, see the [Darkroom README](../README.md).
