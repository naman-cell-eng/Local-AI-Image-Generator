# Prompt Studio

Darkroom gives you two ways to shape a prompt. In the app, choose a style under **Studio settings → Advanced settings → Prompt style**. Open **Prompt Studio** below the description to apply the same quality, lighting, camera and detail presets as the Python builder. The preview shows the complete positive prompt, including the style. In a Python script, use the original preset builder to combine quality, lighting, camera and detail.

## Prompt styles in Darkroom

| Style | What it adds to your description |
| --- | --- |
| As written | Keeps your wording and trims surrounding spaces. |
| Auto | Adds `natural lighting, realistic textures` for Realistic Vision V6 and epiCRealism, or `balanced composition` for Stable Diffusion 1.5 and DreamShaper 8. |
| Anime | Adds `anime illustration`. |
| Photo | Adds `natural photography`. |

For example, **Photo** turns `a cyclist at dusk` into `a cyclist at dusk, natural photography`. The **Negative prompt** field starts with the shared default and can be edited or cleared independently. Each saved PNG includes the final prompt and negative prompt settings. SD-Turbo uses the positive prompt with guidance disabled. When you reuse settings from a saved PNG, Darkroom restores the final prompt and resets the style and presets so the modifiers are applied once.

## Use the preset builder in Python

Run this from the repository root. The builder returns two strings and works without loading an image model.

```python
from prompt_studio import build_prompt

positive, negative = build_prompt(
    user_prompt="a cyclist at dusk",
    quality="None",
    lighting="Golden Hour",
    camera="Wide Angle",
    detail="Normal",
    use_default_negative=False,
    custom_negative="blurry, watermark",
)
print(positive)  # golden hour lighting, wide angle shot, a cyclist at dusk
print(negative)  # blurry, watermark
```

Omit the last two arguments to use the shared default negative prompt. Preset names are case-sensitive. See the [full preset list](presets.py), the [default negative prompt](negatives.py), or the [Darkroom setup guide](../README.md#run-on-windows).

