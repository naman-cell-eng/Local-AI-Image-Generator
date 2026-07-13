from .presets import (
    QUALITY_PRESETS,
    LIGHTING_PRESETS,
    CAMERA_PRESETS,
    DETAIL_PRESETS,
)

from .negatives import DEFAULT_NEGATIVE_PROMPT


def build_prompt(
    user_prompt,
    quality,
    lighting,
    camera,
    detail,
    use_default_negative=True,
    custom_negative=""
):
    parts = []

    if QUALITY_PRESETS[quality]:
        parts.append(QUALITY_PRESETS[quality])

    if LIGHTING_PRESETS[lighting]:
        parts.append(LIGHTING_PRESETS[lighting])

    if CAMERA_PRESETS[camera]:
        parts.append(CAMERA_PRESETS[camera])

    if DETAIL_PRESETS[detail]:
        parts.append(DETAIL_PRESETS[detail])

    parts.append(user_prompt)

    final_prompt = ", ".join(parts)

    if use_default_negative:
        negative_prompt = DEFAULT_NEGATIVE_PROMPT
    else:
        negative_prompt = custom_negative

    return final_prompt, negative_prompt