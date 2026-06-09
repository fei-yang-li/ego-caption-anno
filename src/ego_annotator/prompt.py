"""Prompt construction for caption providers.

Mirrors the DenseStep2M recipe: feed each *local* clip together with *global*
context (running summary + recent events) and any locally-aligned narration,
then ask for a structured, confidence-bearing answer. The labeling spec
(loaded from your annotation standard) is injected here so every provider
produces outputs in the same schema.
"""

from __future__ import annotations

from .types import Clip, Context


def build_caption_prompt(clip: Clip, ctx: Context) -> str:
    parts: list[str] = [
        "You are annotating an egocentric (first-person) human manipulation video.",
        "Focus only on the camera-wearer's hands-and-objects actions.",
    ]

    if ctx.label_spec:
        parts.append(f"Labeling spec (follow strictly):\n{ctx.label_spec}")

    if ctx.global_summary:
        parts.append(f"Video summary so far:\n{ctx.global_summary}")

    if ctx.prev_events:
        recent = "\n".join(f"- {e}" for e in ctx.prev_events[-5:])
        parts.append(f"Recent events (most recent last):\n{recent}")

    if clip.asr_text:
        parts.append(f"Narration during this clip:\n{clip.asr_text}")

    parts.append(
        f"Describe the single main action in the clip [{clip.start:.1f}s-{clip.end:.1f}s] "
        "as one concise verb-object sentence (e.g. 'put apple into bowl'). "
        'Respond as strict JSON: {"caption": "<sentence>", "confidence": <0.0-1.0>}.'
    )
    return "\n\n".join(parts)
