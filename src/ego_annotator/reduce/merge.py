"""Reduce stage: merge adjacent annotations and regularize to the output schema.

V1 does a conservative exact-caption merge over small gaps. TODO(integration):
replace with a reasoning-LLM (e.g. DeepSeek-R1) pass that does semantic merge,
boundary alignment and schema normalization against the labeling standard.
"""

from __future__ import annotations

from ..types import Annotation
from ..config import ReduceConfig


def merge(anns: list[Annotation], cfg: ReduceConfig) -> list[Annotation]:
    if not cfg.enabled or not anns:
        return anns
    merged: list[Annotation] = [anns[0]]
    for a in anns[1:]:
        last = merged[-1]
        if a.caption == last.caption and (a.start - last.end) <= cfg.merge_gap:
            last.end = a.end
            last.confidence = min(last.confidence, a.confidence)
        else:
            merged.append(a)
    return merged
