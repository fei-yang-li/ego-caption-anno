"""A deterministic, dependency-free captioner for smoke-testing the pipeline.

Lets you run the whole A-backbone end to end (segment -> caption -> route ->
reduce -> export) without any model weights or API keys. The fake confidence
is stable per clip so cascade-router behavior is reproducible in tests.
"""

from __future__ import annotations

import hashlib

from .base import BaseCaptioner
from .registry import register
from ..types import Clip, Context, CaptionResult

_VERBS = ["pick up", "put down", "open", "close", "pour", "cut", "wash"]
_OBJS = ["apple", "bowl", "knife", "cup", "bottle", "cloth", "pan"]


@register("dummy")
class DummyCaptioner(BaseCaptioner):
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def caption(self, clip: Clip, ctx: Context) -> CaptionResult:
        h = int(hashlib.md5(f"{clip.video_id}:{clip.start:.2f}".encode()).hexdigest(), 16)
        verb = _VERBS[h % len(_VERBS)]
        obj = _OBJS[(h // 7) % len(_OBJS)]
        conf = round(0.45 + (h % 55) / 100.0, 3)  # 0.45 .. 0.99
        return CaptionResult(
            text=f"{verb} {obj}",
            confidence=conf,
            provider=self.name,
        )
