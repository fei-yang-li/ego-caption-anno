"""Confidence-gated cascade router.

This is the heart of "use 7B to approach 32B": run a cheap primary captioner on
every clip, and only escalate low-confidence clips to a stronger fallback
(local 32B or an API). Because the router *is* a `BaseCaptioner`, the rest of
the pipeline treats routing transparently.
"""

from __future__ import annotations

from typing import Optional

from ..caption.base import BaseCaptioner
from ..types import Clip, Context, CaptionResult


class CascadeRouter(BaseCaptioner):
    name = "cascade"

    def __init__(
        self,
        primary: BaseCaptioner,
        fallback: Optional[BaseCaptioner] = None,
        threshold: float = 0.6,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.threshold = threshold

    def caption(self, clip: Clip, ctx: Context) -> CaptionResult:
        res = self.primary.caption(clip, ctx)
        if self.fallback is not None and res.confidence < self.threshold:
            escalated = self.fallback.caption(clip, ctx)
            escalated.escalated = True
            return escalated
        return res

    def close(self) -> None:
        self.primary.close()
        if self.fallback is not None:
            self.fallback.close()
