"""Remote API captioner (e.g. Gemini 3) — hot-swappable fallback provider.

Same `BaseCaptioner` contract as the local models, so it can be the primary or
the cascade fallback purely via config. The HTTP call is a marked integration
point; the package stays importable without the SDK or an API key.
"""

from __future__ import annotations

import os
from typing import Any

from .base import BaseCaptioner
from .registry import register
from ..prompt import build_caption_prompt
from ..types import Clip, Context, CaptionResult


@register("gemini")
class GeminiCaptioner(BaseCaptioner):
    def __init__(
        self,
        model: str = "gemini-3-pro",
        api_key_env: str = "GEMINI_API_KEY",
        max_frames: int = 16,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.max_frames = max_frames

    def _client(self) -> Any:  # pragma: no cover - integration path
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Missing API key in ${self.api_key_env}. Set it, or use provider 'dummy'."
            )
        try:
            # TODO(integration): from google import genai; return genai.Client(api_key=key)
            raise ImportError("google-genai not wired up")
        except ImportError as e:
            raise RuntimeError(
                "Gemini SDK unavailable. Install the 'gemini' extra and implement "
                "_client/caption, or use provider 'dummy'."
            ) from e

    def caption(self, clip: Clip, ctx: Context) -> CaptionResult:  # pragma: no cover
        client = self._client()
        prompt = build_caption_prompt(clip, ctx)
        # TODO(integration): upload/sample frames, call client, parse JSON.
        raise NotImplementedError
