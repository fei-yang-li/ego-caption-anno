"""Local Qwen-VL captioners (7B / 32B) — hot-swappable backbone providers.

The class structure and config surface are complete; the actual inference call
is left as a clearly-marked integration point so the package imports and runs
(via the `dummy` provider) without heavy deps. Install the `qwen` extra and
wire `_infer` to go live.
"""

from __future__ import annotations

from typing import Any, Optional

from .base import BaseCaptioner
from .registry import register
from ..prompt import build_caption_prompt
from ..types import Clip, Context, CaptionResult


class _QwenVL(BaseCaptioner):
    model_id: str = ""

    def __init__(
        self,
        model_id: Optional[str] = None,
        backend: str = "vllm",  # "vllm" | "transformers"
        max_pixels: int = 200_704,
        fps: float = 2.0,
        max_new_tokens: int = 128,
        **kwargs: Any,
    ) -> None:
        self.model_id = model_id or self.model_id
        self.backend = backend
        self.max_pixels = max_pixels
        self.fps = fps
        self.max_new_tokens = max_new_tokens
        self._engine: Any = None  # lazy-initialized

    def _ensure_engine(self) -> None:
        if self._engine is not None:
            return
        try:
            # TODO(integration): initialize vLLM / transformers here, e.g.
            #   from vllm import LLM
            #   self._engine = LLM(model=self.model_id, ...)
            raise ImportError("inference backend not wired up")
        except ImportError as e:  # pragma: no cover - integration path
            raise RuntimeError(
                f"Qwen-VL backend unavailable for '{self.name}'. Install the 'qwen' "
                "extra and implement _ensure_engine/_infer, or use provider 'dummy'."
            ) from e

    def _infer(self, prompt: str, clip: Clip) -> CaptionResult:  # pragma: no cover
        # TODO(integration): build multimodal messages (frames + prompt),
        # run the engine, parse JSON {caption, confidence}. Confidence can be
        # derived from token logprobs or a self-reported field.
        raise NotImplementedError

    def caption(self, clip: Clip, ctx: Context) -> CaptionResult:  # pragma: no cover
        self._ensure_engine()
        prompt = build_caption_prompt(clip, ctx)
        return self._infer(prompt, clip)


@register("qwen7b")
class Qwen7BCaptioner(_QwenVL):
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"


@register("qwen32b")
class Qwen32BCaptioner(_QwenVL):
    model_id = "Qwen/Qwen2.5-VL-32B-Instruct"
