"""Word-level ASR (narration) ingestion.

TODO(integration): WhisperX for word-level timestamps. Stub returns no words,
which simply means captioners get no narration context.
"""

from __future__ import annotations

from ..types import ASRWord


def transcribe(video_path: str, model: str = "large-v3") -> list[ASRWord]:
    return []


def words_in(words: list[ASRWord], start: float, end: float) -> str:
    return " ".join(w.text for w in words if w.start < end and w.end > start).strip()
