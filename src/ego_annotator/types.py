"""Core data contracts shared across the pipeline.

Keeping these tiny and explicit lets every stage (ingest -> segment -> caption
-> route -> reduce -> export) and every hot-swappable provider agree on the
same input/output shapes, so components can be replaced independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class VideoMeta:
    video_id: str
    path: str
    fps: float = 0.0
    duration: float = 0.0


@dataclass
class Frame:
    """A sampled frame. `path` points to a decoded image on disk; it may be
    empty in stub mode where only the timestamp matters."""

    t: float
    path: str = ""


@dataclass
class ASRWord:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    score: float = 0.0  # boundary / saliency score, higher = more confident cut


@dataclass
class Clip:
    """A short segment handed to a captioner: a few seconds of frames plus the
    locally-aligned narration. This is intentionally short so a 7B model can
    handle it as a near-stateless task."""

    video_id: str
    start: float
    end: float
    frames: list[Frame] = field(default_factory=list)
    asr_text: str = ""


@dataclass
class Context:
    """Global, cheap-to-carry context injected into each local caption call.

    `prev_events` is the streaming text memory that replaces visual long-range
    modeling (see design doc): the model reads a short running summary instead
    of re-attending over the whole video.
    """

    video: VideoMeta
    label_spec: dict[str, Any] = field(default_factory=dict)
    global_summary: str = ""
    prev_events: list[str] = field(default_factory=list)


@dataclass
class CaptionResult:
    text: str
    confidence: float = 0.0
    provider: str = ""
    escalated: bool = False  # set when the cascade router fell back to a larger model
    raw: Any = None


@dataclass
class Annotation:
    video_id: str
    start: float
    end: float
    caption: str
    confidence: float = 0.0
    provider: str = ""
    verified: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "caption": self.caption,
            "confidence": round(self.confidence, 3),
            "provider": self.provider,
            "verified": self.verified,
            "meta": self.meta,
        }
