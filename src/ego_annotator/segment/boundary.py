"""Temporal segmentation.

V1 ships a uniform-window baseline so the pipeline runs end to end. For
egocentric video there are no shot cuts, so the production path must use
ACTION boundaries (this is the key egocentric-specific module to build):
hand-object contact changes, optical-flow / motion energy, gaze/FOV shifts,
optionally PySceneDetect / TransNetV2 for any edited footage.
"""

from __future__ import annotations

from ..types import ASRWord, Frame, Segment, VideoMeta
from ..config import SegmentConfig


def detect(
    meta: VideoMeta, frames: list[Frame], words: list[ASRWord], cfg: SegmentConfig
) -> list[Segment]:
    if cfg.method in ("scenedetect", "motion"):
        # TODO(integration): action-boundary detection. Falls back to uniform.
        pass
    return _uniform(meta, frames, cfg)


def _uniform(meta: VideoMeta, frames: list[Frame], cfg: SegmentConfig) -> list[Segment]:
    duration = meta.duration or (frames[-1].t if frames else 60.0)
    segs: list[Segment] = []
    t = 0.0
    while t < duration - 1e-6:
        end = min(duration, t + cfg.window)
        if end - t >= cfg.min_len:
            segs.append(Segment(start=round(t, 2), end=round(end, 2)))
        t = end
    if not segs:
        segs.append(Segment(start=0.0, end=round(duration, 2)))
    return segs
