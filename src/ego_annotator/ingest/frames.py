"""Frame sampling.

Stub mode emits timestamps only, so the whole pipeline runs without OpenCV or a
real video file. `probe` uses OpenCV when available to get an accurate duration.
TODO(integration): decode and persist frames to disk (cv2 / torchcodec) and set
`Frame.path` so real VLM providers can read pixels.
"""

from __future__ import annotations

import os
from typing import Optional

from ..types import Frame, VideoMeta


def probe(video_path: str) -> VideoMeta:
    vid = os.path.splitext(os.path.basename(video_path))[0] or "video"
    meta = VideoMeta(video_id=vid, path=video_path)
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            meta.fps = float(fps)
            meta.duration = float(count / fps) if fps else 0.0
        cap.release()
    except Exception:
        pass  # fall through to defaults; stub still works
    return meta


def extract_frames(
    video_path: str, fps: float = 2.0, duration: Optional[float] = None
) -> list[Frame]:
    if duration is None:
        duration = probe(video_path).duration or 60.0
    n = max(1, int(duration * fps))
    return [Frame(t=round(i / fps, 3)) for i in range(n)]
