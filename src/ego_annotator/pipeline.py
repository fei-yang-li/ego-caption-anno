"""Scheme A backbone orchestration.

ingest -> segment -> caption (hot-swappable, behind cascade router) -> verify
(optional, Scheme B) -> reduce -> export. Long-range temporal structure is
carried as a short text memory (`ctx.prev_events`) rather than via visual
long-context, which is what lets a small local model do each step.
"""

from __future__ import annotations

from typing import Optional

from .config import Config
from .types import Annotation, Clip, Context
from .ingest import frames as ingest_frames
from .ingest import asr as ingest_asr
from .segment import detect as detect_segments
from .caption.base import BaseCaptioner
from .caption.registry import build_captioner
from .route.router import CascadeRouter
from .reduce import merge as reduce_merge
from .verify import StubVerifier, Verifier
from .export import write as export_write


class Pipeline:
    def __init__(self, cfg: Config, verifier: Optional[Verifier] = None) -> None:
        self.cfg = cfg
        self.captioner: BaseCaptioner = self._build_captioner()
        self.verifier: Verifier = verifier or StubVerifier()

    def _build_captioner(self) -> BaseCaptioner:
        c = self.cfg.caption
        primary = build_captioner(c.primary, **c.params)
        fallback = build_captioner(c.fallback, **c.fallback_params) if c.fallback else None
        return CascadeRouter(primary=primary, fallback=fallback, threshold=c.threshold)

    def run(self, video_path: str) -> tuple[list[Annotation], str]:
        meta = ingest_frames.probe(video_path)
        meta.fps = self.cfg.ingest.fps
        frames = ingest_frames.extract_frames(video_path, fps=self.cfg.ingest.fps)
        words = (
            ingest_asr.transcribe(video_path, self.cfg.ingest.asr_model)
            if self.cfg.ingest.asr
            else []
        )

        segments = detect_segments(meta, frames, words, self.cfg.segment)
        ctx = Context(video=meta)
        anns: list[Annotation] = []

        for seg in segments:
            clip = Clip(
                video_id=meta.video_id,
                start=seg.start,
                end=seg.end,
                frames=[f for f in frames if seg.start <= f.t < seg.end],
                asr_text=ingest_asr.words_in(words, seg.start, seg.end),
            )
            res = self.captioner.caption(clip, ctx)
            ann = Annotation(
                video_id=meta.video_id,
                start=seg.start,
                end=seg.end,
                caption=res.text,
                confidence=res.confidence,
                provider=res.provider,
                meta={"escalated": res.escalated},
            )
            if self.cfg.verify.enabled and res.confidence < self.cfg.verify.threshold:
                ann = self.verifier.verify(ann, clip, ctx)

            anns.append(ann)
            ctx.prev_events.append(f"[{seg.start:.0f}-{seg.end:.0f}s] {res.text}")

        anns = reduce_merge(anns, self.cfg.reduce)
        out_path = export_write(anns, self.cfg.export, meta.video_id)
        return anns, out_path
