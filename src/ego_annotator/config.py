"""Typed config loaded from YAML. Each stage has its own small dataclass so the
file stays readable and overridable from the CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import yaml


@dataclass
class IngestConfig:
    fps: float = 2.0
    asr: bool = False
    asr_model: str = "large-v3"


@dataclass
class SegmentConfig:
    method: str = "uniform"  # uniform | scenedetect | motion (TODO)
    window: float = 8.0
    min_len: float = 1.0


@dataclass
class CaptionConfig:
    primary: str = "dummy"  # dummy | qwen7b | qwen32b | gemini  <- hot-swap
    fallback: Optional[str] = None  # e.g. qwen32b / gemini for low-confidence clips
    threshold: float = 0.6
    params: dict[str, Any] = field(default_factory=dict)
    fallback_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifyConfig:
    enabled: bool = False  # Scheme B agentic verification (placeholder)
    threshold: float = 0.5


@dataclass
class ReduceConfig:
    enabled: bool = True
    merge_gap: float = 0.5


@dataclass
class ExportConfig:
    out_dir: str = "outputs"
    format: str = "jsonl"


@dataclass
class Config:
    ingest: IngestConfig = field(default_factory=IngestConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    caption: CaptionConfig = field(default_factory=CaptionConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)
    reduce: ReduceConfig = field(default_factory=ReduceConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    @staticmethod
    def load(path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return Config(
            ingest=IngestConfig(**(data.get("ingest") or {})),
            segment=SegmentConfig(**(data.get("segment") or {})),
            caption=CaptionConfig(**(data.get("caption") or {})),
            verify=VerifyConfig(**(data.get("verify") or {})),
            reduce=ReduceConfig(**(data.get("reduce") or {})),
            export=ExportConfig(**(data.get("export") or {})),
        )
