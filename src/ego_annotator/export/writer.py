"""Export annotations to disk.

TODO(integration): validate against the labeling-standard schema (pydantic /
jsonschema) before writing, and reject/flag rows that don't conform.
"""

from __future__ import annotations

import json
import os

from ..types import Annotation
from ..config import ExportConfig


def write(anns: list[Annotation], cfg: ExportConfig, video_id: str = "video") -> str:
    os.makedirs(cfg.out_dir, exist_ok=True)
    path = os.path.join(cfg.out_dir, f"{video_id}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for a in anns:
            f.write(json.dumps(a.to_dict(), ensure_ascii=False) + "\n")
    return path
