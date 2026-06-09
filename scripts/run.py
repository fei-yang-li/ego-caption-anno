#!/usr/bin/env python
"""CLI entry point. Runs without installation by injecting `src` onto sys.path.

Examples:
    python scripts/run.py sample.mp4                       # uses configs/default.yaml (dummy)
    python scripts/run.py sample.mp4 --provider qwen7b     # override primary captioner
    python scripts/run.py sample.mp4 --fallback qwen32b --threshold 0.7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ego_annotator.config import Config  # noqa: E402
from ego_annotator.pipeline import Pipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Egocentric video segmentation + captioning")
    p.add_argument("video", help="path to a video file (stub mode tolerates a non-existent path)")
    p.add_argument("-c", "--config", default="configs/default.yaml")
    p.add_argument("--provider", help="override caption.primary (dummy|qwen7b|qwen32b|gemini)")
    p.add_argument("--fallback", help="override caption.fallback")
    p.add_argument("--threshold", type=float, help="override cascade threshold")
    args = p.parse_args()

    cfg = Config.load(args.config)
    if args.provider:
        cfg.caption.primary = args.provider
    if args.fallback:
        cfg.caption.fallback = args.fallback
    if args.threshold is not None:
        cfg.caption.threshold = args.threshold

    pipe = Pipeline(cfg)
    anns, out_path = pipe.run(args.video)

    print(f"{len(anns)} annotations -> {out_path}")
    for a in anns[:12]:
        flag = " *escalated" if a.meta.get("escalated") else ""
        print(f"  [{a.start:5.1f}-{a.end:5.1f}s] ({a.provider} {a.confidence:.2f}{flag}) {a.caption}")


if __name__ == "__main__":
    main()
