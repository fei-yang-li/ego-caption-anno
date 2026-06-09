"""Unit tests for the cascade router — the core cost/quality mechanism.

These run with zero model dependencies (pythonpath=src is set in pyproject).
"""

from ego_annotator.caption.base import BaseCaptioner
from ego_annotator.route.router import CascadeRouter
from ego_annotator.types import Clip, Context, CaptionResult, VideoMeta


class Fixed(BaseCaptioner):
    def __init__(self, text: str, conf: float) -> None:
        self.text = text
        self.conf = conf
        self.calls = 0

    def caption(self, clip: Clip, ctx: Context) -> CaptionResult:
        self.calls += 1
        return CaptionResult(text=self.text, confidence=self.conf, provider="fixed")


def _clip() -> Clip:
    return Clip(video_id="v", start=0.0, end=1.0)


def _ctx() -> Context:
    return Context(video=VideoMeta(video_id="v", path="x"))


def test_no_escalation_when_confident():
    primary = Fixed("a", 0.9)
    fb = Fixed("b", 0.95)
    r = CascadeRouter(primary, fb, threshold=0.6)
    res = r.caption(_clip(), _ctx())
    assert res.text == "a"
    assert fb.calls == 0
    assert not res.escalated


def test_escalates_when_low_confidence():
    primary = Fixed("a", 0.3)
    fb = Fixed("b", 0.95)
    r = CascadeRouter(primary, fb, threshold=0.6)
    res = r.caption(_clip(), _ctx())
    assert res.text == "b"
    assert res.escalated
    assert fb.calls == 1


def test_no_fallback_returns_primary():
    primary = Fixed("a", 0.1)
    r = CascadeRouter(primary, None, threshold=0.6)
    res = r.caption(_clip(), _ctx())
    assert res.text == "a"
    assert not res.escalated
