"""Scheme B hook: agentic verification of low-confidence annotations.

V1 ships an interface + no-op stub. TODO(integration): implement Chain-of-
Verification (generate verification questions -> re-look at frames -> cross-check)
and/or multi-perspective reflection, escalating only the clips the router
flagged as low-confidence. See the design canvas (VERA / AutoVQA-G / ReAgent-V).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Annotation, Clip, Context


class Verifier(ABC):
    @abstractmethod
    def verify(self, ann: Annotation, clip: Clip, ctx: Context) -> Annotation:
        raise NotImplementedError


class StubVerifier(Verifier):
    def verify(self, ann: Annotation, clip: Clip, ctx: Context) -> Annotation:
        ann.meta["verify"] = "stub"
        ann.verified = False
        return ann
