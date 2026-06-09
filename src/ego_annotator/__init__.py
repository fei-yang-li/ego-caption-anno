"""ego-annotator: egocentric video temporal segmentation + semantic captioning.

V1 architecture: Scheme A (deterministic compound pipeline) as the backbone,
with hot-swappable captioners (7B / 32B / API) behind a confidence-gated
cascade router, and Scheme B (agentic verification) wired in as an interface.
"""

__version__ = "0.1.0"
