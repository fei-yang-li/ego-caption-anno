# ego-annotator

Egocentric (first-person) human-manipulation video → **temporal slices + semantic captions**.

V1 implements **Scheme A** (a deterministic compound pipeline) as the backbone, with
**hot-swappable captioners** (local 7B / 32B / API) behind a **confidence-gated cascade
router**, and **Scheme B** (agentic verification) wired in as an interface.

## Pipeline

```
video
 └─ ingest        frames + word-level ASR
     └─ segment   temporal boundaries  ← egocentric: replace uniform w/ ACTION boundaries
         └─ caption        hot-swap: dummy | qwen7b | qwen32b | gemini
             └─ route      cascade: confidence < θ → escalate to fallback
                 └─ verify  Scheme B agentic check (optional, low-conf only)  ← stub
                     └─ reduce   merge / normalize to schema
                         └─ export   jsonl
```

The key idea: long-range temporal structure is carried as a **short text memory**
(`ctx.prev_events`), not via visual long-context — that's what lets a small local
model handle each step. "7B approaching 32B" is the cascade router: cheap primary on
every clip, escalate only low-confidence clips to a stronger model/API.

## Quick start (no models needed)

```bash
cd ego-annotator
pip install -e ".[dev]"          # core is just pyyaml
python scripts/run.py sample.mp4 # stub mode: runs end-to-end with the 'dummy' captioner
pytest                           # router unit tests
```

`sample.mp4` need not exist — stub ingest falls back to a synthetic 60s timeline so
you can validate the wiring immediately.

## Hot-swapping the captioner

Edit `configs/default.yaml` (or pass CLI flags):

```yaml
caption:
  primary: qwen7b      # dummy | qwen7b | qwen32b | gemini
  fallback: qwen32b    # escalate low-confidence clips here (or gemini)
  threshold: 0.6
```

```bash
python scripts/run.py video.mp4 --provider qwen7b --fallback gemini --threshold 0.7
```

Add a new backend by subclassing `BaseCaptioner` and decorating with
`@register("name")` in `src/ego_annotator/caption/` — nothing else changes.

## Module status

| Module | Status |
| --- | --- |
| `route.cascade` | ✅ complete + unit-tested |
| `caption.dummy` | ✅ runnable (smoke tests) |
| `caption.qwen7b/qwen32b` | interface complete — TODO wire vLLM/transformers (`.[qwen]`) |
| `caption.gemini` | interface complete — TODO wire google-genai (`.[gemini]`) |
| `pipeline / config / export` | ✅ end-to-end (export: TODO schema validation) |
| `ingest.frames` | stub timestamps (OpenCV probes duration) — TODO decode+save frames |
| `ingest.asr` | stub — TODO WhisperX |
| `segment` | uniform baseline — **TODO action-boundary detection (egocentric)** |
| `reduce` | exact-caption merge — TODO reasoning-LLM semantic merge |
| `verify` | interface stub — **TODO Scheme B agentic verification** |

## Next steps (priority)

1. **Segment**: action-boundary detection for egocentric (hand-object contact /
   optical flow / gaze), since first-person video has no shot cuts.
2. **Caption**: wire `qwen7b` via vLLM and derive confidence from logprobs.
3. **Reduce**: swap exact-merge for a reasoning-LLM pass that normalizes to your
   labeling standard.
4. **Verify**: implement Scheme B (Chain-of-Verification / reflection) on the
   clips the router flags as low-confidence.
