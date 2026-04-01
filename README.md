# The Empathy Engine

> A production-ready, emotion-aware Text-to-Speech microservice built for real-time Agent Assist pipelines.

The Empathy Engine detects the emotional tone of customer speech, maps it to acoustically-grounded SSML prosody parameters, and synthesizes a human-like vocal response — while simultaneously delivering real-time coaching nudges to the human sales agent on the call.

**Tech Stack:** Python 3.11 · FastAPI · HuggingFace Transformers · Microsoft Edge TTS · Docker

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Architecture Overview](#architecture-overview)
3. [Technical Design Choices](#technical-design-choices)
   - [Emotion Model](#1-emotion-model-distilbert-base-uncased-emotion)
   - [TTS Provider](#2-tts-provider-microsoft-edge-tts)
   - [SSML Prosody Mapping](#3-dynamic-ssml-prosody-mapping--acoustic-phonetics-justification)
   - [Intensity Scaling](#4-intensity-scaling)
   - [Agent Assist Nudges](#5-agent-assist-nudges-human-in-the-loop)
   - [Multilingual Awareness](#6-multilingual-awareness)
4. [API Reference](#api-reference)
5. [Quick Start](#quick-start)
6. [Docker Deployment](#docker-deployment)
7. [Running Tests](#running-tests)
8. [Environment Variables](#environment-variables)
9. [Future Roadmap](#future-roadmap)
10. [References](#references)

---

## Project Structure

```
empathy-engine/
├── app/
│   ├── __init__.py
│   ├── analyzer.py       # EmotionAnalyzer — DistilBERT inference pipeline
│   ├── synthesizer.py    # ProsodyMapper + TTSSynthesizer (edge-tts)
│   ├── models.py         # Pydantic request/response schemas & Emotion enum
│   └── exceptions.py     # Custom exception hierarchy
├── main.py               # FastAPI app, routes, lifespan, agent nudges
├── logging_config.py     # Structured console logging
├── test_main.py          # Unit tests (pytest)
├── requirements.txt      # Pinned dependencies
└── Dockerfile            # Two-stage production build
```

---

## Architecture Overview

```
POST /synthesize
      │
      ▼
┌─────────────────┐     ┌──────────────────────────┐     ┌──────────────────────┐
│  FastAPI Router │────▶│  EmotionAnalyzer          │────▶│  TTSSynthesizer      │
│  (main.py)      │     │  (analyzer.py)            │     │  (synthesizer.py)    │
└─────────────────┘     │  distilbert-base-uncased  │     │  ProsodyMapper       │
        │               │  -emotion (HuggingFace)   │     │  → SSML generation   │
        │               └──────────────────────────┘     │  edge-tts streaming  │
        │                                                 └──────────────────────┘
        │
        ▼
  SynthesisResponse
  ├── audio_base64   (MP3)
  ├── emotion        (joy / anger / fear / sadness / surprise / neutral)
  ├── confidence     (0.0 – 1.0)
  ├── ssml           (full SSML document)
  └── agent_nudge    (real-time coaching tip for the human agent)
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `main.py` | FastAPI app, route definitions, startup/shutdown lifecycle, agent nudge map |
| `app/analyzer.py` | Wraps the HuggingFace emotion classification pipeline |
| `app/synthesizer.py` | `ProsodyMapper` (SSML generation) + `TTSSynthesizer` (edge-tts async streaming) |
| `app/models.py` | Pydantic request/response schemas and the `Emotion` enum |
| `app/exceptions.py` | Custom exception hierarchy: `EmotionAnalysisError`, `SynthesisError`, `SSMLGenerationError` |
| `logging_config.py` | Structured console logging with third-party log suppression |

---

## Technical Design Choices

### 0. Framework Choice: FastAPI over Flask

The Empathy Engine is built on **FastAPI**, not Flask. This is a deliberate architectural decision, not a stylistic one, and it is directly tied to Darwix's core product challenge: processing live sales calls in real time.

| Criterion | Flask | FastAPI |
|---|---|---|
| **Concurrency model** | Synchronous (WSGI) — one thread per request | Asynchronous (ASGI) — thousands of coroutines on one thread |
| **TTS calls** | Block the thread while waiting for audio | `await synthesizer.synthesize(...)` releases the event loop |
| **Auto-generated docs** | Requires Flask-RESTx or manual Swagger setup | Built-in Swagger UI at `/docs`, driven by Pydantic schemas |
| **Request validation** | Manual (`request.json.get(...)`) | Declarative via Pydantic — invalid payloads return 422 automatically |
| **Latency at concurrency** | Degrades linearly (thread-per-request exhaustion) | Stays flat — I/O wait is shared across all concurrent requests |

**The critical reason:** `edge-tts` synthesis and HuggingFace inference each take 300–700ms. In Flask, every concurrent request occupies a thread for that entire duration. Under Darwix's call-volume load, this means thread-pool exhaustion and rising p99 latency. In FastAPI, `await` releases the event loop during I/O waits — the server continues handling other requests while audio is being generated. This is not an optimisation; it is a correctness requirement for a live call pipeline.

---

### 1. Emotion Model: `distilbert-base-uncased-emotion`

We use `bhadresh-savani/distilbert-base-uncased-emotion`, a DistilBERT model fine-tuned on the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset covering six classes: **joy, sadness, anger, fear, surprise, love**.

**Why DistilBERT over a larger model?**

| Model | Size | Inference Latency | Accuracy (vs BERT-base) |
|---|---|---|---|
| BERT-large | 340M params | ~2,000ms | Baseline |
| BERT-base | 110M params | ~500ms | Baseline |
| **DistilBERT (chosen)** | **66M params** | **~350ms** | **~97% of BERT-base** |

- 40% smaller and 60% faster than BERT-base with only ~3% accuracy loss on this task.
- A microservice serving real-time TTS must minimize end-to-end latency. 350ms emotion inference is acceptable inside a live call pipeline; 2,000ms is not.
- The six-class taxonomy maps cleanly to the prosodic parameters available in SSML.

---

### 2. TTS Provider: Microsoft Edge TTS (`edge-tts`)

`edge-tts` is a Python library that accesses Microsoft Azure's Cognitive Services Neural TTS engine — the same engine powering Microsoft Edge's Read Aloud feature — at zero cost.

**Why Edge TTS over alternatives?**

| Provider | Voice Quality | Latency | Cost | Notes |
|---|---|---|---|---|
| `pyttsx3` (eSpeak) | Robotic | ~50ms | Free | Fails the "uncanny valley" test |
| Google Cloud TTS | High | ~300ms | Paid | Per-character billing |
| **Edge TTS (chosen)** | **Human-like** | **~400ms** | **Free** | Neural vocoder, no API key needed |
| ElevenLabs | Studio-grade | ~800ms | Paid | Best quality, highest cost |

Edge TTS uses neural vocoders that have overcome the "uncanny valley" of earlier concatenative synthesis. Voices like `en-US-JennyNeural` exhibit natural prosodic variation, which makes our SSML modulation feel like genuine emotional inflection rather than robotic pitch-shifting.

---

### 3. Dynamic SSML Prosody Mapping — Acoustic Phonetics Justification

The `ProsodyMapper` class translates detected emotions into four SSML prosody parameters: **pitch**, **rate**, **volume**, and **contour**. Every mapping is grounded in empirical acoustic phonetics research:

#### Joy
```
pitch: +15% × confidence | rate: +10% × confidence
```
Happiness is universally characterised by elevated mean F0 (fundamental frequency) and increased speech rate. Scherer (1986) found that joy correlates with higher mean pitch, wider pitch range, and faster articulation across 8 languages. The confidence scalar ensures a 0.98 joy score yields +14.7% pitch, while a 0.60 score yields only +9%.

#### Sadness
```
rate: −15% × confidence | volume: −20% × confidence
```
Depressed and sad speech shows reduced subglottal air pressure (lower volume) and significantly slower articulation rate due to decreased motor activation. Cowie et al. (2001) documented mean speaking rate reductions of 10–25% in sad speech. Lowered volume reflects the reduced respiratory drive associated with low-arousal negative affect.

#### Anger
```
pitch: +10% × confidence | rate: +5% × confidence | volume: +10% × confidence
```
Anger is a high-arousal state. Increased subglottal pressure drives both higher F0 and louder speech. The rate increase is modest — angry speech is louder and more emphatic, but not always faster, due to deliberate enunciation.

#### Fear
```
pitch: +20% × confidence | rate: +15% × confidence | volume: −5% × confidence
```
Fear activates the sympathetic nervous system. The fight-or-flight response increases laryngeal tension (raising pitch) and respiratory rate (increasing speech rate). The slight volume reduction models the breathiness common in fearful speech as glottal closure becomes incomplete.

#### Surprise
```
pitch: +25% × confidence | contour: rise at 50% → fall at 75%
```
Surprise produces the most distinctive prosodic signature: a rapid pitch excursion. The SSML `contour` attribute encodes this rise-fall pattern, mirroring the involuntary glottal gesture documented in studies of exclamatory speech. The contour magnitude is confidence-scaled.

#### Neutral
No modification — baseline prosody is preserved.

---

### 4. Intensity Scaling

All prosody deltas are multiplied by the model's confidence score before being serialised into SSML:

```python
scaled_pitch = base_pitch_pct * confidence  # e.g. 15 * 0.98 = 14.7%
```

This means voice modulation is proportional to model certainty. Ambiguous text (e.g., *"That's fine"*) produces subtle modulation; emotionally unambiguous text (e.g., *"I just won the lottery!"*) produces full modulation.

---

### 5. Agent Assist Nudges (Human-in-the-Loop)

Every `/synthesize` response includes an `agent_nudge` field — a plain-English, real-time coaching tip surfaced to the human sales or support agent on the call. This directly mirrors Darwix's core Agent Assist product, where the AI acts as a silent co-pilot guiding the agent's tone and tactics based on live customer sentiment.

| Detected Emotion | Agent Nudge |
|---|---|
| Anger | "Customer is frustrated. De-escalate with a calm tone and offer a discount code or supervisor escalation." |
| Fear | "Customer sounds anxious. Reassure them with clear, step-by-step information and avoid jargon." |
| Joy | "Customer is in a positive mood. Great time to upsell or ask for a referral." |
| Sadness | "Customer seems disheartened. Show empathy first — acknowledge their concern before offering solutions." |
| Surprise | "Customer appears caught off-guard. Slow down, confirm their understanding, and recap key points." |
| Neutral | "No strong emotion detected. Proceed with standard call flow." |

The nudge map lives in `main.py` as `AGENT_NUDGES: dict[Emotion, str]` and is trivially extensible — a product team can tune the copy without touching any ML code.

---

### 6. Multilingual Awareness

The current model (`distilbert-base-uncased-emotion`) is English-only. For Darwix's global markets (India, Middle East, Southeast Asia), the production upgrade path is:

**Phase 1 — Multilingual sentiment:** Replace the classifier with `cardiffnlp/twitter-xlm-roberta-base-sentiment`, trained on 100+ languages including Hindi and Arabic. This handles pure-language inputs with zero retraining.

**Phase 2 — Code-mixed (Hinglish) support:** Hinglish (Hindi-English mixing, e.g., *"yaar ye toh bahut amazing hai!"*) is the dominant register in Indian customer calls. XLM-RoBERTa handles this natively because its Twitter training data is naturally code-mixed. For production-grade accuracy, fine-tune on a Hinglish call-centre corpus (e.g., the L3Cube-HingCorpus dataset).

**Voice selection by locale:**

| Market | Recommended Voice |
|---|---|
| India (Hindi) | `hi-IN-SwaraNeural`, `hi-IN-MadhurNeural` |
| Middle East (Arabic) | `ar-SA-ZariyahNeural`, `ar-EG-SalmaNeural` |
| US English | `en-US-JennyNeural` (default) |

```python
# One-line model swap in analyzer.py for multilingual support:
MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
```

---

## API Reference

### `POST /synthesize`

Detects emotion, synthesizes emotion-aware speech, and returns an agent nudge.

**Request body:**
```json
{
  "text": "I just got the job offer! I'm so thrilled!",
  "voice": "en-US-JennyNeural",
  "override_emotion": null
}
```

**Response:**
```json
{
  "text": "I just got the job offer! I'm so thrilled!",
  "emotion": "joy",
  "confidence": 0.9823,
  "ssml": "<speak version=\"1.0\" ...><voice name=\"en-US-JennyNeural\"><prosody pitch=\"+14.7%\" rate=\"+9.8%\" volume=\"+0%\">...</prosody></voice></speak>",
  "voice": "en-US-JennyNeural",
  "audio_base64": "<base64-encoded MP3>",
  "agent_nudge": "Customer is in a positive mood. Great time to upsell or ask for a referral."
}
```

---

### `POST /analyze`

Returns only the detected emotion without synthesizing audio. Useful for lightweight integrations that handle TTS separately.

**Request:**
```json
{ "text": "I'm terrified of what comes next." }
```

**Response:**
```json
{
  "emotion": "fear",
  "confidence": 0.9341,
  "label": "fear"
}
```

---

### `GET /health`

Returns service health and model load status.

```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0"
}
```

---

## Quick Start

```bash
# 1. Clone and enter the project directory
cd empathy-engine

# 2. Install dependencies (torch download is ~2GB, allow 5–10 minutes)
pip install -r requirements.txt

# 3. Start the development server
uvicorn main:app --reload --port 8000
```

The interactive Swagger UI is available at **http://localhost:8000/docs**.

> **Note:** `edge-tts` requires outbound internet access at request time to reach Microsoft's Neural TTS API. The HuggingFace emotion model is downloaded once on first run and cached locally.

---

## Docker Deployment

The Dockerfile uses a two-stage build. The builder stage installs all Python dependencies; the runtime stage copies only the installed packages, keeping the final image lean. The HuggingFace model is downloaded and baked into the image at build time so the container is fully self-contained at runtime (`TRANSFORMERS_OFFLINE=1`).

```bash
# Build — downloads and bakes in the emotion model (~3GB image)
docker build -t empathy-engine .

# Run
docker run -p 8000:8000 empathy-engine

# Run with debug logging
docker run -p 8000:8000 -e LOG_LEVEL=DEBUG empathy-engine
```

**Health check:** Docker is configured with a built-in `HEALTHCHECK` that polls `/health` every 30 seconds, making it compatible with Kubernetes liveness probes and AWS ECS health checks out of the box.

---

## Running Tests

```bash
pytest test_main.py -v
```

The test suite covers three areas:

| Test Class | What It Verifies |
|---|---|
| `TestProsodyMapper` | Correct pitch/rate/volume values per emotion; confidence scaling; surprise contour attribute |
| `TestEmotionAnalyzer` | Not-loaded guard; correct label-to-Emotion mapping; unknown label → neutral fallback |
| `TestAgentNudge` | All emotions have a nudge; anger nudge contains de-escalation language |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Logging verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `TRANSFORMERS_OFFLINE` | `1` | Prevents HuggingFace from attempting network calls at runtime (set in Docker) |

---

## Future Roadmap

### 1. WebSocket Streaming for Live Call Interception

The current REST `/synthesize` endpoint blocks until synthesis completes (~400–700ms total). For Darwix's live call interception use case — where the synthesized response must play back before the next customer utterance — this round-trip latency is unacceptable.

**Target architecture:**

```
Agent Dashboard (browser)
    │  WebSocket: ws://empathy-engine/ws/live
    │  ──► ASR transcript chunk (every ~200ms)
    │  ◄── synthesized audio chunk (streaming MP3)
    │  ◄── agent_nudge update (JSON, on emotion change)
    ▼
Empathy Engine — WebSocket handler
    ├── EmotionAnalyzer  (sliding-window inference on incoming text)
    ├── ProsodyMapper    (re-evaluates on each emotion change)
    └── edge-tts         (already async/streaming — minimal refactor needed)
```

FastAPI natively supports WebSockets via `@app.websocket("/ws/live")`. Because `edge-tts` already uses async streaming internally, the main engineering work is wiring the transport layer and implementing a sliding-window emotion tracker to avoid re-running full inference on every 200ms chunk.

---

### 2. Async Task Queue for Batch Voiceover Jobs

For non-real-time workloads (e.g., overnight rendering of thousands of personalised voiceover scripts), synchronous HTTP requests will hit gateway timeouts. The solution is to offload synthesis to a **Celery + Redis** task queue:

1. `POST /synthesize/async` → returns `{ "task_id": "abc123" }` immediately (< 5ms)
2. Worker picks up the job, runs inference + TTS, stores audio in S3
3. Client polls `GET /tasks/abc123` → returns status + S3 presigned URL when complete

This pattern also enables horizontal scaling: add more Celery workers to a Kubernetes Deployment without changing the API contract.

---

### 3. Multilingual Model Upgrade

See **Section 6** above. The one-line model swap to `cardiffnlp/twitter-xlm-roberta-base-sentiment` unlocks 100+ language support. Long-term, fine-tuning on Darwix's own call-centre transcripts (with human emotion labels) would yield a proprietary model tuned specifically to sales and support language patterns.

---

### 4. Emotion Trajectory Tracking

Rather than treating each utterance independently, maintain a per-call emotion timeline:

```python
call_history = [
    {"t": 0,   "emotion": "neutral",  "confidence": 0.71},
    {"t": 15,  "emotion": "sadness",  "confidence": 0.84},
    {"t": 42,  "emotion": "anger",    "confidence": 0.96},
]
```

This enables trajectory-aware nudges: *"Emotion escalating from sadness → anger over last 40 seconds — consider supervisor handoff"* — a significantly higher-value signal than any single-utterance score.

---

## References

- Scherer, K. R. (1986). Vocal affect expression: A review and a model for future research. *Psychological Bulletin*, 99(2), 143–165.
- Cowie, R., et al. (2001). Emotion recognition in human-computer interaction. *IEEE Signal Processing Magazine*, 18(1), 32–80.
- Murray, I. R., & Arnott, J. L. (1993). Toward the simulation of emotion in synthetic speech. *Journal of the Acoustical Society of America*, 93(2), 1097–1108.
- Conneau, A., et al. (2020). Unsupervised cross-lingual representation learning at scale. *ACL 2020* (XLM-RoBERTa paper).
