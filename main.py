"""
The Empathy Engine — main.py
FastAPI application entry point.

Design decisions:
- Model is loaded ONCE inside the lifespan context manager (not at import time
  and not per-request) to avoid cold-start latency on live sales calls.
- All I/O-bound operations (TTS synthesis) are fully async/awaited so the
  event loop is never blocked and the server can handle concurrent requests.
- A global exception handler catches unexpected errors and returns clean JSON
  instead of leaking stack traces to callers.
- Request latency and detected emotion are logged on every call for auditing
  and SLA monitoring.
"""

import base64
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.analyzer import EmotionAnalyzer
from app.exceptions import EmotionAnalysisError, SSMLGenerationError, SynthesisError
from app.models import (
    Emotion,
    EmotionResult,
    HealthResponse,
    SynthesisRequest,
    SynthesisResponse,
)
from app.synthesizer import TTSSynthesizer
from logging_config import configure_logging

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
configure_logging(LOG_LEVEL)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Agent Assist nudges
# Maps each detected emotion to a real-time coaching tip for the human agent.
# This is the core of Darwix's Agent Assist "nudge" pattern: the AI acts as a
# silent co-pilot that guides tone and tactics without interrupting the call.
# ---------------------------------------------------------------------------
AGENT_NUDGES: dict[Emotion, str] = {
    Emotion.JOY: (
        "Customer is in a positive mood. "
        "Great time to upsell, cross-sell, or ask for a referral."
    ),
    Emotion.ANGER: (
        "Customer is frustrated; stay calm and offer a resolution. "
        "Consider a discount code or escalation to a senior agent."
    ),
    Emotion.SADNESS: (
        "Customer seems disheartened. "
        "Lead with empathy — acknowledge their concern fully before offering solutions."
    ),
    Emotion.FEAR: (
        "Customer sounds anxious. "
        "Reassure them with clear, jargon-free, step-by-step guidance."
    ),
    Emotion.SURPRISE: (
        "Customer appears caught off-guard. "
        "Slow down, confirm their understanding, and recap key points."
    ),
    Emotion.NEUTRAL: (
        "No strong emotion detected. Proceed with the standard call flow."
    ),
}

# ---------------------------------------------------------------------------
# Service singletons — instantiated here, loaded inside lifespan
# ---------------------------------------------------------------------------
analyzer = EmotionAnalyzer()
synthesizer = TTSSynthesizer()


# ---------------------------------------------------------------------------
# Lifespan — model is loaded ONCE at startup, never inside a request handler
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Startup:  loads the DistilBERT emotion model into memory.
    Shutdown: logs teardown (edge-tts has no persistent connections to close).

    Loading the model here — not at module import time and not per-request —
    is critical for real-time systems. A cold model load takes ~3–5 seconds;
    doing it inside the request handler would cause the first caller on every
    worker restart to experience unacceptable latency.
    """
    logger.info("Empathy Engine v%s — startup initiated", VERSION)
    analyzer.load()
    logger.info("Emotion model loaded. Service is ready to accept requests.")
    yield
    logger.info("Empathy Engine shutting down. Goodbye.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="The Empathy Engine",
    description=(
        "Emotion-aware Text-to-Speech microservice for real-time Agent Assist pipelines. "
        "Detects customer emotion, synthesizes prosody-matched speech, and surfaces "
        "live coaching nudges to the human sales agent."
    ),
    version=VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global exception handler
# Catches any unhandled exception and returns a clean JSON 500 response so
# that stack traces are never exposed to API callers.
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(
        "Unhandled exception on %s %s: %s",
        request.method,
        request.url.path,
        exc,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "An internal server error occurred. Please try again later.",
            "type": type(exc).__name__,
        },
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check for Docker / Kubernetes liveness probes",
)
async def health_check() -> HealthResponse:
    """
    Returns service health and whether the emotion model is loaded.
    Kubernetes liveness and readiness probes should target this endpoint.
    """
    return HealthResponse(
        status="ok",
        model_loaded=analyzer.is_loaded,
        version=VERSION,
    )


@app.post(
    "/synthesize",
    response_model=SynthesisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Core"],
    summary="Detect emotion and synthesize emotion-aware speech",
)
async def synthesize(request: SynthesisRequest) -> SynthesisResponse:
    """
    **Main entry point.**

    1. Detects the dominant emotion in `text` using DistilBERT.
    2. Maps the emotion + confidence score to SSML prosody parameters
       (pitch, rate, volume, contour) via `ProsodyMapper`.
    3. Synthesizes audio with Microsoft Edge TTS (awaited — non-blocking).
    4. Returns base64-encoded MP3 audio, emotion metadata, and an
       `agent_nudge` coaching tip for the human agent on the call.

    Set `override_emotion` to bypass inference and force a specific emotion
    (useful for testing prosody mappings in isolation).
    """
    request_start = time.perf_counter()
    logger.info(
        "POST /synthesize — text_length=%d voice=%s override=%s",
        len(request.text),
        request.voice,
        request.override_emotion,
    )

    # ------------------------------------------------------------------
    # Step 1: Emotion detection
    # ------------------------------------------------------------------
    try:
        if request.override_emotion:
            emotion_result = EmotionResult(
                emotion=request.override_emotion,
                confidence=1.0,
                label=request.override_emotion.value,
            )
            logger.info("Emotion overridden → %s", request.override_emotion)
        else:
            emotion_result = analyzer.detect(request.text)

        logger.info(
            "Emotion detected: %s (confidence=%.4f)",
            emotion_result.emotion,
            emotion_result.confidence,
        )

    except EmotionAnalysisError as exc:
        logger.error("Emotion analysis failed: %s", exc.message)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Emotion analysis error: {exc.message}",
        )

    # ------------------------------------------------------------------
    # Step 2: TTS synthesis (async — does not block the event loop)
    # ------------------------------------------------------------------
    try:
        ssml, audio_bytes = await synthesizer.synthesize(
            text=request.text,
            emotion_result=emotion_result,
            voice=request.voice,
        )
    except (SynthesisError, SSMLGenerationError) as exc:
        logger.error("Synthesis failed: %s", exc.message)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Synthesis error: {exc.message}",
        )

    # ------------------------------------------------------------------
    # Step 3: Build response
    # ------------------------------------------------------------------
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
    nudge = AGENT_NUDGES[emotion_result.emotion]

    elapsed_ms = (time.perf_counter() - request_start) * 1000
    logger.info(
        "POST /synthesize complete — emotion=%s latency=%.1fms audio_bytes=%d",
        emotion_result.emotion,
        elapsed_ms,
        len(audio_bytes),
    )

    return SynthesisResponse(
        text=request.text,
        emotion=emotion_result.emotion,
        confidence=emotion_result.confidence,
        ssml=ssml,
        voice=request.voice,
        audio_base64=audio_b64,
        agent_nudge=nudge,
    )


@app.post(
    "/analyze",
    response_model=EmotionResult,
    status_code=status.HTTP_200_OK,
    tags=["Core"],
    summary="Detect emotion only — no audio synthesis",
)
async def analyze_only(request: SynthesisRequest) -> EmotionResult:
    """
    Lightweight endpoint that returns only the detected emotion without
    synthesizing audio. Useful for integrations that handle TTS separately
    or for dashboards that display emotion trends in real time.
    """
    logger.info("POST /analyze — text_length=%d", len(request.text))
    try:
        return analyzer.detect(request.text)
    except EmotionAnalysisError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=exc.message,
        )
