from pydantic import BaseModel, Field
from enum import Enum
from typing import Optional


class Emotion(str, Enum):
    JOY = "joy"
    ANGER = "anger"
    FEAR = "fear"
    SADNESS = "sadness"
    SURPRISE = "surprise"
    NEUTRAL = "neutral"


class EmotionResult(BaseModel):
    emotion: Emotion
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: str


class SynthesisRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to synthesize")
    voice: Optional[str] = Field(default="en-US-JennyNeural", description="Edge-TTS voice name")
    override_emotion: Optional[Emotion] = Field(default=None, description="Manually override detected emotion")


class SynthesisResponse(BaseModel):
    text: str
    emotion: Emotion
    confidence: float
    ssml: str
    voice: str
    audio_base64: str
    agent_nudge: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
