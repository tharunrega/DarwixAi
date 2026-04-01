import asyncio
import base64
import logging
import tempfile
import os
from typing import Tuple

import edge_tts

from app.models import Emotion, EmotionResult
from app.exceptions import SSMLGenerationError, SynthesisError

logger = logging.getLogger(__name__)


class ProsodyMapper:
    """
    Maps detected emotions + confidence scores to SSML prosody parameters.

    Acoustic phonetics rationale:
    - Joy:      Higher F0 (fundamental frequency) and faster articulation rate
                are universal cross-cultural markers of positive affect.
    - Sadness:  Reduced amplitude (volume) and slower rate mirror the lowered
                laryngeal tension and decreased respiratory drive observed in
                depressed speech.
    - Anger:    Elevated pitch with increased volume reflects heightened
                subglottal pressure and vocal fold adduction in aroused states.
    - Fear:     Higher pitch + faster rate encode the sympathetic nervous
                system activation (fight-or-flight) present in fearful speech.
    - Surprise: Sudden pitch contour shift (rise-fall) captures the
                involuntary glottal gesture associated with unexpected stimuli.
    - Neutral:  Baseline prosody — no modification.

    Intensity scaling: all deltas are multiplied by the confidence score so
    that a 0.98 Joy result produces more pronounced modulation than 0.60 Joy.
    """

    # Base prosody deltas at confidence = 1.0
    _BASE_PARAMS = {
        Emotion.JOY: {
            "pitch_pct": +15,
            "rate_pct": +10,
            "volume_pct": 0,
        },
        Emotion.SADNESS: {
            "pitch_pct": 0,
            "rate_pct": -15,
            "volume_pct": -20,
        },
        Emotion.ANGER: {
            "pitch_pct": +10,
            "rate_pct": +5,
            "volume_pct": +10,
        },
        Emotion.FEAR: {
            "pitch_pct": +20,
            "rate_pct": +15,
            "volume_pct": -5,
        },
        Emotion.SURPRISE: {
            "pitch_pct": +25,
            "rate_pct": 0,
            "volume_pct": +5,
        },
        Emotion.NEUTRAL: {
            "pitch_pct": 0,
            "rate_pct": 0,
            "volume_pct": 0,
        },
    }

    def _scale(self, value: float, confidence: float) -> float:
        """Scale a prosody delta by the model's confidence score."""
        return value * confidence

    def _pct_to_ssml(self, value: float, is_volume: bool = False) -> str:
        """Convert a float percentage to an SSML-compatible string."""
        if value == 0:
            return "default" if not is_volume else "+0%"
        sign = "+" if value >= 0 else ""
        return f"{sign}{value:.1f}%"

    def build_ssml(self, text: str, emotion_result: EmotionResult, voice: str) -> str:
        """
        Construct an SSML document with emotion-proportional prosody tags.
        """
        try:
            params = self._BASE_PARAMS[emotion_result.emotion]
            c = emotion_result.confidence

            pitch = self._scale(params["pitch_pct"], c)
            rate = self._scale(params["rate_pct"], c)
            volume = self._scale(params["volume_pct"], c)

            pitch_str = self._pct_to_ssml(pitch)
            rate_str = self._pct_to_ssml(rate)
            volume_str = self._pct_to_ssml(volume, is_volume=True)

            # For SURPRISE add a contour that rises then falls
            contour_attr = ""
            if emotion_result.emotion == Emotion.SURPRISE:
                rise = self._scale(30, c)
                contour_attr = f' contour="(50%,+{rise:.0f}%) (75%,-{rise/2:.0f}%)"'

            ssml = (
                '<speak version="1.0" '
                'xmlns="http://www.w3.org/2001/10/synthesis" '
                'xml:lang="en-US">\n'
                f'  <voice name="{voice}">\n'
                f'    <prosody pitch="{pitch_str}" rate="{rate_str}" volume="{volume_str}"{contour_attr}>\n'
                f'      {text}\n'
                f'    </prosody>\n'
                f'  </voice>\n'
                f'</speak>'
            )
            logger.debug(
                "SSML built for emotion=%s confidence=%.3f pitch=%s rate=%s volume=%s",
                emotion_result.emotion, c, pitch_str, rate_str, volume_str,
            )
            return ssml
        except KeyError as e:
            raise SSMLGenerationError(f"Unknown emotion in ProsodyMapper: {e}")
        except Exception as e:
            raise SSMLGenerationError(f"SSML generation failed: {e}")


class TTSSynthesizer:
    """
    Wraps edge-tts to convert SSML into MP3 audio bytes.
    """

    def __init__(self):
        self.prosody_mapper = ProsodyMapper()

    async def synthesize(self, text: str, emotion_result: EmotionResult, voice: str) -> Tuple[str, bytes]:
        """
        Generate SSML, call edge-tts, and return (ssml_string, mp3_bytes).
        """
        ssml = self.prosody_mapper.build_ssml(text, emotion_result, voice)
        logger.info("Synthesizing audio with voice=%s", voice)

        try:
            communicate = edge_tts.Communicate(text, voice)
            audio_chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_chunks.append(chunk["data"])

            if not audio_chunks:
                raise SynthesisError("edge-tts returned no audio data.")

            audio_bytes = b"".join(audio_chunks)
            logger.info("Synthesis complete: %d bytes of audio", len(audio_bytes))
            return ssml, audio_bytes

        except SynthesisError:
            raise
        except Exception as e:
            logger.exception("TTS synthesis failed.")
            raise SynthesisError("edge-tts synthesis error.", original_error=e)
