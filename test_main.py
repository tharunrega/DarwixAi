"""
Unit tests for the Empathy Engine.
Run with: pytest test_main.py -v
"""
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from app.models import Emotion, EmotionResult, SynthesisRequest
from app.analyzer import EmotionAnalyzer
from app.synthesizer import ProsodyMapper
from app.exceptions import EmotionAnalysisError, SSMLGenerationError


# ── ProsodyMapper tests ────────────────────────────────────────────────────────

class TestProsodyMapper:
    def setup_method(self):
        self.mapper = ProsodyMapper()

    def test_joy_increases_pitch_and_rate(self):
        result = EmotionResult(emotion=Emotion.JOY, confidence=1.0, label="joy")
        ssml = self.mapper.build_ssml("Hello world", result, "en-US-JennyNeural")
        assert 'pitch="+15.0%"' in ssml
        assert 'rate="+10.0%"' in ssml

    def test_confidence_scales_prosody(self):
        """A 0.5 confidence joy score should produce half the modulation of 1.0."""
        full = EmotionResult(emotion=Emotion.JOY, confidence=1.0, label="joy")
        half = EmotionResult(emotion=Emotion.JOY, confidence=0.5, label="joy")
        ssml_full = self.mapper.build_ssml("test", full, "en-US-JennyNeural")
        ssml_half = self.mapper.build_ssml("test", half, "en-US-JennyNeural")
        assert 'pitch="+15.0%"' in ssml_full
        assert 'pitch="+7.5%"' in ssml_half

    def test_sadness_decreases_volume_and_rate(self):
        result = EmotionResult(emotion=Emotion.SADNESS, confidence=1.0, label="sadness")
        ssml = self.mapper.build_ssml("I feel sad", result, "en-US-JennyNeural")
        assert 'rate="-15.0%"' in ssml
        assert 'volume="-20.0%"' in ssml

    def test_surprise_includes_contour(self):
        result = EmotionResult(emotion=Emotion.SURPRISE, confidence=1.0, label="surprise")
        ssml = self.mapper.build_ssml("Oh wow!", result, "en-US-JennyNeural")
        assert "contour=" in ssml

    def test_neutral_uses_default_pitch(self):
        result = EmotionResult(emotion=Emotion.NEUTRAL, confidence=1.0, label="neutral")
        ssml = self.mapper.build_ssml("Just a fact.", result, "en-US-JennyNeural")
        assert 'pitch="default"' in ssml


# ── EmotionAnalyzer tests ──────────────────────────────────────────────────────

class TestEmotionAnalyzer:
    def test_raises_if_not_loaded(self):
        analyzer = EmotionAnalyzer()
        with pytest.raises(EmotionAnalysisError, match="not loaded"):
            analyzer.detect("hello")

    def test_detect_returns_emotion_result(self):
        analyzer = EmotionAnalyzer()
        mock_pipeline = MagicMock(return_value=[[{"label": "joy", "score": 0.95}]])
        analyzer._pipeline = mock_pipeline
        result = analyzer.detect("I am so happy!")
        assert result.emotion == Emotion.JOY
        assert abs(result.confidence - 0.95) < 1e-6

    def test_unknown_label_maps_to_neutral(self):
        analyzer = EmotionAnalyzer()
        mock_pipeline = MagicMock(return_value=[[{"label": "disgust", "score": 0.80}]])
        analyzer._pipeline = mock_pipeline
        result = analyzer.detect("That's gross.")
        assert result.emotion == Emotion.NEUTRAL


# ── Agent nudge tests ──────────────────────────────────────────────────────────

class TestAgentNudge:
    """Verify the agent_nudge field is populated correctly per emotion."""

    def _get_nudge(self, emotion: Emotion) -> str:
        from main import AGENT_NUDGES
        return AGENT_NUDGES[emotion]

    def test_anger_nudge_mentions_deescalate(self):
        nudge = self._get_nudge(Emotion.ANGER)
        assert "de-escalate" in nudge.lower() or "calm" in nudge.lower()

    def test_joy_nudge_is_positive(self):
        nudge = self._get_nudge(Emotion.JOY)
        assert nudge  # non-empty

    def test_all_emotions_have_nudge(self):
        from main import AGENT_NUDGES
        for emotion in Emotion:
            assert emotion in AGENT_NUDGES, f"Missing nudge for {emotion}"
