import logging
from transformers import pipeline
from app.models import Emotion, EmotionResult
from app.exceptions import EmotionAnalysisError

logger = logging.getLogger(__name__)

# Mapping from model labels to our Emotion enum
LABEL_MAP = {
    "joy": Emotion.JOY,
    "anger": Emotion.ANGER,
    "fear": Emotion.FEAR,
    "sadness": Emotion.SADNESS,
    "surprise": Emotion.SURPRISE,
    "love": Emotion.JOY,       # map love -> joy as closest acoustic match
    "neutral": Emotion.NEUTRAL,
}


class EmotionAnalyzer:
    """
    Wraps the distilbert-base-uncased-emotion HuggingFace pipeline.
    Provides detect() which returns the dominant EmotionResult.
    """

    MODEL_NAME = "bhadresh-savani/distilbert-base-uncased-emotion"

    def __init__(self):
        self._pipeline = None

    def load(self):
        """Load the model into memory. Call once at startup."""
        logger.info("Loading emotion model: %s", self.MODEL_NAME)
        try:
            self._pipeline = pipeline(
                "text-classification",
                model=self.MODEL_NAME,
                top_k=None,
                truncation=True,
                max_length=512,
            )
            logger.info("Emotion model loaded successfully.")
        except Exception as e:
            logger.exception("Failed to load emotion model.")
            raise EmotionAnalysisError("Could not load emotion model.", original_error=e)

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def detect(self, text: str) -> EmotionResult:
        """
        Run inference and return the top-scoring EmotionResult.
        """
        if not self._pipeline:
            raise EmotionAnalysisError("Emotion model is not loaded. Call load() first.")

        logger.debug("Running emotion detection on text of length %d", len(text))
        try:
            results = self._pipeline(text)
            # results is a list of list of dicts: [[{label, score}, ...]]
            scores = results[0] if isinstance(results[0], list) else results
            top = max(scores, key=lambda x: x["score"])
            raw_label = top["label"].lower()
            emotion = LABEL_MAP.get(raw_label, Emotion.NEUTRAL)
            logger.info("Detected emotion: %s (confidence=%.4f)", emotion, top["score"])
            return EmotionResult(emotion=emotion, confidence=top["score"], label=raw_label)
        except EmotionAnalysisError:
            raise
        except Exception as e:
            logger.exception("Emotion detection failed.")
            raise EmotionAnalysisError("Inference error during emotion detection.", original_error=e)
