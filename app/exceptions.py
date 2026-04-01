class EmpathyEngineError(Exception):
    """Base exception for Empathy Engine"""
    pass


class EmotionAnalysisError(EmpathyEngineError):
    """Raised when emotion analysis fails"""
    def __init__(self, message: str, original_error: Exception = None):
        self.message = message
        self.original_error = original_error
        super().__init__(self.message)


class SynthesisError(EmpathyEngineError):
    """Raised when TTS synthesis fails"""
    def __init__(self, message: str, original_error: Exception = None):
        self.message = message
        self.original_error = original_error
        super().__init__(self.message)


class SSMLGenerationError(EmpathyEngineError):
    """Raised when SSML generation fails"""
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)
