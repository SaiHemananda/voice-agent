import logging

import mlx_whisper
import numpy as np

logger = logging.getLogger(__name__)

# Common Whisper hallucinations on silence/noise — discard these
_HALLUCINATIONS = {
    "thank you.",
    "thanks for watching.",
    "thanks.",
    "you",
    "subtitles by",
    "sub by",
    "[music]",
    "[applause]",
    "[silence]",
    "...",
    ". . .",
}


class ASREngine:
    def __init__(self, model_repo: str) -> None:
        self.model_repo = model_repo
        logger.info("Loading Whisper model: %s", model_repo)
        self._warmup()
        logger.info("ASR engine ready")

    def _warmup(self) -> None:
        # Run a silent pass so the model is JIT-compiled before first real request
        dummy = np.zeros(16_000, dtype=np.float32)
        mlx_whisper.transcribe(dummy, path_or_hf_repo=self.model_repo, verbose=False)

    def transcribe(self, audio: np.ndarray) -> dict:
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model_repo,
            verbose=False,
            temperature=0.0,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            condition_on_previous_text=False,
        )
        text = result.get("text", "").strip()

        if text.lower().rstrip(".!? ") in {h.rstrip(".!? ") for h in _HALLUCINATIONS}:
            text = ""

        return {
            "text": text,
            "language": result.get("language", ""),
        }
