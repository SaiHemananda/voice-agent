import logging
from typing import Optional

import numpy as np
import torch
from silero_vad import load_silero_vad

logger = logging.getLogger(__name__)

_FRAME_SAMPLES = 512      # Silero VAD requires exactly 512 samples at 16 kHz (32 ms)
_SPEECH_THRESHOLD = 0.5   # speech probability threshold (0–1)
_SILENCE_MS = 600         # consecutive silence before utterance ends
_PRE_PAD_MS = 200         # audio kept before speech onset
_MIN_SPEECH_MS = 250      # ignore noise bursts shorter than this
_MAX_SPEECH_MS = 15_000   # force-flush utterances longer than this


class VAD:
    """Silero-based Voice Activity Detector.

    Splits a continuous 16 kHz audio stream into discrete utterances using the
    Silero VAD neural network. Thread-safe: each WebSocket connection owns its
    own instance.
    """

    def __init__(self, sample_rate: int = 16_000) -> None:
        if sample_rate != 16_000:
            raise ValueError("Silero VAD requires 16 kHz audio")
        self.sr = sample_rate

        logger.info("Loading Silero VAD model")
        self._model = load_silero_vad()
        self._model.eval()
        logger.info("Silero VAD ready")

        frame_ms = _FRAME_SAMPLES / sample_rate * 1_000  # 32 ms
        self._silence_limit = max(1, int(_SILENCE_MS / frame_ms))
        self._pre_pad = max(1, int(_PRE_PAD_MS / frame_ms))
        self._min_frames = max(1, int(_MIN_SPEECH_MS / frame_ms))
        self._max_frames = int(_MAX_SPEECH_MS / frame_ms)

        self._pending: np.ndarray = np.empty(0, dtype=np.float32)
        self._ring: list[np.ndarray] = []
        self._utterance: list[np.ndarray] = []
        self._speaking = False
        self._silence_count = 0

    # ------------------------------------------------------------------

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        """Accept raw samples. Returns a complete utterance array or None."""
        self._pending = np.concatenate([self._pending, chunk])
        result: Optional[np.ndarray] = None
        while len(self._pending) >= _FRAME_SAMPLES:
            frame = self._pending[:_FRAME_SAMPLES]
            self._pending = self._pending[_FRAME_SAMPLES:]
            r = self._step(frame)
            if r is not None:
                result = r
        return result

    def flush(self) -> Optional[np.ndarray]:
        """Force-emit any buffered speech (call on stop/disconnect)."""
        if self._speaking and len(self._utterance) >= self._min_frames:
            audio = np.concatenate(self._utterance)
            self._reset()
            return audio
        self._reset()
        return None

    # ------------------------------------------------------------------

    def _reset(self) -> None:
        self._ring = []
        self._utterance = []
        self._speaking = False
        self._silence_count = 0
        self._model.reset_states()

    def _step(self, frame: np.ndarray) -> Optional[np.ndarray]:
        with torch.no_grad():
            tensor = torch.from_numpy(frame)
            prob = self._model(tensor, self.sr).item()

        is_speech = prob >= _SPEECH_THRESHOLD

        if not self._speaking:
            self._ring.append(frame)
            if len(self._ring) > self._pre_pad:
                self._ring.pop(0)
            if is_speech:
                self._speaking = True
                self._silence_count = 0
                self._utterance = list(self._ring)
                self._ring = []
        else:
            self._utterance.append(frame)
            total = len(self._utterance)

            if is_speech:
                self._silence_count = 0
            else:
                self._silence_count += 1

            if self._silence_count >= self._silence_limit or total >= self._max_frames:
                if total >= self._min_frames:
                    audio = np.concatenate(self._utterance)
                    self._reset()
                    return audio
                self._reset()

        return None
