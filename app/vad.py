import numpy as np
from typing import Optional

_FRAME_MS = 30
_SPEECH_RMS = 0.015       # RMS threshold for speech vs. silence
_SILENCE_MS = 600         # consecutive silence before utterance ends
_PRE_PAD_MS = 200         # audio kept before speech onset
_MIN_SPEECH_MS = 250      # ignore noise bursts shorter than this
_MAX_SPEECH_MS = 15_000   # force-flush utterances longer than this


class VAD:
    """Energy-based Voice Activity Detector.

    Splits a continuous audio stream into discrete utterances by tracking
    RMS energy per 30 ms frame. Thread-safe: each WebSocket connection
    owns its own instance.
    """

    def __init__(self, sample_rate: int = 16_000) -> None:
        self.sr = sample_rate
        self._frame_len = int(sample_rate * _FRAME_MS / 1_000)
        self._silence_limit = max(1, int(_SILENCE_MS / _FRAME_MS))
        self._pre_pad = max(1, int(_PRE_PAD_MS / _FRAME_MS))
        self._min_frames = max(1, int(_MIN_SPEECH_MS / _FRAME_MS))
        self._max_frames = int(_MAX_SPEECH_MS / _FRAME_MS)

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
        while len(self._pending) >= self._frame_len:
            frame = self._pending[: self._frame_len]
            self._pending = self._pending[self._frame_len :]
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

    def _rms(self, frame: np.ndarray) -> float:
        return float(np.sqrt(np.mean(frame**2)))

    def _reset(self) -> None:
        self._ring = []
        self._utterance = []
        self._speaking = False
        self._silence_count = 0

    def _step(self, frame: np.ndarray) -> Optional[np.ndarray]:
        is_speech = self._rms(frame) >= _SPEECH_RMS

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
