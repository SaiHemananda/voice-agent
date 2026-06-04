import io
import logging

import numpy as np
import soundfile as sf
from scipy import signal

logger = logging.getLogger(__name__)

TARGET_SR = 16_000


def decode_audio(data: bytes) -> np.ndarray:
    """Decode a WAV blob from the browser into a float32 mono 16 kHz array."""
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    except Exception as exc:
        raise ValueError(f"Audio decode failed: {exc}") from exc

    # Stereo → mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Resample if browser reported a different sample rate
    if sr != TARGET_SR:
        num_samples = int(round(len(audio) * TARGET_SR / sr))
        audio = signal.resample(audio, num_samples).astype(np.float32)

    return audio
