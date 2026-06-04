# ASR Chat

Real-time speech-to-text in the browser, powered by [Whisper](https://github.com/openai/whisper) running locally on Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

## How it works

```
Browser mic → AudioWorklet → WebSocket → VAD → Whisper (MLX) → transcript
```

1. The browser captures raw PCM audio via the Web Audio API (`AudioWorklet`).
2. Chunks (~170 ms) are streamed over a WebSocket to the FastAPI backend.
3. An energy-based VAD segments the stream into discrete utterances.
4. Each utterance is transcribed by `mlx-whisper` on a background thread.
5. The transcript is sent back over the WebSocket and displayed in real time.

## Requirements

- **macOS** with Apple Silicon (M1/M2/M3/M4) — MLX runs only on Apple Silicon.
- Python 3.12+

## Setup

```bash
python -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser, click **Start**, and speak.

On the first run the model weights are downloaded from Hugging Face (~800 MB for the default model).

## Configuration

Settings are read from environment variables or a `.env` file in the project root.

| Variable | Default | Description |
|---|---|---|
| `MODEL_REPO` | `mlx-community/whisper-large-v3-turbo` | HuggingFace repo for the MLX Whisper model |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Bind port |
| `LOG_LEVEL` | `info` | Logging verbosity (`debug`, `info`, `warning`, `error`) |

Example `.env`:

```
MODEL_REPO=mlx-community/whisper-small
LOG_LEVEL=debug
```

Other MLX Whisper models available at [huggingface.co/mlx-community](https://huggingface.co/mlx-community?search=whisper).

## Project layout

```
app/
  main.py     # FastAPI app, WebSocket handler, audio resampling
  asr.py      # ASREngine wrapping mlx-whisper
  vad.py      # Energy-based Voice Activity Detector
  audio.py    # WAV decode + resample utilities
  config.py   # Pydantic settings
static/
  index.html  # Single-file frontend (AudioWorklet + WebSocket client)
requirements.txt
```

## API

| Endpoint | Description |
|---|---|
| `GET /` | Serves the frontend |
| `GET /health` | Returns `{"status": "ok", "model": "..."}` |
| `WS /ws/transcribe` | Streaming ASR WebSocket |

### WebSocket protocol

**Client → Server**

| Message | Type | Description |
|---|---|---|
| `{"type": "config", "sample_rate": <int>}` | JSON | Sent once on connect with the browser's native sample rate |
| `<raw bytes>` | Binary | Float32 PCM audio chunk |
| `{"type": "stop"}` | JSON | Signal end of recording |

**Server → Client**

| Message | Description |
|---|---|
| `{"type": "transcript", "text": "...", "language": "...", "is_final": true}` | Completed utterance |
| `{"type": "stopped"}` | Acknowledgement after `stop` |

## VAD behaviour

The VAD segments audio using RMS energy per 30 ms frame:

- Speech starts when RMS ≥ 0.015
- Utterance ends after 600 ms of consecutive silence
- Minimum utterance length: 250 ms (shorter bursts are dropped)
- Maximum utterance length: 15 s (force-flushed)
- 200 ms of pre-speech audio is prepended to each utterance to avoid clipping
