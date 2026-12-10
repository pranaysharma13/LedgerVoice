"""Microphone and speaker for `make talk`, plus WAV helpers (M2, D73).

Raw 16-bit mono PCM at 16 kHz everywhere (what the STT models expect, and what M0's
smoke check proved for TTS). `sounddevice` is imported only when a real device is
opened, so tests and the eval run on machines without PortAudio or a microphone.
On macOS the first recording asks to let the terminal app use the microphone.
"""

from __future__ import annotations

import io
import threading
import time
import wave
from collections.abc import Callable
from typing import Any, Protocol

SAMPLE_RATE = 16_000
MAX_RECORD_SECONDS = 30.0


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Raw 16-bit mono PCM -> a WAV file whose header sizes match the data."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm(data: bytes) -> tuple[bytes, int]:
    """A 16-bit mono WAV file -> (raw PCM, sample rate). Anything else is refused."""
    with wave.open(io.BytesIO(data), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("expected 16-bit mono WAV")
        return w.readframes(w.getnframes()), w.getframerate()


class Recorder(Protocol):
    def start(self) -> None: ...

    def stop(self) -> bytes:
        """Stop and return everything recorded since start() as raw PCM."""
        ...


class Player(Protocol):
    def play(self, pcm: bytes, sample_rate: int) -> float:
        """Play to the end; return the perf_counter time playback started."""
        ...


def _sounddevice() -> Any:
    try:
        import sounddevice  # type: ignore[import-untyped]
    except (ImportError, OSError) as exc:  # OSError: PortAudio library missing
        raise RuntimeError(
            f"audio is unavailable ({type(exc).__name__}: {exc}); "
            "run `make setup` and check the microphone permission"
        ) from None
    return sounddevice


class MicRecorder:
    """Records from the default microphone until stop(), at most MAX_RECORD_SECONDS."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, max_seconds: float = MAX_RECORD_SECONDS):
        self.sample_rate = sample_rate
        self._max_bytes = int(max_seconds * sample_rate) * 2
        self._chunks: list[bytes] = []
        self._size = 0
        self._lock = threading.Lock()
        self._stream: Any = None
        self.truncated = False

    def _callback(self, data: Any, frames: int, time_info: Any, status: Any) -> None:
        with self._lock:
            if self._size >= self._max_bytes:
                self.truncated = True
                return
            chunk = bytes(data)[: self._max_bytes - self._size]
            self._chunks.append(chunk)
            self._size += len(chunk)

    def start(self) -> None:
        sd = _sounddevice()
        self._chunks, self._size, self.truncated = [], 0, False
        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16", callback=self._callback
        )
        self._stream.start()

    def stop(self) -> bytes:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            return b"".join(self._chunks)


class SpeakerPlayer:
    """Plays raw PCM on the default output device and blocks until it has played."""

    def play(self, pcm: bytes, sample_rate: int) -> float:
        sd = _sounddevice()
        with sd.RawOutputStream(samplerate=sample_rate, channels=1, dtype="int16") as stream:
            started = time.perf_counter()
            stream.write(pcm)
        return started


class SilentPlayer:
    """No speaker (the voice eval): 'plays' instantly and records what it was given."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.played: list[bytes] = []
        self._clock = clock

    def play(self, pcm: bytes, sample_rate: int) -> float:
        self.played.append(pcm)
        return self._clock()
