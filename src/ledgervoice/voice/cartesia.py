"""Cartesia speech-to-text and text-to-speech over plain REST (M2, D73).

Non-streaming on purpose (D10): a whole recording goes to batch `/stt` (only the
`ink-whisper` family is accepted there), and a whole reply goes to `/tts/bytes`.
Streaming arrives with Pipecat in M3.

Every call writes one cost-ledger line (service "cartesia"), including failures,
with the units Cartesia bills: seconds of audio for STT, characters for TTS (the
ledger turns them into estimated credits, D73). The API key travels only in a
header, never in a URL, and is scrubbed from any error text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from ledgervoice.costs import CostLedger
from ledgervoice.voice.audio import SAMPLE_RATE, pcm_to_wav

SERVICE = "cartesia"


class CartesiaError(Exception):
    """A Cartesia call failed. The message never contains the API key."""


@dataclass(frozen=True)
class Transcript:
    text: str
    audio_seconds: float
    latency_ms: float


@dataclass(frozen=True)
class Speech:
    pcm: bytes  # raw 16-bit mono little-endian
    sample_rate: int
    characters: int
    latency_ms: float  # request sent -> whole file received (not first byte)

    @property
    def seconds(self) -> float:
        return len(self.pcm) / (2 * self.sample_rate)


class CartesiaClient:
    def __init__(
        self,
        api_key: str,
        *,
        ledger: CostLedger,
        base_url: str = "https://api.cartesia.ai",
        version: str = "2026-08-14",
        stt_model: str = "ink-whisper",
        tts_model: str = "sonic-3.6",
        voice_id: str,
        session_id: str | None = None,
        http: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not base_url.startswith("https://"):
            raise ValueError("Cartesia must be reached over HTTPS")
        if not api_key:
            raise ValueError("CARTESIA_API_KEY is empty")
        self._key = api_key
        self._ledger = ledger
        self._base = base_url.rstrip("/")
        self._stt_model = stt_model
        self._tts_model = tts_model
        self._voice = voice_id
        self.session_id = session_id
        self._owns_http = http is None
        self._http = http or httpx.Client(timeout=timeout)
        self._headers = {"Authorization": f"Bearer {api_key}", "Cartesia-Version": version}

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> CartesiaClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- speech to text --------------------------------------------------------------
    def transcribe(self, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> Transcript:
        """A whole recording (raw 16-bit mono PCM) -> text."""
        seconds = round(len(pcm) / (2 * sample_rate), 2)
        wav = pcm_to_wav(pcm, sample_rate)
        response = self._post(
            "/stt",
            "POST /stt",
            {"stt_audio_seconds": seconds},
            files={"file": ("speech.wav", wav, "audio/wav")},
            data={"model": self._stt_model, "language": "en"},
        )
        data = _json(response)
        text = data.get("text")
        if not isinstance(text, str):
            raise CartesiaError("Cartesia /stt returned no text")
        return Transcript(text.strip(), seconds, response.elapsed_ms)

    # --- text to speech --------------------------------------------------------------
    def speak(self, text: str, sample_rate: int = SAMPLE_RATE) -> Speech:
        """Text -> raw 16-bit mono PCM, the whole file in one response."""
        if not text.strip():
            raise ValueError("nothing to say")
        body = {
            "model_id": self._tts_model,
            "transcript": text,
            "voice": {"id": self._voice},  # the shape M0's smoke check proved
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": sample_rate,
            },
            "language": "en",
        }
        response = self._post(
            "/tts/bytes", "POST /tts/bytes", {"tts_characters": len(text)}, json=body
        )
        pcm = response.content
        if not pcm or pcm.startswith(b"{") or len(pcm) % 2:
            raise CartesiaError(f"Cartesia /tts/bytes returned unexpected audio ({len(pcm)} bytes)")
        return Speech(pcm, sample_rate, len(text), response.elapsed_ms)

    # --- plumbing --------------------------------------------------------------------
    def _post(self, path: str, operation: str, units: dict[str, float], **kwargs: Any) -> _Timed:
        started = time.perf_counter()
        error: str | None = None
        try:
            response = self._http.post(self._base + path, headers=self._headers, **kwargs)
        except httpx.HTTPError as exc:
            error = type(exc).__name__
            raise CartesiaError(f"Cartesia {path} failed: {error}") from None
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            if error is not None:  # failed requests consume no credits
                self._record(operation, {}, elapsed, error=error)
        if response.is_error:
            self._record(operation, {}, elapsed, error=f"HTTP {response.status_code}")
            detail = response.text[:200].replace(self._key, "***")
            raise CartesiaError(f"Cartesia {path} returned HTTP {response.status_code}: {detail}")
        self._record(operation, units, elapsed)
        return _Timed(response, elapsed)

    def _record(
        self, operation: str, units: dict[str, float], elapsed: float, *, error: str | None = None
    ) -> None:
        meta: dict[str, Any] = {"session_id": self.session_id}
        if error is not None:
            meta["error"] = error
        self._ledger.record(SERVICE, operation, units, latency_ms=elapsed, **meta)


@dataclass(frozen=True)
class _Timed:
    response: httpx.Response
    elapsed_ms: float

    @property
    def content(self) -> bytes:
        return self.response.content


def _json(timed: _Timed) -> dict[str, Any]:
    try:
        data = timed.response.json()
    except ValueError:
        raise CartesiaError("Cartesia returned a response that is not JSON") from None
    if not isinstance(data, dict):
        raise CartesiaError("Cartesia returned an unexpected JSON shape")
    return data
