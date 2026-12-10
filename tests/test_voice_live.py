"""Live: one real Cartesia round trip with the M2 client (D73).

A short sentence is spoken with /tts/bytes (sonic-3.6, raw 16 kHz PCM) and the audio
is sent straight back to batch /stt (ink-whisper). This proves the exact requests the
voice pipeline makes are accepted, that the audio format survives the round trip, and
that both calls land in the ledger with their credits. Under 100 credits
(44 characters of speech, plus a few seconds of audio at 3 credits per second).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ledgervoice.costs import CostLedger
from ledgervoice.voice.cartesia import CartesiaClient

pytestmark = pytest.mark.live

SENTENCE = "Move fifty dollars from checking to savings."


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def test_speech_round_trips_through_cartesia(tmp_path: Path) -> None:
    from ledgervoice.config import get_settings

    s = get_settings()
    s.require("cartesia_api_key")
    assert s.cartesia_api_key is not None
    ledger = CostLedger(tmp_path / "costs.jsonl")
    with CartesiaClient(
        s.cartesia_api_key.get_secret_value(),
        ledger=ledger,
        base_url=s.cartesia_base_url,
        version=s.cartesia_version,
        stt_model=s.cartesia_stt_model,
        tts_model=s.cartesia_tts_model,
        voice_id=s.cartesia_voice_id,
        session_id="live-test",
    ) as cartesia:
        speech = cartesia.speak(SENTENCE)
        assert 1.0 < speech.seconds < 10.0
        heard = cartesia.transcribe(speech.pcm, speech.sample_rate)

    got = words(heard.text)
    # the amount may come back as "fifty" or "$50"
    assert {"move", "checking", "savings"} <= set(got), heard.text
    assert "fifty" in got or "50" in heard.text, heard.text
    rows = [json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert [r["operation"] for r in rows] == ["POST /tts/bytes", "POST /stt"]
    assert all(r["est_credits"] > 0 and "error" not in r["meta"] for r in rows)
