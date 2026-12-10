"""One voice turn, start to finish, timed (M2, D73).

    recording stops -> Cartesia /stt -> Conversation.send(text, "spoken")
      -> whole reply -> for_speech() -> Cartesia /tts/bytes -> played to the end

Nothing streams (D10): each step waits for the previous one to finish, which is the
baseline M3 has to beat. Every turn writes one line to a JSONL log with the step
times; "voice to voice" runs from the moment recording stopped to the moment the
reply started playing.

Safety is untouched: the transcript goes to the same engine, so the safety session
sees it first and only a whole-message clear yes confirms (D26, D53). An empty
transcript is not a message: nothing is sent, so a pending transfer stays pending
until the customer actually says something. The read-back is also printed by the
caller, so it is seen even if speech generation fails.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ledgervoice.agent.engine import Conversation
from ledgervoice.agent.events import (
    Event,
    ReadBack,
    RuntimeReply,
    Source,
    TextDelta,
    ToolStarted,
    TurnEnded,
)
from ledgervoice.voice.audio import SAMPLE_RATE, Player
from ledgervoice.voice.cartesia import CartesiaClient, CartesiaError
from ledgervoice.voice.speech import for_speech

NOT_HEARD = "Sorry, I didn't catch that. Could you say it again?"
_LOG_LOCK = threading.Lock()


@dataclass
class VoiceTurn:
    """What one turn did and how long each step took (milliseconds)."""

    source: Source
    heard: str = ""  # the transcript (or the typed text)
    reply: str = ""  # everything shown, in order
    spoken: str = ""  # what went to speech generation
    reason: str = ""  # how the engine's turn ended, or "not_heard" / "stt_error"
    tools: list[str] = field(default_factory=list)
    read_back: bool = False
    read_back_id: str | None = None  # the transfer whose read-back was spoken
    speech_seconds: float | None = None  # how long the customer spoke
    stt_ms: float | None = None
    agent_ms: float | None = None
    agent_first_output_ms: float | None = None
    model_calls: int = 0
    tts_ms: float | None = None
    tts_characters: int = 0
    reply_seconds: float | None = None  # length of the spoken reply
    voice_to_voice_ms: float | None = None  # recording stopped -> reply starts playing
    error: str | None = None


class TurnLog:
    """Appends one JSON line per turn (`.data/voice/turns.jsonl` for `make talk`)."""

    def __init__(self, path: Path, run_id: str, session_id: str) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.session_id = session_id

    def write(self, turn: VoiceTurn) -> None:
        row = {"ts": time.time(), "run_id": self.run_id, "session_id": self.session_id}
        row.update(asdict(turn))
        line = json.dumps(row) + "\n"
        with _LOG_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)


class VoicePipeline:
    def __init__(
        self,
        conversation: Conversation,
        cartesia: CartesiaClient,
        player: Player,
        *,
        log: TurnLog | None = None,
        on_event: Callable[[Event], None] | None = None,
        on_heard: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._conversation = conversation
        self._cartesia = cartesia
        self._player = player
        self._log = log
        self._on_event = on_event
        self._on_heard = on_heard
        self._clock = clock

    def spoken(self, pcm: bytes, stopped_at: float, sample_rate: int = SAMPLE_RATE) -> VoiceTurn:
        """A finished recording; `stopped_at` is when the customer stopped speaking."""
        turn = VoiceTurn("spoken", speech_seconds=round(len(pcm) / (2 * sample_rate), 2))
        try:
            t0 = self._clock()
            try:
                transcript = self._cartesia.transcribe(pcm, sample_rate)
            except CartesiaError as exc:
                turn.reason, turn.error = "stt_error", str(exc)
                self._say(turn, NOT_HEARD, stopped_at)
                return turn
            turn.stt_ms = _ms(self._clock() - t0)
            turn.heard = transcript.text
            if self._on_heard is not None:
                self._on_heard(transcript.text)
            if not _has_words(transcript.text):
                turn.reason = "not_heard"
                self._say(turn, NOT_HEARD, stopped_at)
                return turn
            self._agent(turn, transcript.text, "spoken")
            self._say(turn, turn.reply, stopped_at)
            return turn
        finally:
            self._write(turn)

    def typed(self, text: str) -> VoiceTurn:
        """A typed message; the reply is still spoken (same engine and session)."""
        turn = VoiceTurn("typed", heard=text)
        try:
            self._agent(turn, text, "typed")
            self._say(turn, turn.reply, None)
            return turn
        finally:
            self._write(turn)

    # --- steps ---------------------------------------------------------------------
    def _agent(self, turn: VoiceTurn, text: str, source: Source) -> None:
        t0 = self._clock()
        parts: list[str] = []
        events = self._conversation.send(text, source=source)
        try:
            self._consume(turn, events, parts)
        finally:
            events.close()  # e.g. Ctrl-C: the engine repairs its history at once (R3-02)
        turn.agent_ms = _ms(self._clock() - t0)
        turn.reply = "".join(parts).strip()

    def _consume(self, turn: VoiceTurn, events: Iterator[Event], parts: list[str]) -> None:
        for event in events:
            if self._on_event is not None:
                self._on_event(event)
            if isinstance(event, TextDelta):
                parts.append(event.text)
            elif isinstance(event, (ReadBack, RuntimeReply)):
                if parts and not parts[-1].endswith("\n"):
                    parts.append("\n")
                parts.append(event.text)
                if isinstance(event, ReadBack):
                    turn.read_back, turn.read_back_id = True, event.transfer_id
            elif isinstance(event, TurnEnded):
                turn.reason = event.reason
                turn.model_calls = event.model_calls
                turn.agent_first_output_ms = event.first_output_ms
            elif isinstance(event, ToolStarted):
                turn.tools.append(event.name)

    def _say(self, turn: VoiceTurn, text: str, stopped_at: float | None) -> None:
        turn.spoken = for_speech(text)
        if not turn.spoken:
            return
        t0 = self._clock()
        try:
            speech = self._cartesia.speak(turn.spoken)
        except CartesiaError as exc:  # the reply is still on screen
            turn.error = str(exc)
            return
        turn.tts_ms = _ms(self._clock() - t0)
        turn.tts_characters = speech.characters
        turn.reply_seconds = round(speech.seconds, 2)
        try:
            started = self._player.play(speech.pcm, speech.sample_rate)
        except RuntimeError as exc:  # no speaker / PortAudio; the reply is on screen
            turn.error = str(exc)
            return
        if stopped_at is not None:
            turn.voice_to_voice_ms = _ms(started - stopped_at)

    def _write(self, turn: VoiceTurn) -> None:
        if self._log is not None:
            self._log.write(turn)


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _has_words(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def summary_line(turn: VoiceTurn) -> str:
    """One line of timings for the terminal."""

    def ms(value: float | None) -> str:
        return "-" if value is None else f"{value:,.0f}"

    return (
        f"[{turn.source}] stt {ms(turn.stt_ms)} · agent {ms(turn.agent_ms)} · "
        f"tts {ms(turn.tts_ms)} · voice-to-voice {ms(turn.voice_to_voice_ms)} ms"
    )
