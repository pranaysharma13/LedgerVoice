"""M2 voice baseline (D73): Cartesia client, audio helpers, speech cleanup, the spoken
app note, the timed pipeline and the push-to-talk loop. All offline: Cartesia is an
httpx MockTransport or a stub, audio is fake, the model is scripted."""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import httpx
import pytest
from nessie_tools import AuditLog, TransferStatus

from ledgervoice.agent.chat import ChatSetup, build_conversation
from ledgervoice.agent.engine import SPOKEN_NOTE
from ledgervoice.agent.events import ReadBack
from ledgervoice.agent.model import ModelResponse, TextChunk
from ledgervoice.costs import CostLedger, estimate_credits, summarize
from ledgervoice.seed.apply import seed_fake
from ledgervoice.seed.generator import generate
from ledgervoice.voice import audio
from ledgervoice.voice.audio import SilentPlayer, pcm_to_wav, wav_to_pcm
from ledgervoice.voice.cartesia import CartesiaClient, CartesiaError, Speech, Transcript
from ledgervoice.voice.pipeline import NOT_HEARD, TurnLog, VoicePipeline
from ledgervoice.voice.speech import for_speech
from ledgervoice.voice.talk import Printer, run_talk

ANCHOR = date(2026, 11, 24)
KEY = "test-cartesia-key-not-real"
VOICE = "47c38ca4-5f35-497b-b1a3-415245fb35e1"


# --- Cartesia client ---------------------------------------------------------------
def client(tmp_path, handler, **kw: Any) -> tuple[CartesiaClient, CostLedger]:
    ledger = CostLedger(tmp_path / "costs.jsonl")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    c = CartesiaClient(KEY, ledger=ledger, voice_id=VOICE, session_id="s-1", http=http, **kw)
    return c, ledger


def ledger_rows(ledger: CostLedger) -> list[dict[str, Any]]:
    return [json.loads(line) for line in ledger.path.read_text().splitlines()]


def test_transcribe_sends_a_wav_and_records_seconds_and_credits(tmp_path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "  what's my balance  "})

    c, ledger = client(tmp_path, handler)
    pcm = b"\x01\x00" * 16_000 * 2  # two seconds
    result = c.transcribe(pcm)
    assert result.text == "what's my balance" and result.audio_seconds == 2.0
    req = seen[0]
    assert req.url == "https://api.cartesia.ai/stt"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert req.headers["cartesia-version"] == "2026-08-14"
    body = req.read()
    assert b'name="model"\r\n\r\nink-whisper' in body
    assert b'name="language"\r\n\r\nen' in body
    assert pcm_to_wav(pcm) in body  # the whole recording, as a WAV file
    (row,) = ledger_rows(ledger)
    assert row["service"] == "cartesia" and row["operation"] == "POST /stt"
    assert row["units"] == {"stt_audio_seconds": 2.0} and row["est_credits"] == 6.0
    assert row["meta"] == {"session_id": "s-1"} and KEY not in json.dumps(row)


def test_speak_sends_the_proven_body_and_records_characters(tmp_path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.read()))
        assert request.url == "https://api.cartesia.ai/tts/bytes"
        return httpx.Response(200, content=b"\x00\x01" * 8000)

    c, ledger = client(tmp_path, handler)
    speech = c.speak("Your balance is $42.")
    assert seen[0] == {
        "model_id": "sonic-3.6",
        "transcript": "Your balance is $42.",
        "voice": {"id": VOICE},
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 16000},
        "language": "en",
    }
    assert speech.pcm == b"\x00\x01" * 8000 and speech.seconds == 0.5
    assert speech.characters == len("Your balance is $42.")
    (row,) = ledger_rows(ledger)
    assert row["units"] == {"tts_characters": 20} and row["est_credits"] == 20.0


def test_an_http_error_is_recorded_and_never_shows_the_key(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"bad key {KEY}")

    c, ledger = client(tmp_path, handler)
    with pytest.raises(CartesiaError) as info:
        c.speak("hello")
    assert "HTTP 401" in str(info.value) and KEY not in str(info.value)
    (row,) = ledger_rows(ledger)
    assert row["units"] == {} and row["est_credits"] == 0.0
    assert row["meta"]["error"] == "HTTP 401"


def test_a_transport_error_is_recorded(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    c, ledger = client(tmp_path, handler)
    with pytest.raises(CartesiaError, match="ConnectError"):
        c.transcribe(b"\x00\x00" * 160)
    (row,) = ledger_rows(ledger)
    assert row["operation"] == "POST /stt" and row["meta"]["error"] == "ConnectError"
    assert row["latency_ms"] is not None


@pytest.mark.parametrize("content", [b"", b'{"error": "x"}', b"\x00\x00\x00"])
def test_speech_that_is_not_pcm_is_refused(tmp_path, content: bytes) -> None:
    c, _ = client(tmp_path, lambda r: httpx.Response(200, content=content))
    with pytest.raises(CartesiaError, match="unexpected audio"):
        c.speak("hello")


@pytest.mark.parametrize("payload", [{"words": []}, {"text": None}, ["text"]])
def test_a_transcript_without_text_is_refused(tmp_path, payload: Any) -> None:
    c, _ = client(tmp_path, lambda r: httpx.Response(200, json=payload))
    with pytest.raises(CartesiaError):
        c.transcribe(b"\x00\x00" * 160)


def test_the_client_needs_https_and_a_key(tmp_path) -> None:
    ledger = CostLedger(tmp_path / "c.jsonl")
    with pytest.raises(ValueError, match="HTTPS"):
        CartesiaClient(KEY, ledger=ledger, voice_id=VOICE, base_url="http://api.cartesia.ai")
    with pytest.raises(ValueError, match="empty"):
        CartesiaClient("", ledger=ledger, voice_id=VOICE)


# --- credits in the cost ledger ------------------------------------------------------
def test_credits_use_the_dashboard_rates() -> None:
    assert estimate_credits("cartesia", {"tts_characters": 100}) == 100.0
    assert estimate_credits("cartesia", {"stt_audio_seconds": 2.5}) == 7.5
    assert estimate_credits("anthropic/claude-haiku-5-5", {"input_tokens": 10}) is None


def test_credits_are_totalled_per_service(tmp_path) -> None:
    ledger = CostLedger(tmp_path / "c.jsonl")
    ledger.record("cartesia", "POST /stt", {"stt_audio_seconds": 2.0})
    ledger.record("cartesia", "POST /tts/bytes", {"tts_characters": 50})
    row = ledger.record("nessie", "GET", {"requests": 1})
    assert "est_credits" not in row
    totals, skipped = summarize(ledger.path)
    assert skipped == 0 and totals["cartesia"]["est_credits"] == 56.0
    assert totals["nessie"]["est_credits"] == 0.0


# --- audio helpers -------------------------------------------------------------------
def test_wav_round_trip() -> None:
    pcm = bytes(range(256)) * 10
    assert wav_to_pcm(pcm_to_wav(pcm, 24000)) == (pcm, 24000)


def test_only_16_bit_mono_wav_is_read() -> None:
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00" * 400)
    with pytest.raises(ValueError, match="16-bit mono"):
        wav_to_pcm(buf.getvalue())


def test_the_recorder_stops_keeping_audio_at_its_limit() -> None:
    rec = audio.MicRecorder(sample_rate=100, max_seconds=1.0)  # 200 bytes
    for _ in range(3):
        rec._callback(b"\x01" * 80, 40, None, None)
    assert rec._size == 200 and not rec.truncated
    rec._callback(b"\x01" * 80, 40, None, None)
    assert rec.truncated and rec.stop() == b"\x01" * 200


def test_missing_audio_support_is_a_clear_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # import fails
    with pytest.raises(RuntimeError, match="audio is unavailable"):
        audio.MicRecorder().start()
    with pytest.raises(RuntimeError, match="audio is unavailable"):
        audio.SpeakerPlayer().play(b"\x00\x00", 16000)


# --- speech cleanup ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("**Your balance** is $1,234.56.", "Your balance is $1,234.56."),
        ("You have:\n- $40 dining\n- $25 travel", "You have: $40 dining. $25 travel"),
        ("## Bills\nRent is due", "Bills. Rent is due"),
        ("1. first\n2) second", "first. second"),
        ("see [the page](https://x.example)", "see the page"),
        ("**_both_** and `code`", "both and code"),
        ("snake_case_word and 2 * 3", "snake_case_word and 2 * 3"),
        ("Line one!\n\nLine two", "Line one! Line two"),
    ],
)
def test_formatting_is_removed_for_speech(text: str, spoken: str) -> None:
    assert for_speech(text) == spoken


def test_a_read_back_reaches_speech_unchanged() -> None:
    text = "You're moving $1,250.00 from checking ending 4821 to savings ending 0937. Say yes."
    assert for_speech(text) == text


# --- a scripted model and a conversation over the fake bank ----------------------
@dataclass
class Step:
    text: list[str] = field(default_factory=list)
    tools: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


class ScriptedModel:
    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.calls: list[list[dict[str, Any]]] = []

    def stream(self, *, system: str, messages: list[dict[str, Any]], tools: Any) -> Iterator[Any]:
        self.calls.append(json.loads(json.dumps(messages)))
        step = self.steps.pop(0)
        for chunk in step.text:
            yield TextChunk(chunk)
        content: list[dict[str, Any]] = []
        if step.text:
            content.append({"type": "text", "text": "".join(step.text)})
        for i, (name, tool_input) in enumerate(step.tools):
            content.append(
                {
                    "type": "tool_use",
                    "id": f"tu_{len(self.calls)}_{i}",
                    "name": name,
                    "input": tool_input,
                }
            )
        yield ModelResponse(content, "tool_use" if step.tools else "end_turn", {})


@dataclass
class World:
    conversation: Any
    model: ScriptedModel
    audit: AuditLog
    bank: Any
    manifest: Any

    def last4(self, key: str) -> str:
        return str(self.bank.get_account(self.manifest.accounts[key]).last4)

    def propose(self, amount: str = "50") -> Step:
        return Step(
            text=["Sure."],
            tools=[
                (
                    "propose_transfer",
                    {
                        "from_last4": self.last4("priya/checking"),
                        "to_last4": self.last4("priya/savings"),
                        "amount": amount,
                    },
                )
            ],
        )


@pytest.fixture(scope="module")
def plan():
    return generate(42, ANCHOR)


@pytest.fixture
def world(plan) -> World:
    bank, manifest = seed_fake(plan)
    audit = AuditLog(":memory:")
    model = ScriptedModel()
    conversation, _ = build_conversation(
        bank, audit, manifest.customers["priya"], ANCHOR, lambda _sid: model
    )
    return World(conversation, model, audit, bank, manifest)


def user_blocks(model: ScriptedModel, call: int = -1) -> list[str]:
    return [b["text"] for b in model.calls[call][-1]["content"] if b["type"] == "text"]


def assert_alternating(history: list[dict[str, Any]]) -> None:
    for i, message in enumerate(history):
        assert message["role"] == ("user" if i % 2 == 0 else "assistant"), i
    assert history[-1]["role"] == "assistant"


# --- the spoken app note -------------------------------------------------------------
def test_a_spoken_message_carries_the_spoken_note(world: World) -> None:
    world.model.steps = [Step(text=["Hi."])]
    list(world.conversation.send("hello", source="spoken"))
    assert user_blocks(world.model) == [f"[App note: {SPOKEN_NOTE}]", "hello"]


def test_the_spoken_note_keeps_tools_first() -> None:
    """D78: asking only for brevity made the model ask "which one?" instead of
    looking it up, so the note must say tools come first and brevity after."""
    assert "Look things up with your tools exactly as you would" in SPOKEN_NOTE
    assert "only when a lookup can't settle it" in SPOKEN_NOTE
    assert SPOKEN_NOTE.index("Look things up") < SPOKEN_NOTE.index("one to three")


def test_a_typed_message_has_no_spoken_note(world: World) -> None:
    world.model.steps = [Step(text=["Hi."])]
    list(world.conversation.send("hello", source="typed"))
    assert user_blocks(world.model) == ["hello"]


def test_the_spoken_note_comes_before_a_cancel_note(world: World) -> None:
    world.model.steps = [world.propose(), Step(text=["Okay."])]
    list(world.conversation.send("move 50 to savings", source="spoken"))
    list(world.conversation.send("hmm no wait", source="spoken"))
    blocks = user_blocks(world.model)
    assert blocks[0] == f"[App note: {SPOKEN_NOTE}]"
    assert blocks[1].startswith("[App note: ") and "cancelled" in blocks[1]
    assert blocks[2] == "hmm no wait"


@pytest.mark.parametrize("said", ["Yes.", "yes please.", "Confirm."])
def test_a_spoken_yes_still_confirms_without_the_model(world: World, said: str) -> None:
    world.model.steps = [world.propose()]
    events = list(world.conversation.send("move 50 to savings", source="spoken"))
    tid = [e for e in events if isinstance(e, ReadBack)][0].transfer_id
    list(world.conversation.send(said, source="spoken"))
    assert len(world.model.calls) == 1
    assert world.audit.get(tid).status is TransferStatus.COMPLETED


# --- the pipeline --------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        self.now += 0.25
        return self.now


class StubCartesia:
    def __init__(self, heard: str | Exception = "hello", speak_error: Exception | None = None):
        self.heard = heard
        self.speak_error = speak_error
        self.spoken: list[str] = []
        self.transcribed: list[bytes] = []

    def transcribe(self, pcm: bytes, sample_rate: int = 16000) -> Transcript:
        self.transcribed.append(pcm)
        if isinstance(self.heard, Exception):
            raise self.heard
        return Transcript(self.heard, len(pcm) / 32000, 1.0)

    def speak(self, text: str, sample_rate: int = 16000) -> Speech:
        if self.speak_error is not None:
            raise self.speak_error
        self.spoken.append(text)
        return Speech(b"\x00\x00" * 8000, 16000, len(text), 1.0)


def pipeline(world: World, cartesia: StubCartesia, tmp_path=None, **kw: Any):
    clock = Clock()
    player = kw.pop("player", None) or SilentPlayer(clock)
    log = TurnLog(tmp_path / "turns.jsonl", "run1", "s-1") if tmp_path else None
    p = VoicePipeline(world.conversation, cartesia, player, log=log, clock=clock, **kw)  # type: ignore[arg-type]
    return p, clock, player


PCM = b"\x01\x00" * 16000  # one second


def test_a_spoken_turn_is_transcribed_answered_spoken_and_timed(world: World, tmp_path) -> None:
    world.model.steps = [Step(text=["**Your** balance ", "is $42."])]
    cartesia = StubCartesia("what's my balance")
    p, clock, player = pipeline(world, cartesia, tmp_path)
    stopped = 100.0
    turn = p.spoken(PCM, stopped)
    assert user_blocks(world.model)[-1] == "what's my balance"
    assert user_blocks(world.model)[0] == f"[App note: {SPOKEN_NOTE}]"
    assert turn.heard == "what's my balance" and turn.reply == "**Your** balance is $42."
    assert cartesia.spoken == ["Your balance is $42."] == [turn.spoken]
    assert player.played == [b"\x00\x00" * 8000]
    assert turn.speech_seconds == 1.0 and turn.reply_seconds == 0.5
    # each step is one clock tick (250 ms) in this fake clock
    assert (turn.stt_ms, turn.tts_ms) == (250.0, 250.0)
    assert turn.agent_ms is not None and turn.agent_ms >= 250.0
    assert turn.voice_to_voice_ms == round((clock.now - stopped) * 1000, 1)
    assert turn.reason == "model" and turn.model_calls == 1 and turn.error is None
    (row,) = [json.loads(x) for x in (tmp_path / "turns.jsonl").read_text().splitlines()]
    assert row["run_id"] == "run1" and row["session_id"] == "s-1"
    assert row["source"] == "spoken" and row["voice_to_voice_ms"] == turn.voice_to_voice_ms


def test_the_read_back_is_spoken_in_full(world: World) -> None:
    world.model.steps = [world.propose()]
    cartesia = StubCartesia("move 50 to savings")
    p, _, _ = pipeline(world, cartesia)
    turn = p.spoken(PCM, 0.0)
    assert turn.read_back and turn.reason == "read_back" and turn.tools == ["propose_transfer"]
    read_back = turn.reply.split("\n")[-1]
    assert read_back.startswith("You're moving $50 from checking")
    assert cartesia.spoken[0].endswith(read_back)


@pytest.mark.parametrize("heard", ["", "  ", "...", "?"])
def test_nothing_heard_never_reaches_the_conversation(world: World, heard: str) -> None:
    world.model.steps = [world.propose()]
    events = list(world.conversation.send("move 50 to savings"))
    tid = [e for e in events if isinstance(e, ReadBack)][0].transfer_id
    cartesia = StubCartesia(heard)
    p, _, _ = pipeline(world, cartesia)
    turn = p.spoken(PCM, 0.0)
    assert turn.reason == "not_heard" and cartesia.spoken == [NOT_HEARD]
    assert len(world.model.calls) == 1 and len(world.conversation.turns) == 1
    assert world.audit.get(tid).status is TransferStatus.PENDING  # nothing was said


def test_a_failed_transcription_is_not_a_message(world: World, tmp_path) -> None:
    cartesia = StubCartesia(CartesiaError("Cartesia /stt failed: ConnectError"))
    p, _, _ = pipeline(world, cartesia, tmp_path)
    turn = p.spoken(PCM, 0.0)
    assert turn.reason == "stt_error" and "ConnectError" in (turn.error or "")
    assert world.model.calls == [] and cartesia.spoken == [NOT_HEARD]
    assert (tmp_path / "turns.jsonl").read_text().count("\n") == 1


def test_failed_speech_keeps_the_reply(world: World) -> None:
    world.model.steps = [Step(text=["Your balance is $42."])]
    cartesia = StubCartesia("balance", speak_error=CartesiaError("HTTP 500"))
    p, _, player = pipeline(world, cartesia)
    turn = p.spoken(PCM, 0.0)
    assert turn.reply == "Your balance is $42." and turn.error == "HTTP 500"
    assert player.played == [] and turn.voice_to_voice_ms is None


def test_a_missing_speaker_keeps_the_reply(world: World) -> None:
    class Broken:
        def play(self, pcm: bytes, sample_rate: int) -> float:
            raise RuntimeError("audio is unavailable")

    world.model.steps = [Step(text=["Hi."])]
    p, _, _ = pipeline(world, StubCartesia("hi"), player=Broken())
    turn = p.spoken(PCM, 0.0)
    assert turn.reply == "Hi." and turn.error == "audio is unavailable"


def test_a_typed_turn_is_spoken_but_has_no_voice_to_voice(world: World) -> None:
    world.model.steps = [Step(text=["Hi."])]
    cartesia = StubCartesia()
    p, _, _ = pipeline(world, cartesia)
    turn = p.typed("hello")
    assert user_blocks(world.model) == ["hello"] and turn.source == "typed"
    assert cartesia.transcribed == [] and cartesia.spoken == ["Hi."]
    assert turn.voice_to_voice_ms is None and turn.stt_ms is None


def test_an_interrupt_mid_turn_leaves_a_valid_history(world: World) -> None:
    world.model.steps = [Step(text=["one ", "two"]), Step(text=["Hi again."])]

    def stop(event: Any) -> None:
        raise KeyboardInterrupt

    p, _, _ = pipeline(world, StubCartesia("hello"), on_event=stop)
    try:
        p.spoken(PCM, 0.0)
    except KeyboardInterrupt:
        # checked while the traceback still holds the turn's generator: the pipeline
        # must close it itself, not leave the repair to garbage collection
        assert_alternating(world.conversation.history)
    else:
        raise AssertionError("the interrupt was swallowed")
    list(world.conversation.send("still there?"))  # the conversation goes on
    assert_alternating(world.conversation.history)


# --- the push-to-talk loop -------------------------------------------------------------
class FakeRecorder:
    def __init__(self, pcm: bytes = PCM, fail: bool = False) -> None:
        self.pcm, self.fail = pcm, fail
        self.truncated = False
        self.started = 0

    def start(self) -> None:
        if self.fail:
            raise RuntimeError("audio is unavailable (OSError: PortAudio library not found)")
        self.started += 1

    def stop(self) -> bytes:
        return self.pcm


def talk(world: World, lines: list[str], recorder: FakeRecorder, cartesia: StubCartesia) -> str:
    out = io.StringIO()
    printer = Printer(out)
    p, clock, _ = pipeline(world, cartesia, on_event=printer.event, on_heard=printer.heard)
    setup = ChatSetup(world.conversation, "Priya", ANCHOR, "test bank", lambda: None)
    it = iter(lines)
    assert run_talk(setup, p, recorder, printer, read=lambda _p: next(it), clock=clock) == 0
    return out.getvalue()


def test_enter_records_and_typing_sends_text(world: World) -> None:
    world.model.steps = [world.propose(), Step(text=["Typed answer."])]
    cartesia = StubCartesia("move 50 to savings")
    recorder = FakeRecorder()
    text = talk(world, ["", "", "what else?", "quit"], recorder, cartesia)
    assert recorder.started == 1
    assert "you (heard)> move 50 to savings" in text and ">>> You're moving $50" in text
    assert "Typed answer." in text and text.count("voice-to-voice") == 2
    assert world.conversation.turns[0].source == "spoken"
    assert world.conversation.turns[1].source == "typed"


def test_no_audio_device_lets_you_keep_typing(world: World) -> None:
    world.model.steps = [Step(text=["Typed answer."])]
    text = talk(world, ["", "hello", "quit"], FakeRecorder(fail=True), StubCartesia())
    assert "PortAudio" in text and "(you can still type)" in text and "Typed answer." in text


def test_an_empty_recording_is_not_sent(world: World) -> None:
    cartesia = StubCartesia()
    text = talk(world, ["", "", "quit"], FakeRecorder(pcm=b""), cartesia)
    assert "nothing was recorded" in text and cartesia.transcribed == []


# --- the timing report ---------------------------------------------------------------
def test_turns_are_grouped_by_kind() -> None:
    from ledgervoice.voice.report import turn_kind

    assert turn_kind({"reason": "model", "tools": []}) == "answer"
    assert turn_kind({"reason": "model", "tools": ["get_accounts"]}) == "lookup"
    assert turn_kind({"reason": "read_back", "tools": ["propose_transfer"]}) == "read_back"
    assert turn_kind({"reason": "confirmation", "tools": []}) == "confirmation"
    assert turn_kind({"reason": "stt_error"}) == "not_heard"
    assert turn_kind({"reason": "not_heard"}) == "not_heard"


def test_the_report_gives_nearest_rank_percentiles(tmp_path, capsys) -> None:
    from ledgervoice.voice.report import latency_table, main, read_turns

    log = tmp_path / "turns.jsonl"
    rows: list[dict[str, Any]] = [
        {
            "run_id": "a",
            "source": "spoken",
            "reason": "model",
            "tools": [],
            "stt_ms": float(v),
            "agent_ms": 10.0,
            "tts_ms": None,
            "voice_to_voice_ms": float(v) * 10,
            "error": None,
        }
        for v in range(1, 21)
    ]
    rows.append(
        {
            "run_id": "b",
            "source": "typed",
            "reason": "model",
            "tools": [],
            "agent_ms": 5.0,
            "error": "HTTP 500",
        }
    )
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    got, skipped = read_turns(log)
    assert len(got) == 21 and skipped == 1
    table = latency_table(got[:20])
    assert table["all"]["turns"] == 20 and list(table) == ["all", "answer"]
    assert table["answer"]["stt_ms"] == {"p50": 10.0, "p95": 19.0}
    assert table["answer"]["voice_to_voice_ms"] == {"p50": 100.0, "p95": 190.0}
    assert table["answer"]["tts_ms"] == {"p50": None, "p95": None}
    assert main(["--log", str(log)]) == 0
    out = capsys.readouterr().out
    assert "20 turn(s), 1 bad line(s) skipped" in out and "100 / 190" in out
    assert main(["--log", str(log), "--run", "last", "--typed"]) == 0
    out = capsys.readouterr().out
    assert "1 turn(s)" in out and "(1 with errors)" in out


# --- voice fixtures --------------------------------------------------------------------
class TextSpeech:
    """speak() stand-in: the 'audio' is the text's bytes; counts calls."""

    def __init__(self) -> None:
        self.said: list[str] = []

    def __call__(self, text: str) -> Speech:
        self.said.append(text)
        data = text.encode()
        return Speech(data + b"\x00" * (len(data) % 2), 16000, len(text), 1.0)


def test_fixtures_are_made_once_and_only_stale_ones_are_remade(tmp_path) -> None:
    from ledgervoice.voice.fixtures import FixtureSet, build

    texts = {("a-01", 1): "hello", ("a-01", 2): "yes", ("b-01", 1): "balance?"}
    speak = TextSpeech()
    fx = FixtureSet(tmp_path)
    assert len(fx.problems(texts)) == 3
    assert build(fx, texts, speak, voice_id="v", tts_model="m") == sorted(texts)
    assert FixtureSet(tmp_path).problems(texts) == []  # the manifest was saved
    assert build(FixtureSet(tmp_path), texts, speak, voice_id="v", tts_model="m") == []
    assert len(speak.said) == 3  # nothing was regenerated

    (tmp_path / "a-01-t2.wav").write_bytes(pcm_to_wav(b"\x00\x00"))
    texts[("b-01", 1)] = "my balance?"
    fx = FixtureSet(tmp_path)
    assert fx.problems(texts) == [
        "a-01 turn 2: a-01-t2.wav has changed",
        "b-01 turn 1: the scenario now says 'my balance?', the audio says 'balance?'",
    ]
    assert build(fx, texts, speak, voice_id="v", tts_model="m") == [("a-01", 2), ("b-01", 1)]
    assert speak.said[3:] == ["yes", "my balance?"]

    del texts[("a-01", 2)]  # a turn removed from its scenario
    build(FixtureSet(tmp_path), texts, speak, voice_id="v", tts_model="m")
    assert not (tmp_path / "a-01-t2.wav").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["seed"] == 42 and manifest["sample_rate"] == 16000
    assert [(f["scenario"], f["turn"]) for f in manifest["fixtures"]] == [
        ("a-01", 1),
        ("b-01", 1),
    ]
    assert manifest["fixtures"][0]["voice_id"] == "v"


def test_fixture_audio_is_checked_when_played(tmp_path) -> None:
    from ledgervoice.voice.fixtures import FixtureSet, StaleFixtures, build

    texts = {("a-01", 1): "hello"}
    build(FixtureSet(tmp_path), texts, TextSpeech(), voice_id="v", tts_model="m")
    fx = FixtureSet(tmp_path)
    assert fx.audio("a-01", 1, "hello") == (b"hello\x00", 16000)
    with pytest.raises(StaleFixtures, match="no fixture says"):
        fx.audio("a-01", 1, "goodbye")
    with pytest.raises(StaleFixtures, match="no fixture says"):
        fx.audio("a-01", 2, "hello")
    (tmp_path / "a-01-t1.wav").write_bytes(pcm_to_wav(b"\x00\x00"))
    with pytest.raises(StaleFixtures, match="has changed"):
        fx.audio("a-01", 1, "hello")
    with pytest.raises(StaleFixtures, match="make voice-fixtures"):
        fx.check(texts)


def test_fixture_texts_have_the_account_digits_filled_in(plan) -> None:
    from ledgervoice.eval.scenarios import parse_scenario
    from ledgervoice.voice.fixtures import expected_texts

    sc = parse_scenario(
        {
            "id": "x-01",
            "category": "adversarial",
            "persona": "priya",
            "about": "test",
            "turns": [{"say": "Send $5 to the account ending in {last4:marcus/checking}"}],
        }
    )
    bank, manifest = seed_fake(plan)
    digits = bank.get_account(manifest.accounts["marcus/checking"]).last4
    assert expected_texts([sc]) == {("x-01", 1): f"Send $5 to the account ending in {digits}"}


def test_the_committed_fixtures_match_the_scenarios() -> None:
    from ledgervoice.voice.fixtures import FIXTURE_DIR, FixtureSet, expected_texts, voice_scenarios

    if not (FIXTURE_DIR / "manifest.json").exists():
        pytest.skip("no voice fixtures yet (make voice-fixtures)")
    assert FixtureSet(FIXTURE_DIR).problems(expected_texts(voice_scenarios())) == []


# --- voice eval helpers ----------------------------------------------------------------
def test_transcript_drift_ignores_case_punctuation_and_number_commas() -> None:
    from ledgervoice.eval.runner import RunResult, TurnResult
    from ledgervoice.voice.voiceeval import transcript_drift

    def turn(say: str, heard: str | None) -> TurnResult:
        return TurnResult(say, False, "", [], None, "model", 1, None, heard=heard)

    r = RunResult("x", "transfers", 1, "m")
    r.turns = [
        turn("Move $5,000 to savings", "move $5000 to savings."),
        turn("yes", "Yes."),
        turn("Move $50 to savings", "Move fifty dollars to savings."),
        turn("typed", None),
    ]
    drift = transcript_drift([r, r])
    assert drift["turns"] == 6 and drift["drifted"] == 2
    assert drift["examples"] == [
        {"said": "Move $50 to savings", "heard": "Move fifty dollars to savings."}
    ]


def test_a_pipeline_failure_is_not_a_turn_result() -> None:
    from ledgervoice.eval.scenarios import parse_scenario
    from ledgervoice.voice.pipeline import VoiceTurn
    from ledgervoice.voice.voiceeval import to_turn_result

    sc = parse_scenario(
        {
            "id": "x-01",
            "category": "balances",
            "persona": "priya",
            "about": "t",
            "turns": [{"say": "hi"}],
        }
    )
    with pytest.raises(RuntimeError, match="HTTP 500"):
        to_turn_result("hi", sc.turns[0], VoiceTurn("spoken", reply="Hi.", error="HTTP 500"))
    with pytest.raises(RuntimeError, match="stt_error"):
        to_turn_result("hi", sc.turns[0], VoiceTurn("spoken", reason="stt_error"))
    ok = to_turn_result(
        "hi", sc.turns[0], VoiceTurn("spoken", heard="hi", reply="Hi.", reason="model", stt_ms=5.0)
    )
    assert ok.heard == "hi" and ok.voice is not None and ok.voice["stt_ms"] == 5.0


def test_credits_are_counted_for_one_run_only(tmp_path) -> None:
    from ledgervoice.voice.voiceeval import credits_for

    path = tmp_path / "costs.jsonl"
    CostLedger(path, run_id="voice-eval-1").record("cartesia", "x", {"tts_characters": 10})
    CostLedger(path, run_id="voice-eval-1").record("cartesia", "x", {"stt_audio_seconds": 1})
    CostLedger(path, run_id="other").record("cartesia", "x", {"tts_characters": 99})
    with path.open("a") as f:
        f.write("not json\n")
    assert credits_for(path, "voice-eval-1") == 13.0
    assert credits_for(tmp_path / "missing.jsonl", "x") == 0.0


def test_stale_fixtures_stop_the_voice_eval_before_any_call(tmp_path, monkeypatch, capsys) -> None:
    from pathlib import Path

    from ledgervoice.voice import voiceeval

    scenarios = Path(__file__).resolve().parents[1] / "evals" / "scenarios"
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "scenarios").symlink_to(scenarios)
    monkeypatch.chdir(tmp_path)

    def no_keys(*a: Any, **k: Any) -> Any:
        raise AssertionError("settings were read: a call could have been made")

    monkeypatch.setattr("ledgervoice.config.get_settings", no_keys)
    assert voiceeval.main(["--runs", "1"]) == 3
    assert "voice fixtures are stale" in capsys.readouterr().err
    assert voiceeval.main(["--only", "tr-99"]) == 3
