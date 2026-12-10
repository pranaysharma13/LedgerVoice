"""`make talk` / `make talk-live`: push-to-talk voice in the terminal (M2, D73).

    Press Enter to start speaking, Enter again to stop. Or type a message and press
    Enter: it goes to the same conversation, and the reply is spoken either way.

The bank setup is the chat's (D61): `make talk` uses an in-memory copy of the seed,
`make talk-live` the live Nessie seed (transfers move sandbox money). Claude and
Cartesia are both called, so both cost a little; every call is in the cost ledger
with this conversation's session id, and every turn's timings go to
.data/voice/turns.jsonl (`make voice-report` summarises them).
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import TextIO

from ledgervoice.agent.chat import (
    PERSONA_KEYS,
    TOOL_LABELS,
    ChatSetup,
    anthropic_model_factory,
    setup_fake,
    setup_live,
)
from ledgervoice.agent.events import Event, ReadBack, RuntimeReply, TextDelta, ToolStarted
from ledgervoice.costs import CostLedger
from ledgervoice.voice.audio import (
    MAX_RECORD_SECONDS,
    MicRecorder,
    Player,
    Recorder,
    SpeakerPlayer,
)
from ledgervoice.voice.cartesia import CartesiaClient
from ledgervoice.voice.pipeline import TurnLog, VoicePipeline, summary_line

TURN_LOG = Path(".data/voice/turns.jsonl")
QUIT = {"quit", "exit"}


class Printer:
    """Prints a turn's events as they arrive (the same marks as `make chat`)."""

    def __init__(self, out: TextIO) -> None:
        self.out = out
        self.mid_line = False

    def heard(self, text: str) -> None:
        self.out.write(f"you (heard)> {text}\nagent> ")
        self.out.flush()

    def event(self, event: Event) -> None:
        o = self.out
        if isinstance(event, TextDelta):
            o.write(event.text)
            self.mid_line = True
        elif isinstance(event, ToolStarted):
            o.write(
                ("\n" if self.mid_line else "")
                + f"  ({TOOL_LABELS.get(event.name, event.name)}...)\n"
            )
            self.mid_line = False
        elif isinstance(event, ReadBack):
            o.write(("\n" if self.mid_line else "") + f"  >>> {event.text}\n")
            self.mid_line = False
        elif isinstance(event, RuntimeReply):
            o.write(("\n" if self.mid_line else "") + event.text + "\n")
            self.mid_line = False
        o.flush()

    def end_turn(self) -> None:
        if self.mid_line:
            self.out.write("\n")
        self.mid_line = False


def run_talk(
    setup: ChatSetup,
    pipeline: VoicePipeline,
    recorder: Recorder,
    printer: Printer,
    *,
    read: Callable[[str], str] = input,
    clock: Callable[[], float] = time.perf_counter,
    timing: bool = True,
) -> int:
    out = printer.out
    out.write(
        f"LedgerVoice voice: talking as {setup.customer_name} ({setup.bank_label}; "
        f"today is {setup.today.isoformat()}).\n"
        "Press Enter to speak and Enter again to stop, or type a message. 'quit' to leave.\n"
    )
    while True:
        try:
            line = read("\n[Enter] speak · or type> ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            return 0
        if line.lower() in QUIT:
            return 0
        try:
            if line:
                out.write("agent> ")
                turn = pipeline.typed(line)
            else:
                try:
                    recorder.start()
                except RuntimeError as exc:  # no PortAudio, no microphone, ...
                    out.write(f"  ! {exc}\n  (you can still type)\n")
                    continue
                try:
                    read("  ● recording... press Enter to stop ")
                finally:
                    stopped = clock()
                    pcm = recorder.stop()
                if not pcm:
                    out.write("  (nothing was recorded; check the microphone permission)\n")
                    continue
                if getattr(recorder, "truncated", False):
                    out.write(f"  (recording stopped at the {MAX_RECORD_SECONDS:.0f} s limit)\n")
                turn = pipeline.spoken(pcm, stopped)
        except KeyboardInterrupt:
            printer.end_turn()
            out.write("(interrupted)\n")
            continue
        printer.end_turn()
        if turn.error:
            out.write(f"  ! {turn.error}\n")
        if timing:
            out.write(f"  {summary_line(turn)}\n")


def cartesia_from_settings(
    session_id: str, *, voice_id: str | None = None, ledger: CostLedger | None = None
) -> CartesiaClient:
    from ledgervoice.config import get_settings

    s = get_settings()
    s.require("cartesia_api_key")
    assert s.cartesia_api_key is not None
    return CartesiaClient(
        s.cartesia_api_key.get_secret_value(),
        ledger=ledger or CostLedger(s.cost_ledger_path),
        base_url=s.cartesia_base_url,
        version=s.cartesia_version,
        stt_model=s.cartesia_stt_model,
        tts_model=s.cartesia_tts_model,
        voice_id=voice_id or s.cartesia_voice_id,
        session_id=session_id,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ledgervoice.voice")
    parser.add_argument("--live", action="store_true", help="use the live seed (make seed-live)")
    parser.add_argument("--persona", choices=PERSONA_KEYS, default="priya")
    parser.add_argument("--seed", type=int, default=42, help="fake bank only")
    parser.add_argument("--anchor", type=date.fromisoformat, help="fake bank only: seed date")
    parser.add_argument("--quiet", action="store_true", help="don't print step timings")
    args = parser.parse_args(argv)

    from ledgervoice.config import get_settings

    settings = get_settings()
    settings.require("cartesia_api_key")  # fail before the bank is set up
    make_model = anthropic_model_factory()
    if args.live:
        setup = setup_live(args.persona, settings.ledgervoice_today, make_model)
    else:
        anchor = args.anchor or settings.ledgervoice_today or date.today()
        setup = setup_fake(args.persona, args.seed, anchor, make_model)
    session = setup.conversation.session_id
    cartesia = cartesia_from_settings(session)
    printer = Printer(sys.stdout)
    player: Player = SpeakerPlayer()
    pipeline = VoicePipeline(
        setup.conversation,
        cartesia,
        player,
        log=TurnLog(TURN_LOG, run_id=uuid.uuid4().hex[:8], session_id=session),
        on_event=printer.event,
        on_heard=printer.heard,
    )
    try:
        return run_talk(setup, pipeline, MicRecorder(), printer, timing=not args.quiet)
    finally:
        cartesia.close()
        setup.close()
