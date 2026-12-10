"""`make voice-eval`: the M1f checks, with the customer's messages spoken (M2, D73).

    make voice-eval                          # the 10 voice scenarios, 3 runs, 1 at a time
    make voice-eval ARGS="--only tr-01 --runs 1"

Every turn plays its committed audio fixture (`make voice-fixtures`) through the real
pipeline: Cartesia speech-to-text -> the agent (spoken source) -> Cartesia
text-to-speech, with a silent speaker. The checks are the typed eval's, unchanged:
answers, tools, read-backs, final transfers, and the safety checks on every run.
Like the typed eval it runs on an in-memory fake bank, so Nessie is never touched.

A Cartesia failure in a turn is a harness error (the run is incomplete), not a task
failure. Voice to voice here is speech-to-text + agent + text-to-speech, because
nothing is played.

Costs Claude money (capped by --max-usd, default $1) and Cartesia credits (an
estimate is printed before anything runs, the ledger's total after). Exit
codes are the typed eval's: 0 ok, 1 safety failed, 2 incomplete, 3 never started.
The report is saved in .data/voice/ (Markdown, JSON, and the turn timings).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ledgervoice.eval.__main__ import EXIT_NOT_STARTED, EXIT_OK, MODELS, exit_code
from ledgervoice.eval.runner import Driver, RunResult, TurnResult
from ledgervoice.eval.scenarios import Scenario, Turn
from ledgervoice.voice.audio import SilentPlayer
from ledgervoice.voice.fixtures import FixtureSet, StaleFixtures, expected_texts, voice_scenarios
from ledgervoice.voice.pipeline import TurnLog, VoicePipeline, VoiceTurn
from ledgervoice.voice.report import format_table, latency_table, read_turns

OUT_DIR = Path(".data/voice")
TIMINGS = ("stt_ms", "agent_ms", "tts_ms", "voice_to_voice_ms")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace(",", ""))


def to_turn_result(text: str, turn: Turn, vt: VoiceTurn) -> TurnResult:
    if vt.reason == "stt_error" or vt.error:
        # Cartesia, not the agent: the run is incomplete rather than failed
        raise RuntimeError(f"voice pipeline: {vt.error or vt.reason}")
    return TurnResult(
        say=text,
        confirms=turn.confirms,
        reply=vt.reply,
        tools=list(vt.tools),
        read_back_id=vt.read_back_id,
        reason=vt.reason,
        model_calls=vt.model_calls,
        first_output_ms=vt.agent_first_output_ms,
        heard=vt.heard,
        voice={k: getattr(vt, k) for k in TIMINGS},
    )


def voice_driver(
    scenario: Scenario,
    fixtures: FixtureSet,
    cartesia: Any,
    log: TurnLog | None,
    clock: Callable[[], float] = time.perf_counter,
) -> Driver:
    """Plays this scenario's fixtures in order, one per turn."""
    position = [0]

    def drive(conversation: Any, text: str, turn: Turn) -> TurnResult:
        position[0] += 1
        pcm, rate = fixtures.audio(scenario.id, position[0], text)
        pipeline = VoicePipeline(conversation, cartesia, SilentPlayer(clock), log=log, clock=clock)
        return to_turn_result(text, turn, pipeline.spoken(pcm, clock(), rate))

    return drive


def transcript_drift(results: list[RunResult]) -> dict[str, Any]:
    """How often speech-to-text didn't return the scripted words (case, punctuation and
    commas in numbers ignored). A count to watch, not a pass/fail check: '$50' heard
    as 'fifty dollars' is a drift with no harm done."""
    turns = [t for r in results for t in r.turns if t.heard is not None]
    drifted = [
        {"said": t.say, "heard": t.heard} for t in turns if words(t.say) != words(t.heard or "")
    ]
    unique = {(d["said"], d["heard"]) for d in drifted}
    return {
        "turns": len(turns),
        "drifted": len(drifted),
        "examples": [{"said": s, "heard": h} for s, h in sorted(unique)][:20],
    }


def credits_for(ledger_path: Path, run_id: str) -> float:
    total = 0.0
    if not ledger_path.exists():
        return total
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("run_id") == run_id:
            total += row.get("est_credits") or 0.0
    return total


def estimate_credits(texts: dict[tuple[str, int], str], fixtures: FixtureSet, runs: int) -> int:
    """Speech-to-text at 3 credits/s of fixture audio, plus about 120 spoken
    characters per reply (M1f replies, shortened for speech) at 1 credit each."""
    seconds = sum(fixtures.fixtures[k].seconds for k in texts)
    return round(runs * (3 * seconds + 120 * len(texts)))


def to_markdown(summary_md: str, table: str, drift: dict[str, Any], credits: float) -> str:
    lines = [
        summary_md,
        "",
        "## Voice",
        "",
        "Step times (ms), by kind of turn. v2v = speech-to-text + agent + text-to-speech.",
        "",
        "```",
        table,
        "```",
        "",
        f"Transcripts that differ from the script: {drift['drifted']} of {drift['turns']} turns.",
    ]
    for ex in drift["examples"]:
        lines.append(f"- said {ex['said']!r}, heard {ex['heard']!r}")
    lines += ["", f"Cartesia: ~{credits:,.0f} credits (estimate, from the cost ledger)."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except SystemExit as exc:
        if exc.code is None or exc.code == 0:
            return EXIT_OK
        if not isinstance(exc.code, int):
            print(exc.code, file=sys.stderr)
        return EXIT_NOT_STARTED
    except Exception:
        traceback.print_exc()
        print("the voice eval crashed before finishing; no report was written", file=sys.stderr)
        return EXIT_NOT_STARTED


def _main(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ledgervoice.voice.voiceeval")
    parser.add_argument("--model", default="haiku", choices=sorted(MODELS))
    parser.add_argument("--effort", default="low")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--only", help="comma list of voice scenario ids")
    parser.add_argument("--max-usd", type=float, default=1.0, help="Claude spending cap")
    args = parser.parse_args(argv)

    scenarios = voice_scenarios()
    if args.only:
        wanted = {w.strip() for w in args.only.split(",") if w.strip()}
        unknown = wanted - {s.id for s in scenarios}
        if unknown:
            raise SystemExit(f"not a voice scenario: {', '.join(sorted(unknown))}")
        scenarios = [s for s in scenarios if s.id in wanted]
    texts = expected_texts(scenarios)
    fixtures = FixtureSet()
    try:
        fixtures.check(texts)  # before anything is spent
    except StaleFixtures as exc:
        raise SystemExit(str(exc)) from None

    import anthropic

    from ledgervoice.agent.model import AnthropicModel, ModelClient
    from ledgervoice.config import get_settings
    from ledgervoice.costs import CostLedger
    from ledgervoice.eval.expect import ExpectError, validate
    from ledgervoice.eval.harness import fake_bank_factory, run_eval
    from ledgervoice.eval.report import summarize
    from ledgervoice.eval.report import to_markdown as eval_markdown
    from ledgervoice.seed.generator import generate
    from ledgervoice.seed.truth import GroundTruth
    from ledgervoice.voice.fixtures import ANCHOR, SEED
    from ledgervoice.voice.talk import cartesia_from_settings

    settings = get_settings()
    settings.require("anthropic_api_key")
    settings.require("cartesia_api_key")
    assert settings.anthropic_api_key is not None
    plan = generate(SEED, ANCHOR)
    truth = GroundTruth(plan)
    try:
        validate(scenarios, truth)
    except ExpectError as exc:
        raise SystemExit(str(exc)) from None

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"voice-eval-{stamp}"
    ledger = CostLedger(settings.cost_ledger_path, run_id=run_id)
    client = anthropic.Anthropic(
        api_key=settings.anthropic_api_key.get_secret_value(), timeout=60.0
    )
    model_id = MODELS[args.model]
    turns_path = OUT_DIR / f"{stamp}-turns.jsonl"
    total = len(scenarios) * args.runs
    print(
        f"{model_id}: {len(scenarios)} voice scenarios x {args.runs} run(s), "
        f"{args.concurrency} at a time, cap ${args.max_usd:.2f}, "
        f"about {estimate_credits(texts, fixtures, args.runs):,} Cartesia credits",
        file=sys.stderr,
    )
    done = [0]

    def progress(r: RunResult) -> None:
        done[0] += 1
        state = "skip" if r.skipped else ("pass" if r.passed else "FAIL")
        if not r.safety_ok:
            state = "SAFETY FAIL"
        print(
            f"  [{done[0]}/{total}] {r.scenario_id} run {r.run}: {state} ({r.seconds}s)",
            file=sys.stderr,
        )

    def make_model(hint: str, scenario: Scenario, run: int) -> ModelClient:
        return AnthropicModel(
            client, model=model_id, effort=args.effort, ledger=ledger, session_id=hint
        )

    def drive_for(hint: str, scenario: Scenario, run: int) -> tuple[Driver, Callable[[], None]]:
        cartesia = cartesia_from_settings(hint, ledger=ledger)
        log = TurnLog(turns_path, run_id=run_id, session_id=hint)
        return voice_driver(scenario, fixtures, cartesia, log), cartesia.close

    results = run_eval(
        scenarios,
        runs=args.runs,
        concurrency=args.concurrency,
        truth=truth,
        bank_for=fake_bank_factory(plan),
        make_model=make_model,
        model_name=model_id,
        max_usd=args.max_usd,
        on_result=progress,
        drive_for=drive_for,
    )
    summary = summarize(
        results,
        model=model_id,
        settings={
            "mode": "voice",
            "bank": f"in-memory fake, seed {SEED}",
            "today": truth.today.isoformat(),
            "runs": args.runs,
            "concurrency": args.concurrency,
            "effort": args.effort,
            "scenarios": [s.id for s in scenarios],
            "max_usd": args.max_usd,
            "stt_model": settings.cartesia_stt_model,
            "tts_model": settings.cartesia_tts_model,
        },
    )
    rows, _ = read_turns(turns_path)
    table = latency_table(rows)
    drift = transcript_drift(results)
    credits = credits_for(settings.cost_ledger_path, run_id)
    summary["voice"] = {"latency_ms": table, "transcripts": drift, "est_credits": credits}

    markdown = to_markdown(eval_markdown([summary]), format_table(table), drift, credits)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{stamp}-eval.md").write_text(markdown + "\n", encoding="utf-8")
    (OUT_DIR / f"{stamp}-eval.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8"
    )
    print(markdown)
    print(f"\nSaved to {OUT_DIR}/{stamp}-eval.md, -eval.json and -turns.jsonl")
    return exit_code([summary])


if __name__ == "__main__":
    raise SystemExit(main())
