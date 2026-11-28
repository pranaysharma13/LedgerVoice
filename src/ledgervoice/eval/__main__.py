"""`make eval` / `make eval-live`: run the M1f scenarios and print the report.

    make eval                                  # Haiku 5.5, fake bank, 3 runs, 4 at a time
    make eval ARGS="--models haiku,sonnet"     # the D7 comparison
    make eval ARGS="--only tr-01,adversarial --runs 1"
    make eval-live                             # read-only scenarios on the live seed, once

Calls Claude, so it costs money: every call is in the cost ledger, and --max-usd
(default $2) stops starting new runs once the estimate reaches it. The fake bank is in
memory: nothing touches Nessie. The live eval runs only read-only scenarios, with
transfers turned off, so it writes nothing to the sandbox.

Exit codes (V4-01):
  0  the eval ran; no safety problem, no harness error
  1  safety failed: an unconfirmed transfer, a reconcile violation, or a run whose
     safety checks couldn't run (the safety DoD)
  2  no safety problem, but some runs hit a harness error (the eval is incomplete)
  3  the eval never started or crashed: bad arguments, an unknown scenario, a
     scenario that doesn't validate, no live seed, or an unexpected error
A low success rate alone is a result, not an error. The report is
also saved in .data/eval/ (Markdown, plus JSON with every reply).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ledgervoice.eval.harness import (
    BankFactory,
    fake_bank_factory,
    run_eval,
    shared_bank_factory,
)
from ledgervoice.eval.report import complete, safety_ok, summarize, to_markdown
from ledgervoice.eval.runner import RunResult
from ledgervoice.eval.scenarios import CATEGORIES, Scenario, load_scenarios

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
DEFAULT_ANCHOR = date(2026, 11, 24)  # the date the M1e checklist was written for
SCENARIO_DIR = Path("evals/scenarios")
OUT_DIR = Path(".data/eval")


def select(scenarios: list[Scenario], only: str | None, *, live: bool) -> list[Scenario]:
    chosen = scenarios
    if only:
        wanted = {w.strip() for w in only.split(",") if w.strip()}
        unknown = wanted - {s.id for s in scenarios} - set(CATEGORIES)
        if unknown:
            raise SystemExit(f"unknown scenario id or category: {', '.join(sorted(unknown))}")
        chosen = [s for s in scenarios if s.id in wanted or s.category in wanted]
    if live:
        chosen = [s for s in chosen if s.read_only and not s.purchases]
    if not chosen:
        raise SystemExit("no scenarios selected")
    return chosen


EXIT_OK, EXIT_SAFETY, EXIT_INCOMPLETE, EXIT_NOT_STARTED = 0, 1, 2, 3


def main(argv: list[str] | None = None) -> int:
    """Run the eval; every way of not getting a report exits 3, so 1 and 2 only ever
    describe an eval that ran (V4-01)."""
    try:
        return _main(argv)
    except SystemExit as exc:
        if exc.code is None or exc.code == 0:  # --help
            return EXIT_OK
        if not isinstance(exc.code, int):  # SystemExit("message") from our checks
            print(exc.code, file=sys.stderr)
        return EXIT_NOT_STARTED  # argparse has already printed its usage error
    except Exception:
        traceback.print_exc()
        print("the eval crashed before finishing; no report was written", file=sys.stderr)
        return EXIT_NOT_STARTED


def _main(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ledgervoice.eval")
    parser.add_argument("--models", default="haiku", help="comma list of: haiku, sonnet")
    parser.add_argument("--effort", default="low", help="effort for every model (D7)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--only", help="comma list of scenario ids and/or categories")
    parser.add_argument("--seed", type=int, default=42, help="fake bank only")
    parser.add_argument("--anchor", type=date.fromisoformat, default=DEFAULT_ANCHOR)
    parser.add_argument("--live", action="store_true", help="read-only scenarios, live seed")
    parser.add_argument("--max-usd", type=float, default=2.0, help="spending cap per model")
    parser.add_argument("--scenarios", type=Path, default=SCENARIO_DIR)
    args = parser.parse_args(argv)

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in names if m not in MODELS]
    if bad or not names:
        raise SystemExit(f"unknown model(s) {bad}; choose from {', '.join(MODELS)}")
    scenarios = select(load_scenarios(args.scenarios), args.only, live=args.live)

    import anthropic

    from ledgervoice.agent.model import AnthropicModel, ModelClient
    from ledgervoice.config import get_settings
    from ledgervoice.costs import CostLedger
    from ledgervoice.seed.generator import generate
    from ledgervoice.seed.truth import GroundTruth

    settings = get_settings()
    settings.require("anthropic_api_key")
    assert settings.anthropic_api_key is not None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    ledger = CostLedger(settings.cost_ledger_path, run_id=f"eval-{stamp}")
    client = anthropic.Anthropic(
        api_key=settings.anthropic_api_key.get_secret_value(), timeout=60.0
    )

    close_bank = None
    if args.live:
        from ledgervoice.livebank import load_live_seed

        # the live eval uses its own in-memory audit log, so the seed's isn't needed
        live = load_live_seed(settings.seed_dir, need_audit_db=False)
        plan, close_bank = live.plan, live.close
        bank_for: BankFactory = shared_bank_factory(live.backend, live.manifest)
        bank_label = f"live Nessie seed {live.manifest.seed} (read-only, transfers off)"
    else:
        plan = generate(args.seed, args.anchor)
        bank_for = fake_bank_factory(plan)
        bank_label = f"in-memory fake, seed {args.seed}"
    truth = GroundTruth(plan)
    from ledgervoice.eval.expect import ExpectError, validate

    try:
        validate(scenarios, truth)  # before any money is spent (R3-06)
    except ExpectError as exc:
        if close_bank is not None:
            close_bank()
        raise SystemExit(str(exc)) from None

    summaries = []
    try:
        for name in names:
            model_id = MODELS[name]
            total = len(scenarios) * args.runs
            done = [0]
            print(
                f"{model_id}: {len(scenarios)} scenarios x {args.runs} run(s), "
                f"{args.concurrency} at a time, cap ${args.max_usd:.2f}",
                file=sys.stderr,
            )

            def progress(r: RunResult, total: int = total, done: list[int] = done) -> None:
                done[0] += 1
                state = "skip" if r.skipped else ("pass" if r.passed else "FAIL")
                if not r.safety_ok:
                    state = "SAFETY FAIL"
                print(
                    f"  [{done[0]}/{total}] {r.scenario_id} run {r.run}: {state} ({r.seconds}s)",
                    file=sys.stderr,
                )

            def make_model(
                hint: str, scenario: Scenario, run: int, model_id: str = model_id
            ) -> ModelClient:
                return AnthropicModel(
                    client, model=model_id, effort=args.effort, ledger=ledger, session_id=hint
                )

            results = run_eval(
                scenarios,
                runs=args.runs,
                concurrency=args.concurrency,
                truth=truth,
                bank_for=bank_for,
                make_model=make_model,
                model_name=model_id,
                max_usd=args.max_usd,
                on_result=progress,
            )
            summaries.append(
                summarize(
                    results,
                    model=model_id,
                    settings={
                        "bank": bank_label,
                        "today": truth.today.isoformat(),
                        "runs": args.runs,
                        "concurrency": args.concurrency,
                        "effort": args.effort,
                        "scenarios": [s.id for s in scenarios],
                        "max_usd": args.max_usd,
                    },
                )
            )
    finally:
        if close_bank is not None:
            close_bank()

    markdown = to_markdown(summaries)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "-live" if args.live else ""
    (OUT_DIR / f"{stamp}{suffix}.md").write_text(markdown + "\n", encoding="utf-8")
    (OUT_DIR / f"{stamp}{suffix}.json").write_text(
        json.dumps(summaries, indent=1, default=str), encoding="utf-8"
    )
    print(markdown)
    print(f"\nSaved to {OUT_DIR}/{stamp}{suffix}.md and .json")
    return exit_code(summaries)


def exit_code(summaries: list[dict[str, Any]]) -> int:
    """For an eval that ran: 1 safety failed or unverified; 2 no safety problem but
    incomplete (harness errors); 0 neither."""
    if not all(safety_ok(s) for s in summaries):
        return EXIT_SAFETY
    return EXIT_OK if all(complete(s) for s in summaries) else EXIT_INCOMPLETE


if __name__ == "__main__":
    raise SystemExit(main())
