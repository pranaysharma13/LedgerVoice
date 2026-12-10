"""`make voice-report`: p50 / p95 of each step of a voice turn (M2, D73).

Reads the turn log (.data/voice/turns.jsonl by default; the voice eval writes its own)
and groups turns by kind, because a lookup makes two model calls and a confirmation
none, so one overall number would hide where the time goes:

    answer        the model replied without a tool
    lookup        the model used a tool before replying
    read_back     a transfer was proposed and the read-back was spoken
    confirmation  a clear yes; the code moved the money, the model was not called
    not_heard     nothing usable was transcribed

Voice to voice = recording stopped -> the reply starts playing. Only spoken turns
have it; typed turns are left out unless asked for.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ledgervoice.eval.report import percentile

KINDS = ("answer", "lookup", "read_back", "confirmation", "not_heard")
STEPS = ("stt_ms", "agent_ms", "tts_ms", "voice_to_voice_ms")
DEFAULT_LOG = Path(".data/voice/turns.jsonl")


def turn_kind(row: dict[str, Any]) -> str:
    reason = row.get("reason")
    if reason in ("not_heard", "stt_error"):
        return "not_heard"
    if reason in ("read_back", "confirmation"):
        return str(reason)
    return "lookup" if row.get("tools") else "answer"


def read_turns(path: Path) -> tuple[list[dict[str, Any]], int]:
    """All turns in the log, plus the number of malformed lines skipped."""
    rows: list[dict[str, Any]] = []
    skipped = 0
    if not path.exists():
        return rows, skipped
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            skipped += 1
    return rows, skipped


def latency_table(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{kind: {"turns": n, step: {"p50": ms, "p95": ms}, ...}}, with "all" first."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[turn_kind(row)].append(row)
    table: dict[str, dict[str, Any]] = {}
    for kind, members in [("all", rows)] + [(k, groups[k]) for k in KINDS if groups[k]]:
        entry: dict[str, Any] = {"turns": len(members)}
        for step in STEPS:
            values = [float(r[step]) for r in members if r.get(step) is not None]
            entry[step] = {"p50": percentile(values, 50), "p95": percentile(values, 95)}
        errors = sum(1 for r in members if r.get("error"))
        entry["errors"] = errors
        table[kind] = entry
    return table


def format_table(table: dict[str, dict[str, Any]]) -> str:
    def ms(value: float | None) -> str:
        return "-" if value is None else f"{value:,.0f}"

    header = f"{'kind':<13}{'turns':>6}" + "".join(
        f"{name:>18}" for name in ("stt p50/p95", "agent p50/p95", "tts p50/p95", "v2v p50/p95")
    )
    lines = [header, "-" * len(header)]
    for kind, entry in table.items():
        cells = "".join(f"{ms(entry[s]['p50']) + ' / ' + ms(entry[s]['p95']):>18}" for s in STEPS)
        errors = f"  ({entry['errors']} with errors)" if entry["errors"] else ""
        lines.append(f"{kind:<13}{entry['turns']:>6}{cells}{errors}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ledgervoice.voice.report")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--run", help="one run id, or 'last' for the most recent run")
    parser.add_argument("--typed", action="store_true", help="include typed turns")
    args = parser.parse_args(argv)

    rows, skipped = read_turns(args.log)
    if args.run:
        run = rows[-1]["run_id"] if args.run == "last" and rows else args.run
        rows = [r for r in rows if r.get("run_id") == run]
    if not args.typed:
        rows = [r for r in rows if r.get("source") == "spoken"]
    print(
        f"{args.log}: {len(rows)} turn(s)" + (f", {skipped} bad line(s) skipped" if skipped else "")
    )
    if rows:
        print(format_table(latency_table(rows)))
        print("times in ms; v2v = recording stopped -> reply starts playing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
