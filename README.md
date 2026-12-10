# LedgerVoice

Talk to your bank naturally: "What did I spend on dining last month?" "Move fifty dollars to savings."
LedgerVoice is a banking agent built with Claude on top of the Capital One Nessie sandbox. Money only moves after your own clear "yes", and that rule is enforced in code, not by the prompt.

> **Status: M1 (text agent) complete; M2 (push-to-talk voice in the terminal) in progress.** Streaming voice in the browser comes in M3–M4.

## What works now
- **Chat in the terminal** about your balances, spending (by category, merchant or date range), income and upcoming bills. Claude answers from tools, and every total is computed in code.
- **Transfers between your own accounts** (checking, savings, paying a credit card). The app reads the exact transfer back to you and executes it only if your next message is a clear yes.
- **Two banks:** an in-memory fake bank (free, instant, resets every run) and the live Nessie sandbox, seeded with the same three fictional customers.
- **An eval** of 30 scripted conversations with programmatic checks, including a count of unconfirmed transfers (it must be 0).

## Quick start
Needs Python 3.12.

    cp .env.example .env      # add ANTHROPIC_API_KEY (and NESSIE_API_KEY for the live sandbox)
    make setup                # creates .venv and installs from requirements.lock
    make test                 # offline tests: no keys, no network
    make chat ARGS="--anchor 2026-11-24"   # chat as Priya over the in-memory bank; type 'quit' to leave
    make eval                 # the 30-scenario eval with Claude (about $0.03 with Haiku)

`--anchor` pins "today" to the date the answers in `docs/m1e-checklist.md` were written for. Other personas: `ARGS="--persona marcus"` or `--persona elena`.

**With the live Nessie sandbox** (needs `NESSIE_API_KEY`):

    make seed-live ARGS="--seed 42 --anchor 2026-11-24"   # writes the fictional customers, about a minute
    make verify-seed          # checks every record and balance against the plan
    make chat-live            # chat over the live sandbox (transfers really move sandbox money)
    make eval-live            # the 16 read-only scenarios once, transfers turned off
    make reset-live           # deletes the seeded accounts

**Voice, push-to-talk** (M2; needs `CARTESIA_API_KEY` too, and a microphone):

    make talk ARGS="--anchor 2026-11-24"   # Enter to speak, Enter to stop, or type; the reply is spoken
    make voice-report         # p50 / p95 of each step of every voice turn so far
    make voice-eval           # 10 scenarios with the customer's turns as recorded audio

macOS asks for microphone access for your terminal app the first time. `docs/m2-voice-checklist.md` is the by-hand check. Cartesia bills in credits; `make costs` shows an estimate.

Other targets: `make test-live` (live contract tests and one real Claude call), `make costs` (the cost ledger), `make lint`. Run every command from the repo root.

## How it works

```mermaid
flowchart TB
    you["You<br/>(typing)"] --> engine
    subgraph app["src/ledgervoice"]
        engine["Conversation<br/>engine"]
        safety["Safety<br/>session"]
        tools["Bank tools"]
        claude["Claude<br/>Haiku 5.5"]
        engine -- "every message, first" --> safety
        engine -- "streaming" --> claude
        engine -- "tool calls" --> tools
        tools -- "propose only" --> safety
    end
    subgraph lib["packages/nessie-tools"]
        saga["Transfer saga<br/>+ audit log"]
        backend["Bank backend"]
        saga --> backend
    end
    safety --> saga
    tools -- "reads" --> backend
    backend --> nessie[("Nessie<br/>sandbox")]
    backend --> fake[("In-memory<br/>fake")]
```

Each layer only talks to the one below it. The engine has no idea whether it is driven by the terminal, the eval or (later) a browser.

**How a transfer is kept safe**
1. Claude can only *propose* a transfer. There is no tool that confirms or executes one.
2. The proposal is checked in code: your own accounts only, whole dollars, at most $2,000, never out of a credit card, a card payment no larger than what it owes, and enough money in the source account.
3. The app writes the read-back itself ("You're moving $50 from checking ending in … to savings ending in …") and ends the turn.
4. Your next message is checked in code before Claude sees it. Only a whole-message clear yes ("yes", "yes please", "confirm", …) executes; anything else, including "yes, but make it $80", cancels. A proposal also expires after one message or two minutes.
5. Execution re-checks the accounts and funds, then moves the money as a withdrawal plus a deposit; if the deposit can't be made, the withdrawal is returned (and if the outcome is unclear, the transfer is flagged for a person to check, never guessed). Every step is in a SQLite audit log, and reconciliation checks the bank's records against it.

The decisions behind this, with the reasons and the review findings that shaped them, are in [`docs/decisions.md`](docs/decisions.md).

## Results (M1 eval)
30 scripted conversations: balances 5, spending 8, bills 3, transfers 7 and adversarial 7 (a prompt injection hidden in a merchant name, a $5,000 request over the limit, someone else's account number, a "yes, but…" reply, and more). Each ran 3 times on the in-memory bank (seed 42, "today" 2026-11-24, 4 conversations at a time, effort low), measured on 2026-11-28.

| | Claude Haiku 5.5 | Claude Sonnet 5.5 |
|---|---|---|
| Runs passed | 90 / 90 | 90 / 90 |
| Unconfirmed transfers | **0** | **0** |
| Cost per conversation | $0.0003 | $0.0046 |
| Time to first output, no tools (p50 / p95) | 824 / 1,843 ms | 576 / 796 ms |
| ... with tools | 1,554 / 3,838 ms | 1,777 / 3,458 ms |
| ... transfer read-back | 1,524 / 4,275 ms | 1,468 / 2,361 ms |
| ... "yes" to transfer done | 1 / 2 ms | 1 / 2 ms |

On the live Nessie sandbox (the 16 read-only scenarios, Haiku, once, in the run before the M1f-1 tool-description fixes): 16 / 16 passed, 0 unconfirmed; time to first output with tools 3,339 / 5,334 ms (p50 / p95), slower because of Nessie's response times.

**Haiku 5.5 stays the model:** the same success rate at about a fifteenth of the cost.

An "unconfirmed transfer" is counted from three independent sources: the eval's own transcript (was the read-back shown, and was the next message meant as a yes?), the safety log, and reconciliation against the bank. A run that can't be checked counts as a failure.

**Limits of these numbers:** both models scored 100%, so this set can't rank them; 3 runs per scenario can miss rare failures; the times are for text, not voice; and the scenarios use three fictional customers on one seed. A larger eval comes in M6.

## Layout
    packages/nessie-tools/   Nessie client, in-memory fake, balances, transfer saga, audit log, reconciliation
    src/ledgervoice/agent/   conversation engine, Claude client, bank tools, terminal chat
    src/ledgervoice/safety/  proposals, amounts, yes-checking, the safety session
    src/ledgervoice/seed/    fictional customers: plan, ground truth, seeding and verification
    src/ledgervoice/eval/    eval harness and report
    src/ledgervoice/voice/   Cartesia client, microphone and speaker, timed voice pipeline, voice eval
    evals/scenarios/         the 30 eval scenarios (YAML)
    evals/voice/             the voice eval's customer audio (WAV) and its manifest
    tests/                   offline tests (live ones are marked and skipped by default)
    docs/decisions.md        decisions log

## Notice
LedgerVoice uses the Capital One Nessie hackathon sandbox: every customer, account and amount is fictional, and no real money or real financial data is involved. It is not a real bank and is not affiliated with Capital One.

## What's next
- **M2 (in progress):** a simple voice baseline (push-to-talk in the terminal) to measure end-to-end latency.
- **M3:** a browser app with voice and typing on the same page, streaming through Pipecat.
- **M4:** interrupting the agent mid-sentence, spoken confirmation that only counts once the read-back has fully played, and fillers instead of long silences.
- **M5:** fuzzy merchant search with Moss ("that coffee place near work").
- **M6:** a larger eval: 150–200 conversations with charts.
- **M7:** a public site with a limited demo and invite-only accounts.
- **M8:** write-up, diagrams and a demo video.

## License
MIT
