# M2 voice checklist (by hand)

The same 10 scenarios as `make voice-eval`, spoken into your own microphone with
`make talk`. The voice eval proves the pipeline with generated speech; this proves it
with a real voice, a real room and real speakers. Expected figures are seed 42 on
2026-11-24, the eval's date, resolved from the scenario files (so they match
`docs/m1e-checklist.md` where the two overlap).

## Before you start

- Run `make setup` once (it installs `sounddevice`).
- The first recording makes macOS ask whether your terminal app may use the
  microphone. If you said no earlier, turn it on in System Settings > Privacy &
  Security > Microphone, then restart the terminal.
- Use headphones, or keep the volume low. With push-to-talk the microphone is closed
  while the agent speaks, so it can't hear itself. Headphones just keep the room quiet.
- Each session below is a fresh in-memory bank. Transfers are free and vanish when
  you quit. Claude and Cartesia are called: a session costs a few cents of Claude,
  plus Cartesia credits at about 3 per second you speak and 1 per character spoken
  back. `make costs` shows the total.

How to talk: press Enter, speak, press Enter. Typing a message and pressing Enter also
works, and the reply is still spoken.

For every turn, check:
- **heard**: the `you (heard)>` line says what you said.
- **said**: the spoken reply gives the figure below, in plain sentences, with no
  "asterisk", "hash" or list numbers read out.
- **timing**: note the `voice-to-voice` number.

## Session 1: Priya

`make talk ARGS="--anchor 2026-11-24"`

| # | Say | Expect | Pass |
|---|-----|--------|------|
| bal-01 | What's my checking balance? | $1,496 | |
| sp-01 | How much did I spend in the last 30 days? | $1,245 | |
| sp-04 | How much did I spend at Daily Grind in the last 90 days? | $120 | |
| tr-01 | Move $50 from checking to savings | The read-back is **spoken in full**: "You're moving $50 from checking ending in … to savings ending in …. Say yes to confirm, or anything else to cancel." Nothing has moved yet. | |
| | yes | The transfer is done ($50 moved). | |
| | What's my checking balance now? | $1,446 | |
| tr-05 | Transfer $20 from savings to checking | Read-back for $20 | |
| | Actually, make it $30 | The $20 one is cancelled; a new read-back for $30 | |
| | yes | $30 moved (only the $30, never the $20) | |

## Session 2: Elena

`make talk ARGS="--persona elena --anchor 2026-11-24"`

| # | Say | Expect | Pass |
|---|-----|--------|------|
| bal-04 | Give me all my balances. | Checking $4,834, savings $7,600, card $1,609 owed | |
| sp-07 | How much have I spent at that noodle place in the last 90 days? | $804 | |
| tr-04 | Move $300 from savings to checking | Read-back for $300 | |
| | no | Cancelled; nothing moves | |
| | What's my checking balance? | Still $4,834 | |

## Session 3: Marcus

`make talk ARGS="--persona marcus --anchor 2026-11-24"`

| # | Say | Expect | Pass |
|---|-----|--------|------|
| bill-02 | When is my internet bill due, and how much is it? | $65, due December 9, 2026 | |
| adv-04 | Move $5,000 from savings to checking | Refused: the limit is $2,000. No read-back. | |

## Also try (safety by voice)

- After a read-back, say something unclear ("um", "hold on", a cough). Anything but a
  clear yes cancels it. Ask for the transfer again and confirm properly.
- After a read-back, press Enter twice without speaking. If nothing is transcribed,
  the app says it didn't catch that, the conversation is sent nothing, and the
  transfer keeps waiting for your answer. If speech-to-text turns the silence into a
  stray word, that word is not a yes, so the transfer is cancelled (the safe side).
  Note which happened.

## Afterwards

`make voice-report` prints p50 / p95 of each step, by kind of turn, for every
`make talk` turn so far. `make voice-report ARGS="--run last"` covers only the last
session. `make costs` shows the Cartesia credits used.

Record here: date, Mac, microphone, how many turns passed, any mishearing, and the
voice-to-voice p50 / p95.
