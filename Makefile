PY := .venv/bin/python

.PHONY: venv setup upgrade freeze test test-live lint seed-plan seed-live verify-seed reset-live chat chat-live talk talk-live voice-report voice-fixtures voice-eval eval eval-live fmt smoke probe-nessie costs

venv:
	python3.12 -m venv .venv

setup: venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.lock
	$(PY) -m pip install --no-deps -e packages/nessie-tools -e ".[dev]"
	$(PY) -m pre_commit install

upgrade:
	$(PY) -m pip install --upgrade -e packages/nessie-tools -e ".[dev]"
	$(PY) -m pip freeze --exclude-editable > requirements.lock

freeze:
	$(PY) -m pip freeze --exclude-editable > requirements.lock

test:
	$(PY) -m pytest -q

test-live:
	$(PY) -m pytest -q -m live

# D44: tests are type-checked without requiring annotations (catches calls to removed
# or renamed APIs). Source code stays strict via [tool.mypy] in pyproject.toml.
MYPY_TESTS_FLAGS = --allow-untyped-defs --allow-incomplete-defs --allow-untyped-calls \
	--allow-untyped-decorators --allow-any-generics --no-warn-return-any --check-untyped-defs

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy
	$(PY) -m mypy $(MYPY_TESTS_FLAGS) packages/nessie-tools/tests tests

# M1c-1: generate a seed plan + ground truth offline (nothing is written to any bank).
# Example: make seed-plan ARGS="--seed 42 --anchor 2026-11-23"
seed-plan:
	$(PY) -m ledgervoice.seed plan $(ARGS)

# M1c-2: the live seed. seed-live writes the plan to Nessie and verifies it; verify-seed
# re-checks it; reset-live deletes exactly the seed's accounts (never DELETE /data).
# Example: make seed-live ARGS="--seed 42 --anchor 2026-11-23"
seed-live:
	$(PY) -m ledgervoice.seed apply $(ARGS)

verify-seed:
	$(PY) -m ledgervoice.seed verify

reset-live:
	$(PY) -m ledgervoice.seed reset

# M1e: talk to the agent in the terminal (calls Claude, so it costs a little).
# chat: an in-memory demo bank seeded like the live one; nothing touches Nessie.
# chat-live: the live seed from `make seed-live` (transfers are real sandbox writes).
# Example: make chat ARGS="--persona marcus --timing"
chat:
	$(PY) -m ledgervoice.agent $(ARGS)

chat-live:
	$(PY) -m ledgervoice.agent --live $(ARGS)

# M2: push-to-talk voice (Enter to speak, Enter to stop; or type). Calls Claude and
# Cartesia; the timings of every turn go to .data/voice/turns.jsonl.
talk:
	$(PY) -m ledgervoice.voice $(ARGS)

talk-live:
	$(PY) -m ledgervoice.voice --live $(ARGS)

voice-report:
	$(PY) -m ledgervoice.voice.report $(ARGS)

# M2 voice eval: the customer's turns as committed audio (evals/voice), spoken through
# Cartesia STT -> agent -> Cartesia TTS on the fake bank. Costs Claude + Cartesia.
voice-fixtures:
	$(PY) -m ledgervoice.voice.fixtures $(ARGS)

voice-eval:
	$(PY) -m ledgervoice.voice.voiceeval $(ARGS)

# M1f: the eval (calls Claude, so it costs money; --max-usd caps it, default $2).
# eval: 30 scenarios x 3 runs on an in-memory fake bank, 4 at a time (nothing touches Nessie).
# eval-live: the read-only scenarios once against the live seed, transfers turned off;
# verify-seed runs first, so live balances that drifted from the plan (e.g. after real
# transfers in chat-live) stop it before any model call (R3-09).
# Examples: make eval ARGS="--models haiku,sonnet"   make eval ARGS="--only tr-01 --runs 1"
eval:
	$(PY) -m ledgervoice.eval $(ARGS)

eval-live: verify-seed
	$(PY) -m ledgervoice.eval --live --runs 1 $(ARGS)

fmt:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

smoke:
	$(PY) -m ledgervoice.smoke $(CHECKS)

probe-nessie:
	$(PY) -m ledgervoice.smoke.probe_nessie --yes

costs:
	$(PY) -m ledgervoice.costs
