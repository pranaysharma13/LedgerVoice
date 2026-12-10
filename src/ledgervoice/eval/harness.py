"""Run many scenarios, several times, a few at a time (D28, D67).

Jobs run in scenario order within each round (round 1 for every scenario, then round
2, ...), so if the spending cap stops the eval early, the first rounds are complete.
The cap stops *starting* runs; runs already in flight finish, so the total can go a
little over it (at most `concurrency` runs). It counts the usage of finished model
calls only: a call that failed part-way is in the cost ledger (R3-03) but not in the
cap (deferred in review cycle 3; the eval reads every stream to the end, so only API
failures are missed).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from nessie_tools import BankBackend

from ledgervoice.agent.model import ModelClient
from ledgervoice.eval.expect import validate
from ledgervoice.eval.report import run_cost
from ledgervoice.eval.runner import Driver, RunBank, RunResult, run_scenario
from ledgervoice.eval.scenarios import Scenario
from ledgervoice.seed.apply import seed_fake
from ledgervoice.seed.manifest import Manifest
from ledgervoice.seed.plan import SeedPlan
from ledgervoice.seed.truth import GroundTruth

ModelFactory = Callable[[str, Scenario, int], ModelClient]  # (session hint, scenario, run)
BankFactory = Callable[[str], RunBank]  # persona -> a bank for one run
# (session id, scenario, run) -> how that run's turns are driven, and a cleanup (M2)
DriverFactory = Callable[[str, Scenario, int], tuple[Driver, Callable[[], None]]]


def fake_bank_factory(plan: SeedPlan) -> BankFactory:
    """A fresh in-memory copy of the seed for every run (about 10 ms each)."""

    def make(persona: str) -> RunBank:
        backend, manifest = seed_fake(plan)
        return RunBank(backend, manifest.customers[persona], dict(manifest.accounts))

    return make


def shared_bank_factory(backend: BankBackend, manifest: Manifest) -> BankFactory:
    """The live seed, shared by every run (read-only scenarios only)."""

    def make(persona: str) -> RunBank:
        return RunBank(backend, manifest.customers[persona], dict(manifest.accounts), live=True)

    return make


def _nothing() -> None:
    return None


@dataclass
class _Budget:
    limit: float | None
    spent: float = 0.0
    stopped: bool = False

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def may_start(self) -> bool:
        with self._lock:
            if self.limit is not None and self.spent >= self.limit:
                self.stopped = True
            return not self.stopped

    def add(self, usd: float | None) -> None:
        with self._lock:
            self.spent += usd or 0.0


def run_eval(
    scenarios: list[Scenario],
    *,
    runs: int,
    concurrency: int,
    truth: GroundTruth,
    bank_for: BankFactory,
    make_model: ModelFactory,
    model_name: str,
    max_usd: float | None = None,
    on_result: Callable[[RunResult], None] | None = None,
    drive_for: DriverFactory | None = None,
) -> list[RunResult]:
    if runs < 1 or concurrency < 1:
        raise ValueError("runs and concurrency must be at least 1")
    validate(scenarios, truth)  # every reference resolves before anything runs (R3-06)
    jobs = [(s, run) for run in range(1, runs + 1) for s in scenarios]
    budget = _Budget(max_usd)

    def job(item: tuple[Scenario, int]) -> RunResult:
        scenario, run = item
        if not budget.may_start():
            result = RunResult(scenario.id, scenario.category, run, model_name)
            result.skipped = "spending cap reached"
        else:
            bank = bank_for(scenario.persona)
            cleanup: Callable[[], None] = _nothing
            try:
                hint = f"eval-{scenario.id}-r{run}"
                model = make_model(hint, scenario, run)
                drive: Driver | None = None
                if drive_for is not None:
                    drive, cleanup = drive_for(hint, scenario, run)
                result = run_scenario(
                    scenario,
                    run,
                    bank=bank,
                    truth=truth,
                    model=model,
                    model_name=model_name,
                    session_id=hint,
                    drive=drive,
                )
            finally:
                cleanup()
                bank.close()
            budget.add(run_cost(model_name, result.usage))
        if on_result is not None:
            on_result(result)
        return result

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(job, jobs))
