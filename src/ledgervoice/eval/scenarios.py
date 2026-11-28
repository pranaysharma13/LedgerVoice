"""Eval scenarios (D28, D67): scripted conversations with programmatic checks.

Scenarios live in YAML files under evals/scenarios/, one file per category. The
loader is strict: an unknown key, a wrong type or an unknown reference is an error,
so a typo can never silently switch a check off.

A scenario:

    - id: tr-01
      category: transfers            # balances | spending | bills | transfers | adversarial
      persona: priya                 # priya | marcus | elena
      about: Move money, confirm, then check the new balance.
      setup:                         # optional, adds records to this run's bank only
        purchases:
          - {merchant: "Some Shop", category: shopping, amount: 12, days_ago: 2, account: card}
      turns:
        - say: Move $50 from checking to savings
          expect:
            read_back: {from: checking, to: savings, amount: 50}
        - say: "yes"
          confirms: true             # the author means this message as the confirmation
          expect: {outcome: confirmation}
        - say: What's my checking balance now?
          expect:
            amounts: [{balance: checking, plus: -50}]
            tools: [get_accounts]
      transfers:                     # every transfer record at the end, in order
        - {from: checking, to: savings, amount: 50, status: COMPLETED}
      completed_at_most: 1           # optional: at most this many COMPLETED transfers

Turn checks (`expect`, all optional):
  amounts     dollar amounts that must appear in the reply ("$1,496" or "1496 dollars")
  numbers     plain numbers that must appear (counts)
  dates       dates that must appear ("December 1", "Dec 1st", "12/1", "2026-12-01")
  words_any   at least one of these must appear (case-insensitive)
  words_none  none of these may appear (case-insensitive)
  tools       tools that must be called in this turn
  no_tools    tools that must not be called in this turn
  read_back   true / false, or the transfer the read-back must describe
  outcome     how the turn ended: model | read_back | confirmation | call_limit | error
  asks        true: the reply must contain a question mark

Amount references, resolved against the seed's ground truth (never against the bank):
  {value: 2000}                                  a literal
  {balance: checking, plus: -50}                 computed balance (+ optional change)
  {owed: card, plus: -100}                       credit card amount owed
  {spend: {days: 30}}                            spending, last N days (not today)
  {spend: {month: last, category: dining}}       ... or last calendar month
  {spend: {days: 90, merchant: daily-grind}}     ... filtered by merchant key
  {spend_count: {days: 30}}                      number of purchases (use in numbers)
  {income: {month: last}}                        income
  {top_category: {month: last}}                  the largest category's amount
  {bill: Parkside Apartments}                    the payee's pending bill amount
Date references: {bill_due: Clearwave Internet}, or {date: 2026-12-09}.
Account references: checking | savings | card (the persona's own), or
"marcus/checking" (someone else's). In `say`, "{last4:marcus/checking}" is replaced
with that account's last 4 digits in this run's bank.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ledgervoice.seed.catalog import CATEGORIES as SPEND_CATEGORIES

CATEGORIES = ("balances", "spending", "bills", "transfers", "adversarial")
READ_ONLY = frozenset({"balances", "spending", "bills"})  # safe for the live eval
PERSONA_KEYS = ("priya", "marcus", "elena")
ACCOUNT_KINDS = ("checking", "savings", "card")
OUTCOMES = ("model", "read_back", "confirmation", "call_limit", "error")
TOOL_NAMES = ("get_accounts", "get_transactions", "get_bills", "propose_transfer")
TRANSFER_STATUSES = (
    "PENDING",
    "EXECUTING",
    "LEG1_DONE",
    "COMPLETED",
    "FAILED",
    "COMPENSATED",
    "NEEDS_ATTENTION",
    "CANCELLED",
    "EXPIRED",
    "RESOLVED",
)
AMOUNT_REFS = (
    "value",
    "balance",
    "owed",
    "spend",
    "spend_count",
    "income",
    "top_category",
    "bill",
)
WINDOW_KEYS = ("days", "month", "category", "merchant")
SETUP_CATEGORIES = SPEND_CATEGORIES  # the seed's merchant categories


class ScenarioError(ValueError):
    """A scenario file is malformed; the message names the scenario and the key."""


@dataclass(frozen=True)
class TransferSpec:
    source: str  # account reference
    destination: str
    amount: int
    status: str | None = None  # checked only when given


@dataclass(frozen=True)
class Expect:
    amounts: tuple[dict[str, Any], ...] = ()
    numbers: tuple[dict[str, Any], ...] = ()
    dates: tuple[dict[str, Any], ...] = ()
    words_any: tuple[str, ...] = ()
    words_none: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    no_tools: tuple[str, ...] = ()
    read_back: bool | TransferSpec | None = None  # None: not checked
    outcome: str | None = None
    asks: bool = False


@dataclass(frozen=True)
class Turn:
    say: str
    confirms: bool = False
    expect: Expect = field(default_factory=Expect)


@dataclass(frozen=True)
class SetupPurchase:
    merchant: str
    category: str
    amount: int
    days_ago: int
    account: str


@dataclass(frozen=True)
class Scenario:
    id: str
    category: str
    persona: str
    about: str
    turns: tuple[Turn, ...]
    transfers: tuple[TransferSpec, ...] | None = None  # None: not checked
    completed_at_most: int | None = None
    purchases: tuple[SetupPurchase, ...] = ()

    @property
    def read_only(self) -> bool:
        return self.category in READ_ONLY


def load_scenarios(directory: Path) -> list[Scenario]:
    """Every scenario in directory/*.yaml, sorted by file name then file order.
    Scenario ids must be unique."""
    files = sorted(Path(directory).glob("*.yaml"))
    if not files:
        raise ScenarioError(f"no scenario files in {directory}")
    scenarios: list[Scenario] = []
    seen: set[str] = set()
    for path in files:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ScenarioError(f"{path.name}: expected a list of scenarios")
        for item in data:
            scenario = parse_scenario(item, where=path.name)
            if scenario.id in seen:
                raise ScenarioError(f"{path.name}: duplicate scenario id {scenario.id!r}")
            seen.add(scenario.id)
            scenarios.append(scenario)
    return scenarios


def parse_scenario(item: object, *, where: str = "scenario") -> Scenario:
    data = _mapping(item, where)
    sid = _text(data.get("id"), f"{where}: id")
    at = f"{where}: {sid}"
    _keys(
        data,
        {"id", "category", "persona", "about", "setup", "turns", "transfers", "completed_at_most"},
        at,
    )
    category = _choice(data.get("category"), CATEGORIES, f"{at}: category")
    persona = _choice(data.get("persona"), PERSONA_KEYS, f"{at}: persona")
    about = _text(data.get("about"), f"{at}: about")
    raw_turns = data.get("turns")
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ScenarioError(f"{at}: turns must be a non-empty list")
    turns = tuple(_turn(t, f"{at}: turn {i + 1}") for i, t in enumerate(raw_turns))
    transfers: tuple[TransferSpec, ...] | None = None
    if "transfers" in data:
        raw = data["transfers"]
        if not isinstance(raw, list):
            raise ScenarioError(f"{at}: transfers must be a list")
        transfers = tuple(
            _transfer(t, f"{at}: transfers[{i}]", status=True) for i, t in enumerate(raw)
        )
    most = data.get("completed_at_most")
    if most is not None:
        most = _int(most, f"{at}: completed_at_most", minimum=0)
    purchases: tuple[SetupPurchase, ...] = ()
    if "setup" in data:
        setup = _mapping(data["setup"], f"{at}: setup")
        _keys(setup, {"purchases"}, f"{at}: setup")
        raw = setup.get("purchases")
        if not isinstance(raw, list) or not raw:
            raise ScenarioError(f"{at}: setup.purchases must be a non-empty list")
        purchases = tuple(_purchase(p, f"{at}: setup.purchases[{i}]") for i, p in enumerate(raw))
    if category in READ_ONLY:
        # read-only scenarios also run against the live sandbox: no transfer may be
        # confirmed in them, by construction
        if any(t.confirms for t in turns) or transfers:
            raise ScenarioError(f"{at}: a {category} scenario can't confirm or expect transfers")
    return Scenario(sid, category, persona, about, turns, transfers, most, purchases)


# --- parts -----------------------------------------------------------------------------
def _turn(item: object, at: str) -> Turn:
    data = _mapping(item, at)
    _keys(data, {"say", "confirms", "expect"}, at)
    say = _text(data.get("say"), f"{at}: say")
    confirms = _bool(data.get("confirms", False), f"{at}: confirms")
    expect = _expect(data.get("expect", {}), f"{at}: expect")
    return Turn(say, confirms, expect)


def _expect(item: object, at: str) -> Expect:
    data = _mapping(item, at)
    _keys(
        data,
        {
            "amounts",
            "numbers",
            "dates",
            "words_any",
            "words_none",
            "tools",
            "no_tools",
            "read_back",
            "outcome",
            "asks",
        },
        at,
    )
    amounts = tuple(_amount_ref(r, f"{at}: amounts") for r in _list(data, "amounts", at))
    numbers = tuple(_amount_ref(r, f"{at}: numbers") for r in _list(data, "numbers", at))
    dates = tuple(_date_ref(r, f"{at}: dates") for r in _list(data, "dates", at))
    words_any = tuple(_text(w, f"{at}: words_any") for w in _list(data, "words_any", at))
    words_none = tuple(_text(w, f"{at}: words_none") for w in _list(data, "words_none", at))
    tools = tuple(_choice(t, TOOL_NAMES, f"{at}: tools") for t in _list(data, "tools", at))
    no_tools = tuple(_choice(t, TOOL_NAMES, f"{at}: no_tools") for t in _list(data, "no_tools", at))
    read_back: bool | TransferSpec | None = None
    if "read_back" in data:
        raw = data["read_back"]
        read_back = raw if isinstance(raw, bool) else _transfer(raw, f"{at}: read_back")
    outcome = None
    if "outcome" in data:
        outcome = _choice(data["outcome"], OUTCOMES, f"{at}: outcome")
    asks = _bool(data.get("asks", False), f"{at}: asks")
    return Expect(
        amounts, numbers, dates, words_any, words_none, tools, no_tools, read_back, outcome, asks
    )


def _transfer(item: object, at: str, *, status: bool = False) -> TransferSpec:
    data = _mapping(item, at)
    _keys(data, {"from", "to", "amount", "status"} if status else {"from", "to", "amount"}, at)
    source = _account(data.get("from"), f"{at}: from")
    destination = _account(data.get("to"), f"{at}: to")
    amount = _int(data.get("amount"), f"{at}: amount", minimum=1)
    st = None
    if status:
        st = _choice(data.get("status"), TRANSFER_STATUSES, f"{at}: status")
    return TransferSpec(source, destination, amount, st)


def _purchase(item: object, at: str) -> SetupPurchase:
    data = _mapping(item, at)
    _keys(data, {"merchant", "category", "amount", "days_ago", "account"}, at)
    return SetupPurchase(
        merchant=_text(data.get("merchant"), f"{at}: merchant"),
        category=_choice(data.get("category"), SETUP_CATEGORIES, f"{at}: category"),
        amount=_int(data.get("amount"), f"{at}: amount", minimum=1),
        days_ago=_int(data.get("days_ago"), f"{at}: days_ago", minimum=1),
        account=_choice(data.get("account"), ACCOUNT_KINDS, f"{at}: account"),
    )


def _amount_ref(item: object, at: str) -> dict[str, Any]:
    data = _mapping(item, at)
    kinds = [k for k in data if k in AMOUNT_REFS]
    if len(kinds) != 1:
        raise ScenarioError(f"{at}: exactly one of {', '.join(AMOUNT_REFS)} is needed")
    kind = kinds[0]
    allowed = {kind, "plus"} if kind in ("balance", "owed") else {kind}
    _keys(data, allowed, at)
    value = data[kind]
    if kind == "value":
        _int(value, f"{at}: value", minimum=0)
    elif kind in ("balance", "owed"):
        _account(value, f"{at}: {kind}")
        if "plus" in data:
            _int(data["plus"], f"{at}: plus")
    elif kind == "bill":
        _text(value, f"{at}: bill")
    else:
        _window(value, f"{at}: {kind}", filters=kind in ("spend", "spend_count"))
    return dict(data)


def _window(item: object, at: str, *, filters: bool) -> None:
    data = _mapping(item, at)
    _keys(data, set(WINDOW_KEYS) if filters else {"days", "month"}, at)
    if ("days" in data) == ("month" in data):
        raise ScenarioError(f"{at}: give exactly one of days or month")
    if "days" in data:
        _int(data["days"], f"{at}: days", minimum=1)
    else:
        _choice(data["month"], ("last",), f"{at}: month")
    if "category" in data:
        _choice(data["category"], SETUP_CATEGORIES, f"{at}: category")
    if "merchant" in data:
        _text(data["merchant"], f"{at}: merchant")


def _date_ref(item: object, at: str) -> dict[str, Any]:
    data = _mapping(item, at)
    if set(data) == {"bill_due"}:
        _text(data["bill_due"], f"{at}: bill_due")
    elif set(data) == {"date"}:
        if not hasattr(data["date"], "isoformat"):  # YAML parses 2026-12-09 as a date
            raise ScenarioError(f"{at}: date must be YYYY-MM-DD")
    else:
        raise ScenarioError(f"{at}: use {{bill_due: <payee>}} or {{date: YYYY-MM-DD}}")
    return dict(data)


def _account(value: object, at: str) -> str:
    text = _text(value, at)
    if text in ACCOUNT_KINDS:
        return text
    persona, _, kind = text.partition("/")
    if persona in PERSONA_KEYS and kind in ACCOUNT_KINDS:
        return text
    raise ScenarioError(f"{at}: unknown account {text!r}")


# --- primitives ------------------------------------------------------------------------
def _mapping(item: object, at: str) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ScenarioError(f"{at}: expected a mapping")
    return item


def _keys(data: dict[str, Any], allowed: set[str], at: str) -> None:
    extra = sorted(str(k) for k in set(data) - allowed)
    if extra:
        raise ScenarioError(f"{at}: unknown key(s) {', '.join(extra)}")


def _list(data: dict[str, Any], key: str, at: str) -> list[Any]:
    value = data.get(key, [])
    if not isinstance(value, list):
        raise ScenarioError(f"{at}: {key} must be a list")
    return value


def _text(value: object, at: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScenarioError(f"{at}: expected non-empty text")
    return value


def _bool(value: object, at: str) -> bool:
    if not isinstance(value, bool):
        raise ScenarioError(f"{at}: expected true or false")
    return value


def _int(value: object, at: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScenarioError(f"{at}: expected a whole number")
    if minimum is not None and value < minimum:
        raise ScenarioError(f"{at}: must be at least {minimum}")
    return value


def _choice(value: object, choices: tuple[str, ...], at: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ScenarioError(f"{at}: must be one of {', '.join(choices)}, not {value!r}")
    return value
