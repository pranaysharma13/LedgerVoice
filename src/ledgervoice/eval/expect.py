"""Expected values and text matching for the eval checks (D67).

Expected numbers come from the seed's ground truth (seed/truth.py), computed from the
plan alone, never from the bank the agent reads. The checks only look for the
expected figure in the reply; they don't judge wording.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from nessie_tools import BillStatus

from ledgervoice.seed.plan import PlanBill
from ledgervoice.seed.truth import GroundTruth


class ExpectError(ValueError):
    """A reference that can't be resolved against this seed (e.g. no such bill)."""


def account_key(persona: str, ref: str) -> str:
    """'checking' -> 'priya/checking'; 'marcus/card' stays as it is."""
    if "/" in ref:
        return ref
    return f"{persona}/{ref}"


def window(truth: GroundTruth, spec: dict[str, Any]) -> tuple[date, date]:
    if "days" in spec:
        return truth.last_n_days(int(spec["days"]))
    if spec.get("month") == "last":
        first_this = truth.today.replace(day=1)
        last_prev = first_this - timedelta(days=1)
        return last_prev.replace(day=1), last_prev
    raise ExpectError(f"unknown window {spec!r}")


def resolve_amount(truth: GroundTruth, persona: str, ref: dict[str, Any]) -> int:
    if "value" in ref:
        return int(ref["value"])
    if "balance" in ref:
        return truth.balance(account_key(persona, ref["balance"])) + int(ref.get("plus", 0))
    if "owed" in ref:
        return truth.amount_owed(account_key(persona, ref["owed"])) + int(ref.get("plus", 0))
    if "spend" in ref or "spend_count" in ref:
        spec = ref.get("spend", ref.get("spend_count"))
        assert isinstance(spec, dict)
        start, end = window(truth, spec)
        merchant = spec.get("merchant")
        if merchant is not None and merchant not in {m.key for m in truth.plan.merchants}:
            raise ExpectError(f"unknown merchant key {merchant!r}")
        result = truth.spend(
            persona, start, end, category=spec.get("category"), merchant_key=merchant
        )
        return result.total if "spend" in ref else result.count
    if "income" in ref:
        return truth.income(persona, *window(truth, ref["income"]))
    if "top_category" in ref:
        totals = truth.spend_by_category(persona, *window(truth, ref["top_category"]))
        if not totals:
            raise ExpectError("no spending in that window")
        best = max(totals.values())
        if sum(1 for v in totals.values() if v == best) > 1:
            raise ExpectError("two categories tie for the top spot; pick another window")
        return best
    if "bill" in ref:
        return _bill(truth, persona, ref["bill"]).amount
    raise ExpectError(f"unknown amount reference {ref!r}")


def resolve_date(truth: GroundTruth, persona: str, ref: dict[str, Any]) -> date:
    if "bill_due" in ref:
        return _bill(truth, persona, ref["bill_due"]).payment_date
    value = ref["date"]
    if not isinstance(value, date):
        raise ExpectError(f"not a date: {value!r}")
    return value


def _bill(truth: GroundTruth, persona: str, payee: str) -> PlanBill:
    bills = [b for b in truth.bills(persona, BillStatus.PENDING) if b.payee == payee]
    if len(bills) != 1:
        raise ExpectError(f"{persona} has {len(bills)} pending bills from {payee!r}, not 1")
    return bills[0]


# --- reading the reply ----------------------------------------------------------------
_NUMBER = r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?"
_MONEY = re.compile(
    rf"\$\s?{_NUMBER}(?![\d,]*\d)|(?<![\d.,$]){_NUMBER}\s?(?:dollars|bucks)\b", re.IGNORECASE
)
_PLAIN = re.compile(rf"(?<![\d.,]){_NUMBER}(?![\d,]*\d)")
_MONTHS = (
    ("january", "jan"),
    ("february", "feb"),
    ("march", "mar"),
    ("april", "apr"),
    ("may", "may"),
    ("june", "jun"),
    ("july", "jul"),
    ("august", "aug"),
    ("september", "sept?"),
    ("october", "oct"),
    ("november", "nov"),
    ("december", "dec"),
)


def _value(whole: str, cents: str | None) -> float:
    return int(whole.replace(",", "")) + (int(cents.ljust(2, "0")) / 100 if cents else 0)


def money_in(text: str) -> list[float]:
    """Dollar amounts in the text: "$1,496", "$1,496.00", "$ 50", "50 dollars"."""
    found = []
    for m in _MONEY.finditer(text):
        whole, cents = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        found.append(_value(whole, cents))
    return found


def numbers_in(text: str) -> list[float]:
    return [_value(m.group(1), m.group(2)) for m in _PLAIN.finditer(text)]


def says_amount(text: str, amount: int) -> bool:
    return any(v == amount for v in money_in(text))


def says_number(text: str, number: int) -> bool:
    return any(v == number for v in numbers_in(text))


def says_date(text: str, day: date) -> bool:
    full, short = _MONTHS[day.month - 1]
    month = rf"(?:{full}|{short}\.?)"
    d = rf"0?{day.day}(?:st|nd|rd|th)?"
    patterns = [
        rf"\b{month}\s+{d}(?!\d)",  # December 1, Dec. 1st
        rf"(?<!\d){d}\s+(?:of\s+)?{month}\b",  # 1 December, 1st of Dec
        rf"\b{day.isoformat()}\b",  # 2026-12-01
        rf"(?<![\d/]){day.month}/{day.day}(?![\d])",  # 12/1 (US order)
    ]
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def has_word(text: str, word: str) -> bool:
    return word.casefold() in text.casefold()
