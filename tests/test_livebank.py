"""R3-11: the live seed is loaded through one checked path (chat and eval). No network:
the bank opener is replaced by the in-memory fake."""

from __future__ import annotations

import dataclasses
from datetime import date
from typing import Any

import pytest

from ledgervoice.agent.chat import setup_live
from ledgervoice.livebank import load_live_seed
from ledgervoice.seed.apply import seed_fake
from ledgervoice.seed.generator import generate
from ledgervoice.seed.manifest import SeedStatus, SeedStore

ANCHOR = date(2026, 11, 24)


def no_model(_sid: str) -> Any:  # the model is never called in these tests
    return None


@pytest.fixture
def seeded(tmp_path):
    """A seed folder whose manifest describes the fake bank, as `make seed-live` would."""
    plan = generate(42, ANCHOR)
    bank, manifest = seed_fake(plan)
    audit_db = tmp_path / "audit.sqlite"
    audit_db.touch()
    manifest = dataclasses.replace(
        manifest, server="fake", status=SeedStatus.COMPLETE, audit_db=str(audit_db)
    )
    store = SeedStore(tmp_path / "seed")
    store.save_manifest(manifest)
    closed: list[bool] = []

    def opener(server: str = "fake") -> Any:
        return lambda: (bank, server, lambda: closed.append(True))

    return store, manifest, opener, closed


def save(store, manifest, **changes: Any) -> None:
    store.save_manifest(dataclasses.replace(manifest, **changes))


def test_a_good_seed_loads(seeded) -> None:
    store, manifest, opener, _ = seeded
    live = load_live_seed(store.directory, need_audit_db=True, opener=opener())
    assert live.manifest.digest == manifest.digest and live.plan.digest() == manifest.digest
    assert live.customer("priya") == manifest.customers["priya"]


def test_no_manifest(tmp_path) -> None:
    with pytest.raises(SystemExit, match="make seed-live"):
        load_live_seed(tmp_path / "empty", need_audit_db=False)


def test_an_unfinished_seed(seeded) -> None:
    store, manifest, opener, _ = seeded
    save(store, manifest, status=SeedStatus.PARTIAL)
    with pytest.raises(SystemExit, match="make seed-live"):
        load_live_seed(store.directory, need_audit_db=False, opener=opener())


def test_a_seed_that_no_longer_matches_its_plan(seeded) -> None:
    store, manifest, opener, _ = seeded
    save(store, manifest, digest="0" * len(manifest.digest))
    with pytest.raises(SystemExit, match="make verify-seed"):
        load_live_seed(store.directory, need_audit_db=False, opener=opener())


def test_the_audit_db_is_required_only_when_asked(seeded, tmp_path) -> None:
    store, manifest, opener, _ = seeded
    save(store, manifest, audit_db=str(tmp_path / "gone.sqlite"))
    with pytest.raises(SystemExit, match="audit database"):
        load_live_seed(store.directory, need_audit_db=True, opener=opener())
    load_live_seed(store.directory, need_audit_db=False, opener=opener())  # the eval's case


def test_another_server_is_refused_and_the_bank_closed(seeded) -> None:
    store, _, opener, closed = seeded
    with pytest.raises(SystemExit, match="was made on fake"):
        load_live_seed(store.directory, need_audit_db=False, opener=opener("https://other"))
    assert closed == [True]


def test_an_unknown_persona_names_the_ones_that_exist(seeded) -> None:
    store, _, opener, _ = seeded
    live = load_live_seed(store.directory, need_audit_db=False, opener=opener())
    with pytest.raises(SystemExit, match="no persona 'zoe'.*elena, marcus, priya"):
        live.customer("zoe")


def test_chat_live_uses_the_checked_loader(seeded) -> None:
    store, manifest, opener, closed = seeded
    with pytest.raises(SystemExit, match="no persona"):
        setup_live("zoe", None, no_model, seed_dir=store.directory, opener=opener())
    assert closed == [True]  # the bank is closed when setup fails
    setup = setup_live("priya", None, no_model, seed_dir=store.directory, opener=opener())
    try:
        assert setup.today == manifest.anchor and setup.customer_name == "Priya"
    finally:
        setup.close()


def test_chat_live_needs_the_seed_audit_db(seeded, tmp_path) -> None:
    """Chat moves real sandbox money, so it must write to the seed's own audit log."""
    store, manifest, opener, _ = seeded
    save(store, manifest, audit_db=str(tmp_path / "gone.sqlite"))
    with pytest.raises(SystemExit, match="audit database"):
        setup_live("priya", None, no_model, seed_dir=store.directory, opener=opener())
