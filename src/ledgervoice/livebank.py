"""Open the live Nessie bank from settings (shared by the seed CLI, the chat and the
eval), and load the live seed with every check in one place (R3-11)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from nessie_tools import BankBackend

from ledgervoice.seed.manifest import Manifest, SeedStatus, SeedStore
from ledgervoice.seed.plan import SeedPlan

Opener = Callable[[], tuple[BankBackend, str, Callable[[], None]]]


def open_live_bank() -> tuple[BankBackend, str, Callable[[], None]]:
    """(backend, server url, close). Needs NESSIE_API_KEY in .env."""
    from nessie_tools import NessieBackend, NessieClient

    from ledgervoice.config import get_settings

    settings = get_settings()
    settings.require("nessie_api_key")
    assert settings.nessie_api_key is not None
    client = NessieClient(
        settings.nessie_api_key.get_secret_value(), base_url=settings.nessie_base_url
    )
    return NessieBackend(client), settings.nessie_base_url, client.close


@dataclass(frozen=True)
class LiveSeed:
    manifest: Manifest
    plan: SeedPlan
    backend: BankBackend
    close: Callable[[], None]

    def customer(self, persona: str) -> str:
        """The persona's customer id, or a clear error naming the ones that exist."""
        try:
            return self.manifest.customers[persona]
        except KeyError:
            known = ", ".join(sorted(self.manifest.customers)) or "none"
            raise SystemExit(f"no persona {persona!r} in the live seed (it has: {known})") from None


def load_live_seed(
    seed_dir: Path, *, need_audit_db: bool, opener: Opener = open_live_bank
) -> LiveSeed:
    """The live seed, checked before anything talks to the bank: a COMPLETE manifest,
    a plan that regenerates to the manifest's digest, the seed's audit database when
    needed (chat moves real sandbox money; the eval's live run uses its own), and the
    same server. Every failure is a SystemExit with the next step to take."""
    from ledgervoice.seed.generator import generate

    manifest = SeedStore(seed_dir).load_manifest()
    if manifest is None or manifest.status is not SeedStatus.COMPLETE:
        raise SystemExit("no complete live seed found; run `make seed-live` first")
    plan = generate(manifest.seed, manifest.anchor)
    if plan.digest() != manifest.digest:
        raise SystemExit("the live seed doesn't match its plan; run `make verify-seed`")
    if need_audit_db and (not manifest.audit_db or not Path(manifest.audit_db).exists()):
        raise SystemExit(f"the seed's audit database {manifest.audit_db} is missing")
    backend, server, close = opener()
    if server != manifest.server:
        close()
        raise SystemExit(f"the live seed was made on {manifest.server}, not {server}")
    return LiveSeed(manifest, plan, backend, close)
