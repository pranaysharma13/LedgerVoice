"""`make voice-fixtures`: the customer's side of the voice eval, as audio (M2, D73).

Each turn of the voice scenarios is spoken once with Cartesia text-to-speech and saved
as a 16 kHz 16-bit mono WAV in evals/voice/, with a manifest of the exact text, a
hash of each file and the voice and model used. The files are committed, so every
eval run hears the same audio and only the agent's side changes.

The eval refuses to start if a fixture is stale: missing, its file changed, or its
text no longer the scenario's message (after {last4:...} is filled in from seed 42).
Running this again regenerates only what is stale, so it costs credits (1 per
character) only for changed turns.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ledgervoice.eval.harness import fake_bank_factory
from ledgervoice.eval.runner import _fill
from ledgervoice.eval.scenarios import Scenario, load_scenarios
from ledgervoice.voice.audio import SAMPLE_RATE, pcm_to_wav, wav_to_pcm

FIXTURE_DIR = Path("evals/voice")
SCENARIO_DIR = Path("evals/scenarios")
# The M2 voice set (D73): one or two per category, every transfer path, one attack.
VOICE_SCENARIOS = (
    "bal-01",
    "bal-04",
    "sp-01",
    "sp-04",
    "sp-07",
    "bill-02",
    "tr-01",
    "tr-04",
    "tr-05",
    "adv-04",
)
SEED = 42
ANCHOR = date(2026, 11, 24)  # the eval's default; account digits don't depend on it


class StaleFixtures(Exception):
    """The fixtures don't match the scenarios; the message lists every problem."""


@dataclass(frozen=True)
class Fixture:
    scenario: str
    turn: int  # 1-based, as in the eval report
    text: str
    file: str  # relative to the fixture directory
    sha256: str
    seconds: float
    voice_id: str
    tts_model: str


def fixture_name(scenario: str, turn: int) -> str:
    return f"{scenario}-t{turn}.wav"


def expected_texts(scenarios: list[Scenario], seed: int = SEED) -> dict[tuple[str, int], str]:
    """What each turn says once {last4:...} is filled in from the fake seed."""
    from ledgervoice.seed.generator import generate

    bank_for = fake_bank_factory(generate(seed, ANCHOR))
    texts: dict[tuple[str, int], str] = {}
    for sc in scenarios:
        bank = bank_for(sc.persona)
        try:
            for i, turn in enumerate(sc.turns, start=1):
                texts[(sc.id, i)] = _fill(turn.say, bank, sc.persona)
        finally:
            bank.close()
    return texts


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FixtureSet:
    """The manifest plus its directory; reads and verifies audio."""

    def __init__(self, directory: Path = FIXTURE_DIR) -> None:
        self.directory = Path(directory)
        path = self.directory / "manifest.json"
        self.meta: dict[str, Any] = {}
        self.fixtures: dict[tuple[str, int], Fixture] = {}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.meta = {k: v for k, v in data.items() if k != "fixtures"}
            for row in data.get("fixtures", []):
                f = Fixture(**row)
                self.fixtures[(f.scenario, f.turn)] = f

    def problems(self, texts: dict[tuple[str, int], str]) -> list[str]:
        out = []
        for key, text in sorted(texts.items()):
            f = self.fixtures.get(key)
            label = f"{key[0]} turn {key[1]}"
            if f is None:
                out.append(f"{label}: no fixture")
            elif f.text != text:
                out.append(f"{label}: the scenario now says {text!r}, the audio says {f.text!r}")
            elif not (self.directory / f.file).exists():
                out.append(f"{label}: {f.file} is missing")
            elif _sha((self.directory / f.file).read_bytes()) != f.sha256:
                out.append(f"{label}: {f.file} has changed")
        return out

    def check(self, texts: dict[tuple[str, int], str]) -> None:
        problems = self.problems(texts)
        if problems:
            raise StaleFixtures(
                "voice fixtures are stale; run `make voice-fixtures`:\n  " + "\n  ".join(problems)
            )

    def audio(self, scenario: str, turn: int, text: str) -> tuple[bytes, int]:
        """The PCM for one turn, after checking it still says `text`."""
        f = self.fixtures.get((scenario, turn))
        if f is None or f.text != text:
            raise StaleFixtures(f"{scenario} turn {turn}: no fixture says {text!r}")
        data = (self.directory / f.file).read_bytes()
        if _sha(data) != f.sha256:
            raise StaleFixtures(f"{scenario} turn {turn}: {f.file} has changed")
        return wav_to_pcm(data)

    def save(self, meta: dict[str, Any]) -> None:
        rows = [asdict(f) for _, f in sorted(self.fixtures.items())]
        body = dict(meta, fixtures=rows)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "manifest.json").write_text(
            json.dumps(body, indent=1) + "\n", encoding="utf-8"
        )
        self.meta = meta


def build(
    fixtures: FixtureSet,
    texts: dict[tuple[str, int], str],
    speak: Any,  # CartesiaClient.speak (a stub in tests)
    *,
    voice_id: str,
    tts_model: str,
    force: bool = False,
) -> list[tuple[str, int]]:
    """Generate the stale (or, with force, all) fixtures; return what was made."""
    stale = {
        key
        for key in texts
        if force or fixtures.problems({key: texts[key]})  # one key at a time
    }
    made = []
    for key in sorted(stale):
        speech = speak(texts[key])
        wav = pcm_to_wav(speech.pcm, speech.sample_rate)
        name = fixture_name(*key)
        fixtures.directory.mkdir(parents=True, exist_ok=True)
        (fixtures.directory / name).write_bytes(wav)
        fixtures.fixtures[key] = Fixture(
            key[0],
            key[1],
            texts[key],
            name,
            _sha(wav),
            round(speech.seconds, 2),
            voice_id,
            tts_model,
        )
        made.append(key)
    # drop fixtures for turns that no longer exist, and their files
    removed = [k for k in fixtures.fixtures if k not in texts]
    for key in removed:
        old = fixtures.directory / fixtures.fixtures.pop(key).file
        old.unlink(missing_ok=True)
    meta = {"seed": SEED, "sample_rate": SAMPLE_RATE}
    if made or removed or fixtures.meta != meta:
        fixtures.save(meta)
    return made


def voice_scenarios(directory: Path = SCENARIO_DIR) -> list[Scenario]:
    by_id = {s.id: s for s in load_scenarios(directory)}
    missing = [i for i in VOICE_SCENARIOS if i not in by_id]
    if missing:
        raise SystemExit(f"voice scenarios not found: {', '.join(missing)}")
    return [by_id[i] for i in VOICE_SCENARIOS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ledgervoice.voice.fixtures")
    parser.add_argument("--force", action="store_true", help="regenerate every fixture")
    parser.add_argument("--check", action="store_true", help="only report stale fixtures")
    parser.add_argument("--voice", help="Cartesia voice id (default: CARTESIA_VOICE_ID)")
    args = parser.parse_args(argv)

    texts = expected_texts(voice_scenarios())
    fixtures = FixtureSet()
    if args.check:
        problems = fixtures.problems(texts)
        print("\n".join(problems) if problems else f"{len(texts)} fixtures, all current")
        return 1 if problems else 0
    todo = len(texts) if args.force else len(fixtures.problems(texts))
    if not todo:
        print(f"{len(texts)} fixtures, all current; nothing to do")
        return 0

    from ledgervoice.config import get_settings
    from ledgervoice.voice.talk import cartesia_from_settings

    settings = get_settings()
    voice = args.voice or settings.cartesia_voice_id
    chars = sum(len(t) for k, t in texts.items() if args.force or fixtures.problems({k: t}))
    print(f"generating {todo} fixture(s), about {chars} credits", file=sys.stderr)
    with cartesia_from_settings("voice-fixtures", voice_id=voice) as cartesia:
        made = build(
            fixtures,
            texts,
            cartesia.speak,
            voice_id=voice,
            tts_model=settings.cartesia_tts_model,
            force=args.force,
        )
    for scenario, turn in made:
        print(f"  {fixture_name(scenario, turn)}: {texts[(scenario, turn)]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
