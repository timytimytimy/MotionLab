"""Read the shipped defaults relative to the checkout or restored bundle."""

from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "configs" / "defaults.toml").open("rb") as stream:
    defaults = tomllib.load(stream)

TRAIN = defaults["train"]
PHASE = defaults["phase"]
NATIVE = defaults["native"]
