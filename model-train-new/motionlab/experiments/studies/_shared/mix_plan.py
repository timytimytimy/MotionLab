"""Experiment 11. Freeze the incumbent and derive every removal from a single recipe."""

from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class Recipe:
    early: bool = True
    correction: bool = True
    expert: bool = True
    pair: bool = True
    dynamic: bool = True
    memory: bool = True
    phase: bool = True


FEATURES = {
    "early": "提前制动",
    "correction": "失衡纠正",
    "expert": "股四辅助",
    "pair": "肌群配对",
    "dynamic": "动态协同",
    "memory": "时间连续",
    "phase": "分阶段幅度",
}
if set(FEATURES) != {f.name for f in fields(Recipe)}:
    raise ValueError("Every recipe feature requires an ablation label")
FULL = Recipe()
BASE = Recipe(**dict.fromkeys(FEATURES, False))
RECIPES = {
    "base": BASE,
    "full": FULL,
    **{"no_" + k: replace(FULL, **{k: False}) for k in FEATURES},
}
LABELS = {
    "base": "原 C 基线",
    "full": "完整组合",
    **{"no_" + k: "去掉" + label for k, label in FEATURES.items()},
}
# Separate hypotheses which change the data source, budget or schedule.
CORE = {
    "network": "bilateral",
    "tracking": "sign",
    "coach": "C",
    "phase_slots": [4, 4, 5, 5, 2],
    "delayed_credit": False,
    "curriculum": False,
    "branch_search": False,
    "external_push": False,
}
STRETCH = 3.0


# Conditional follow-up, compared ONLY with the already trained full arm.
RECIPES["pulse"] = FULL
LABELS["pulse"] = "加随机脉冲"
PULSE = {"width_steps": 5, "amplitude": 0.01, "probability": 0.25}


def manifest(name):
    record = {**CORE, "id": name, "switches": asdict(RECIPES[name])}
    if name == "pulse":
        record["pulse"] = PULSE.copy()
    return record


SEEDS = (7, 19, 42)
UPDATES = 32
