"""Preflight only: use XML order to demonstrate remapping, never to index a checkpoint."""
import argparse
import json
from pathlib import Path

from audit_lifts import audit, expand


def row_plan(old, new):
    if any(not n for n in old + new):
        raise ValueError("empty actuator name")
    index = {name: i for i, name in enumerate(old)}
    if len(index) != len(old) or len(set(new)) != len(new):
        raise ValueError("duplicate actuator name")
    missing = set(old) - set(new)
    if missing:
        raise ValueError(f"unmapped old rows: {sorted(missing)}")
    return [index.get(name) for name in new]


def check(root, constants):
    def names(path):
        model = expand(root / path, root.resolve())
        return [a.attrib["name"] for a in model.findall("actuator/*")]

    removed = {name for kind, name, mode, *_ in audit(root, constants)
               if kind == "actuator" and mode == "removed"}
    full = names("body/myofullbody.xml")
    arms = names("arm/myoarm_bimanual.xml")
    old = [n for n in full if n not in removed]
    plan = row_plan(old, full)
    row_plan(arms, full)
    if len(arms) != 126 or not removed.issubset(arms):
        raise ValueError("unexpected arm coverage")
    # Probe each row with its unique name. Newly added channels stay unassigned.
    restored = [old[i] if i is not None else None for i in plan]
    errors = sum(v != (None if n in removed else n) for v, n in zip(restored, full))
    return dict(scope="xml_order_only", old=len(old), full=len(full),
                arm_names_in_full=len(set(arms) & set(full)),
                new_in_arms=len(removed & set(arms)),
                positional_errors=sum(a != b for a, b in zip(old, full)),
                named_errors=errors, unassigned=plan.count(None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("constants", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.model_dir, args.constants), indent=2))
