"""Cross-check conversion history, effective JSON law, binary slot and local donor."""

import sys
from pathlib import Path

from activation_probe import rows
from dn_case import load
from native_report import save


def inventory(folder):
    m, t = load(folder)
    c = m["_conversion"]
    swapped = {x["muscle"]: x for x in c["model_swap"]["muscles"]}
    override = c["m0_current_body"]["interossei_override"]["muscles"]
    refs = {r["name"]: r for r in rows(folder)}
    keys = ["default", *m["millard_sets"]]
    if len(swapped) != 226 or len(override) != 16 or not set(override) <= set(swapped):
        raise ValueError("history")
    if set(refs) != {a["name"] for a in m["muscles"]}:
        raise ValueError("coverage")
    for i, a in enumerate(m["muscles"]):
        n = a["name"]
        group = a.get("millard_set", "default")
        ref = refs[n]
        if keys[t["mset"][i]] != group:
            raise ValueError("binary " + n)
        if n in override:
            for field, value in override[n]["new"].items():
                if a[field] != value:
                    raise ValueError((n, field))
        if (group == "thelen2003") != (n in swapped and n not in override):
            raise ValueError(n)
        local = ref.get("family", "unknown")
        yield dict(
            name=n,
            local=local,
            source=swapped.get(n, {}).get("source", ""),
            source_class=swapped.get(n, {}).get("source_class", ""),
            override=n in override,
            effective=group,
            slot=t["mset"][i],
            pfl=t["pfl_curve"][i],
            status="no_local"
            if local == "unknown"
            else "different_family"
            if (local == "Thelen2003Muscle") != (group == "thelen2003")
            else "family_only",
        )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "map", list(inventory(Path(sys.argv[1]))))
