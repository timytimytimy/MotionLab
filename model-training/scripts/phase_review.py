"""Check the public, frozen 40 mm phase comparison with standard Python."""

import json
import sys
from pathlib import Path

from balance_review import ensure, load


def validate(report):
    json.dumps(report, allow_nan=False)
    rows = report["rows"]
    buf = report["buffer"]
    ensure(report["ms"] in (0.5, 0.25) and buf["updates"] == 0, "frozen")
    ensure(
        report["columns"]
        == [
            "ms",
            "drop_mm",
            "dx_mm",
            "vx_mm_s",
            "lock",
            "bottom",
            "scaled_pitch",
            "scaled_rate",
        ],
        "schema",
    )
    expected = {(0, 700)} | {
        (f, t) for t in (140, 260, 340, 450, 700, 850) for f in (-20, 20)
    }
    ensure(
        len(rows) == len(expected)
        and {(r["force_N"], r["start_ms"]) for r in rows} == expected,
        "coverage",
    )
    ref = rows[0]
    ensure(ref["force_N"] == 0 and ref["success"], "baseline")
    counts = {s: [0, 0, 0] for s in ("back", "forward")}
    accepted = 0
    offset = 0
    for i, r in enumerate(rows):
        f, k = r["force_N"], r["start_ms"] // 10
        trace = r["trace"]
        n = r["steps"]
        ensure(0 < n <= 150 and len(trace) == n - int(not r["valid"]), "windows")
        ensure(
            len(trace) >= k + 5
            and r["prefix_windows"] == k
            and trace[:k] == ref["trace"][:k],
            "prefix",
        )
        ensure(r["common_windows"] == min(len(trace), len(ref["trace"])), "common")
        ensure(abs(r["impulse_Ns"] - f * 0.05) < 1e-10, "impulse")
        ensure(abs(max(x[1] for x in trace) - r["peak_mm"]) < 1e-6, "depth")
        if f:
            ensure((trace[k + 4][3] - ref["trace"][k + 4][3]) * f > 0, "response")
            counts["forward" if f > 0 else "back"][
                2 if not r["valid"] else int(not r["success"])
            ] += 1
        for name in ("command", "activation", "action"):
            ensure(0 <= r["post_" + name] <= r[name + "_max"], "response range")
            if not f:
                ensure(r[name + "_max"] == 0, "baseline difference")
        lock = bottom = 0
        for j, x in enumerate(trace, 1):
            ensure(
                len(x) == 8 and x[0] == 10 * j and x[5] in (0, 1) and x[5] >= bottom,
                "clock",
            )
            if x[5] and not bottom:
                ensure(x[1] >= 40, "depth switch")
            bottom = x[5]
            ensure(
                lock < 50
                and x[4] in (0, lock + 1)
                and (not x[4] or (bottom and abs(x[1]) < 25)),
                "stable",
            )
            lock = x[4]
        ensure((lock == 50) == r["success"] == (r["reason"] == "recovered"), "success")
        ensure(
            r["cut"] == (r["reason"] == "timeout") and (not r["cut"] or n == 150),
            "timeout",
        )
        if not r["valid"]:
            ensure(
                not r["cut"]
                and not r["success"]
                and r["reward"] is None
                and r["reason"] != "fall",
                "rejection",
            )
            continue
        ensure(
            r["reason"] in ("recovered", "timeout", "fall") and r["reward"] is not None,
            "termination",
        )
        ensure(accepted < len(buf["records"]), "missing record")
        b = buf["records"][accepted]
        ensure(
            (b["index"], b["begin"], b["end"]) == (i, offset, offset + n), "exclusion"
        )
        ensure(r["cut"] or b["bootstrap"] == 0, "terminal value")
        ensure(
            0 <= b["request_error"] <= 1e-7
            and 0 <= b["gae_error"] < 2e-5
            and 0 <= b["return_error"] < 2e-5,
            "buffer error",
        )
        accepted += 1
        offset += n
    ensure(accepted == len(buf["records"]) and offset == buf["samples"], "sample count")
    return {
        "accepted": accepted,
        "steps": offset,
        "success_failure_invalid": counts,
        "valid_failures_both": all(c[1] > 0 for c in counts.values()),
    }


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        p = Path(filename)
        print(p.name, validate(load(p.parent, p.stem)))
