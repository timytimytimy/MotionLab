"""Standard-library checks for the CPU 139 public measurements."""

import math
import sys
from itertools import product
from pathlib import Path

from lift_review import read, same
from lift_verify import verify_trace

BASE = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v139"
POSES = ("baseline", "wrist-25", "wrist-10", "wrist0", "wrist10", "index0", "index-10")
INDEX = POSES[-2:]
DEAD = ("conventional", "sumo")
SHIFTS = ("-10", "-5", "0", "5", "10")
FILES = (
    "bones",
    "capacity",
    "thumb",
    "contacts",
    "paths",
    "remove",
    "rollouts",
    "mcp",
    "moments",
    "shoulder",
    "donor",
    "approach",
    "opposition",
)


def matrix(rows, keys, expected):
    table = {tuple(x[k] for k in keys): x for x in rows}
    if len(table) != len(rows) or set(table) != set(expected):
        raise ValueError("inventory")
    return table


def close(x, y, tol=1e-6):
    if not math.isfinite(x) or not math.isclose(x, y, rel_tol=1e-7, abs_tol=tol):
        raise ValueError("inconsistent value")


def number(row, k):
    x = float(row[k])
    if not math.isfinite(x):
        raise ValueError("nonfinite")
    return x


def verify(data):
    side = ("r", "l")
    matrix(data["bones"], ("variant", "side"), product(POSES, side))
    for x in data["bones"]:
        if (
            x["mesh_pairs"] != "90"
            or int(x["hits"])
            or min(number(x, k) for k in ("rib_mm", "rod_lower_mm", "mc5_rod_mm")) <= 0
        ):
            raise ValueError("collision")
        close(number(x, "bench_mm"), 0, 1e-5)
    thumb = matrix(
        data["thumb"],
        ("variant", "side", "axis", "muscle"),
        product(
            POSES,
            side,
            (
                "flexion",
                "deviation",
                "cmc_flexion",
                "cmc_abduction",
                "mp_flexion",
                "ip_flexion",
            ),
            ("FPL", "EPL"),
        ),
    )
    for x in thumb.values():
        arm = number(x, "arm_mm")
        close(number(x, "fd_mm"), arm)
        if not 0 <= number(x, "err_mm") <= 1e-6:
            raise ValueError("derivative")
        for k in ("low", "high"):
            close(arm * number(x, k + "_N") / 1000, number(x, k + "_Nm"))
    paths = matrix(
        data["paths"],
        ("variant", "side", "neutral_wrist", "neutral_thumb"),
        product(["baseline"], side, "01", "01"),
    )
    for s in side:
        for b, tag in zip("01", ("baseline", "wrist0"), strict=True):
            ref = thumb[tag, s, "ip_flexion", "FPL"]
            p = paths["baseline", s, b, b]
            close(number(ref, "length_mm"), number(p, "length_mm"))
            close(number(ref, "low_N"), number(p, "passive_N"))
    tests = matrix(
        data["capacity"], ("variant", "kg"), product(POSES, ("0", "5", "20"))
    )
    matrix(
        data["remove"],
        ("variant", "contacts"),
        product(
            INDEX,
            (
                "all",
                "without_index_proximal",
                "without_first_mc",
                "without_fifth_mc",
                "without_prox_mid",
            ),
        ),
    )
    for row in data["remove"]:
        inner = number(row, "inner_Nm")
        outer = number(row, "outer_Nm")
        if outer < -1e-7 or inner + 1e-7 < outer:
            raise ValueError("friction envelope")
        if row["contacts"] == "all":
            close(inner, number(tests[row["variant"], "20"], "strict_inner_Nm"))
    if any(x["variant"] not in INDEX for x in data["contacts"]):
        raise ValueError("unknown contact")
    for tag in INDEX:
        for kg in ("0", "5", "20"):
            close(number(tests[tag, kg], "strict_inner_Nm"), 0)
        sites = [x for x in data["contacts"] if x["variant"] == tag]
        if len(sites) != 19:
            raise ValueError("patches")
        close(sum(number(x, "vertical_N") for x in sites), 196.2)
        for c in sites:
            if (
                number(c, "tangent_N") > number(c, "mu") * number(c, "normal_N") + 1e-5
                or number(c, "qp_error") > 1e-6
            ):
                raise ValueError("contact")
    h = ("0.5", "0.25", "0.125")
    dyn = matrix(
        data["rollouts"],
        ("variant", "kg", "dt_ms"),
        product(("wrist0", "wrist-10", *INDEX), ("5", "20"), h),
    )
    met = matrix(
        data["mcp"], ("variant", "omit_plan", "dt_ms"), product(INDEX, "01", h[1:])
    )
    for x in [*dyn.values(), *met.values()]:
        mass = number(x, "kg")
        close(
            number(x, "peak_human_N") / (mass * 9.81) * 100, number(x, "peak_percent")
        )
        close(
            number(x, "stop_ms"),
            number(x, "valid_ms") + (number(x, "dt_ms") if x["axes"] else 0),
        )
        if not x["axes"]:
            close(number(x, "valid_ms"), 50)
        if not 0 < number(x, "valid_ms") <= 50 or number(x, "plan_kg") != mass:
            raise ValueError("window")
        if not 0 <= number(x, "max_bar_err_Ns") <= 1e-8:
            raise ValueError("bar")
        if x["variant"] in INDEX:
            close(number(x, "fit_Nm" if "fit_Nm" in x else "max_joint_error_Nm"), 0)
    if any(
        (x["variant"], x["omit_plan"], x["dt_ms"]) not in met for x in data["moments"]
    ):
        raise ValueError("unknown replay")
    for (tag, omit, dt), r in met.items():
        if omit == "0":
            ref = dyn[tag, "20", dt]
            same(
                [{k: r[k] for k in r if k in ref}], [{k: ref[k] for k in r if k in ref}]
            )
        steps = [
            x
            for x in data["moments"]
            if (x["variant"], x["omit_plan"], x["dt_ms"]) == (tag, omit, dt)
        ]
        times = [number(x, "before_ms") for x in steps]
        if times != [0.0] + [
            i - float(dt) for i in range(1, int(number(r, "valid_ms")) + 1)
        ]:
            raise ValueError("joint samples")
        for x in steps:
            if (
                not number(x, "low_deg")
                <= number(x, "angle_deg")
                <= number(x, "high_deg")
                or number(x, "error_Nm") > 1e-6
            ):
                raise ValueError("joint")
            close(
                number(x, "inertial_Nm"),
                sum(number(x, k) for k in ("muscle_Nm", "constraint_Nm", "other_Nm")),
            )
        close(
            number(steps[0], "muscle_Nm")
            + number(steps[0], "other_Nm")
            + number(r, "target_constraint_Nm"),
            0,
        )
    extra = ["approach_" + t for t in INDEX]
    opp = matrix(
        data["opposition"], ("variant", "side"), product([*POSES, *extra], side)
    )
    for row in opp.values():
        if (
            not 0 <= number(row, "normal_angle_deg") <= 180
            or number(row, "tip_offset_mm") < 0
            or number(row, "rib_mm") <= 0
            or int(row["hits"])
        ):
            raise ValueError("tip geometry")
    for t, s in product(INDEX, side):
        if number(opp["approach_" + t, s], "tip_offset_mm") >= number(
            opp[t, s], "tip_offset_mm"
        ):
            raise ValueError("no approach")
    matrix(data["approach"], ("variant", "dt_ms"), product(extra, h[1:]))
    for row in data["approach"]:
        close(number(row, "strict_inner_Nm"), 0)
        close(number(row, "fit_Nm"), 0)
        close(number(row, "kg"), 20)
        close(number(row, "peak_human_N") / 196.2 * 100, number(row, "peak_percent"))
        close(
            number(row, "valid_ms") + bool(row["axes"]) * number(row, "dt_ms"),
            number(row, "stop_ms"),
        )
    shoulders = matrix(
        data["shoulder"],
        ("variant", "shift_deg", "kg"),
        product(DEAD, SHIFTS, ("0", "20")),
    )
    for x in shoulders.values():
        if (
            number(x, "pose_error") > 1e-8
            or number(x, "dual_error") > 1e-6
            or min(number(x, k) for k in ("rib_r_mm", "rib_l_mm")) <= 0
        ):
            raise ValueError("shoulder")
    names = {x["name"] for x in data["donor"]}
    if len(names) != 22:
        raise ValueError("donors")
    matrix(
        data["donor"], ("variant", "shift_deg", "name"), product(DEAD, SHIFTS, names)
    )


def main(root):
    data = {k: read(root, k) for k in FILES}
    verify(data)
    if root != BASE:
        verify_trace(read(root, "steps"), data["rollouts"])
        for k in FILES:
            same(read(BASE, k), data[k])
    print(
        "CPU 139 | 168 moment arm checks | 24 trials + 8 MCP replays + 4 thumb trials | 20 deadlift screens | no training authorization"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
