"""Per-attempt diagnostics, including counterfactual strict stops on the same path."""

from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking import PHASES


def describe(episode, starts, refs, step):
    b = episode.batch
    live = b.duration > 0
    strict = strict_terminal(episode.metrics)
    details = []
    for i, start in enumerate(starts):
        count = int(live[:, i].sum())
        if not count:
            continue
        ticks = int(4 * b.duration[:, i].sum())
        trace = episode.metrics[:ticks, i]
        failed = bool(episode.failures[:count, i].any())
        complete = bool(b.terminal[count - 1, i]) and not failed
        violations = strict[:ticks, i].nonzero().flatten()
        first = int(violations[0]) + 1 if len(violations) else None
        distances = episode.distances[:count, i] * 1000
        row = refs[start.clip].row
        details.append(
            dict(
                step=step,
                slot=row["case"]["slot"],
                phase=PHASES[start.phase],
                frame=start.step,
                start_ms=40 * start.step,
                decisions=count,
                ticks=ticks,
                failed=failed,
                finished_reference=complete,
                truncated=not (failed or complete),
                first_strict_ms=10 * first if first else None,
                strict_ticks=ticks if first is None else first - 1,
                strict_first_limit=first is not None and bool(trace[first - 1, 8] < 0),
                min_margin_deg=float(trace[:, 8].min()),
                max_depth_mm=float(trace[:, 2].max()),
                first_score=float(b.reward[0, i]),
                last_score=float(b.reward[count - 1, i]),
                reward_sum=float(b.reward[:count, i].sum()),
                first_error_mm=float(distances[0]),
                end_error_mm=float(distances[-1]),
                max_error_mm=float(distances.max()),
                stop_reason=(
                    "hard"
                    if bool(((trace[:, 9] < 0.7) | (trace[:, 11] >= 1)).any())
                    else "tracking"
                    if float(distances[-1]) > 150
                    else "strict"
                )
                if failed
                else "reference_end"
                if complete
                else "budget",
            )
        )
    return details


def summarize(details):
    stand = [r for r in details if r["frame"] == 0]

    def survived(r, ticks):
        return r["ticks"] > ticks or r["ticks"] == ticks and not r["failed"]

    return dict(
        attempts=len(details),
        standing=len(stand),
        unique_starts=len({(r["slot"], r["frame"]) for r in details}),
        phases=[sum(r["phase"] == p for r in details) for p in PHASES],
        terminal=sum(not r["truncated"] for r in details),
        bootstrap_count=sum(r["truncated"] for r in details),
        strict40=sum(r["strict_ticks"] >= 4 for r in stand),
        tracking40=sum(survived(r, 4) for r in stand),
        tracking80=sum(survived(r, 8) for r in stand),
        tracking160=sum(survived(r, 16) for r in stand),
        tracking400=sum(survived(r, 40) for r in stand),
        tracking_finish=sum(r["finished_reference"] for r in stand),
        max_stand_ms=max((10 * r["ticks"] for r in stand), default=0),
        credited_substeps=5 * sum(r["ticks"] for r in details),
    )
