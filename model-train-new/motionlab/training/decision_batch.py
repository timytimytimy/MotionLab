"""Collect continuous native fragments without treating dead slots as decisions."""

from time import perf_counter

from motionlab.tasks.tracking import Targets
from motionlab.training import window_ppo
from motionlab.training.tracking_rollout import rollout


def advance(
    session,
    library,
    reader,
    weight,
    rules,
    execution,
    record,
    progress,
    *,
    first_advantages=None,
):
    """One frozen behavior policy for the whole population, including refills."""
    t0 = perf_counter()
    args = session.args
    left = args.decisions_per_batch
    parts = []
    waves = 0
    while left:
        # Keep every action including failures. Shorten the last fragment
        # before drawing, never discard a suffix from already simulated data.
        lanes = min(left, reader.world.lanes)
        horizon = min(args.horizon, left // lanes)
        starts = library.sample(session.mix, session.rng, args.standing)
        plan = Targets(
            reader.world,
            library.clips,
            starts,
            horizon,
            clock=library.clock,
            subframes=True,
        )
        episode = rollout(
            session.policy,
            reader,
            plan,
            weight,
            rng=session.white,
            lattice=session.lattice,
            latent_rng=session.latent_rng,
            rules=rules,
            execution=execution,
            active_lanes=lanes,
        )
        part = window_ppo.prepare(session.policy, episode.batch, **session.discount)
        if not lanes <= len(part.samples) <= left:
            raise AssertionError("Lost starts or overspent the decision budget")
        parts.append(part)
        if first_advantages is not None:
            # Packing is time-major, with the live starts in leading lanes.
            first_advantages.extend(part.advantage[:lanes].tolist())
        left -= len(part.samples)
        waves += 1
        record(episode, starts)
        if args.adaptive and not args.standing:
            session.mix.observe(
                [s.phase for s in starts[:lanes]], episode.errors()[:lanes].numpy()
            )
        del episode
        progress(args.decisions_per_batch - left, perf_counter() - t0)
    t1 = perf_counter()
    result = session.update_windows(
        session.ppo, parts, execution, session.lattice, args.epochs
    )
    if result["decisions"] != args.decisions_per_batch:
        raise AssertionError("Incorrect optimizer population")
    return dict(
        waves=waves,
        rollout_s=t1 - t0,
        update_s=perf_counter() - t1,
        next_probabilities=session.mix.probabilities().tolist(),
        **result,
    )
