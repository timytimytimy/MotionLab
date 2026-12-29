"""Cache physical builds independently of policies and training algorithms."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch

from motionlab.body.anatomy import key
from motionlab.body.resets import load_starts
from motionlab.body.subjects import Shape
from motionlab.body import physics, subjects
from motionlab.data.artifacts import sha
from motionlab.infra.model_cache import ModelCache
from motionlab.infra.preparation import prepared
from motionlab.body import high_flexion as anatomy


class Population:
    def __init__(self, archive, web, cache, workers=8):
        self.web = web
        self.cache = cache
        self.workers = workers
        self.source = anatomy.source(archive)
        self.default = anatomy.assemble(self.source)
        scope = hashlib.sha256(sha(archive).encode())
        for module in (anatomy, physics, subjects):
            scope.update(Path(module.__file__).read_bytes())
        self.bank = ModelCache(cache / "bodies", self.default, scope.digest())
        self.bodies = {Shape(): self.default}
        self.starts = {}

    def build(self, s):
        return self.bank.get(
            json.dumps(s.values()).encode(), lambda: anatomy.assemble(self.source, s)
        )

    def setup(self, choices, *, pitch=25.0):
        choices = list(choices)
        new = list(dict.fromkeys(s for s, _ in choices if s not in self.bodies))
        for s, m in zip(new, prepared(new, self.build, self.workers), strict=True):
            self.bodies[s] = m

        def reset(pair):
            shape, widths = pair
            m = self.bodies[shape]
            k = (shape, tuple(widths), float(pitch))
            if k not in self.starts:
                x, c = load_starts(
                    m,
                    self.web,
                    widths,
                    shape,
                    "cpu",
                    torch.float64,
                    self.cache,
                    pitch=pitch,
                )
                self.starts[k] = (x.numpy(), c.numpy())
            return self.starts[k]

        models, states, tags, conditions = [], [], [], []
        for (s, widths), (x, c) in zip(
            choices, prepared(choices, reset, self.workers), strict=True
        ):
            for w, u, v in zip(widths, x, c, strict=True):
                models.append(self.bodies[s])
                states.append(u)
                tags.append(key(w, s))
                conditions.append(v)
        if len(set(tags)) != len(tags):
            raise ValueError("Repeated physical cases")
        return models, np.array(states), tags, np.array(conditions)


if __name__ == "__main__":
    import argparse
    from motionlab.experiments.workspace import workdir
    from motionlab.infra.model_cache import binary
    from .cohort import groups

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "archive", "cache", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    with workdir(a.out) as run:
        choices = groups("rollin")
        pop = Population(a.archive, a.web, a.cache)
        logs = []
        for i in range(3):
            if i == 1:
                pop.bodies.clear()
                pop.starts.clear()
            now = time.perf_counter()
            m, x, tags, c = pop.setup(choices)
            elapsed = time.perf_counter() - now
            identity = [hashlib.sha256(binary(b)).hexdigest() for b in m[::3]]
            if not i:
                old = identity, x, c
            elif not (
                identity == old[0]
                and np.array_equal(old[1], x)
                and np.array_equal(old[2], c)
            ):
                raise ValueError("Body or initial state changed")
            logs.append(
                dict(
                    pass_index=i,
                    seconds=elapsed,
                    subjects=len(identity),
                    cases=len(tags),
                    cache_bytes=pop.bank.budget.check(0)["used"],
                )
            )
            print(logs[-1], flush=True)
        run.json("timing.json", logs)
