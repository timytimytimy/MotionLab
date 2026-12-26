"""Optional CUDA Graph node timing for dip_batch_train; never used for acceptance timing."""

from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import dip_batch
import torch
from dip_batch import Batch, Lu
from dip_curves import Chart
from dip_geometry import Blades, Geometry
from dip_rigid import Constraints, Rigid
from dip_sparse import Project, Sparse


class GraphTrace:
    """Collect exclusive GPU time from the last substep of each control window.

    Event pairs are external graph nodes. They replay at the same addresses.
    Read them before the next window and keep the events alive with the graph.
    """

    def __init__(self):
        self.events = []
        self.samples = []

    def record(self, label):
        event = torch.cuda.Event(enable_timing=True, external=True)
        event.record()
        self.events.append((label, event))

    def timed(self, fn, label):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not torch.cuda.is_current_stream_capturing():
                return fn(*args, **kwargs)
            self.record(label)
            result = fn(*args, **kwargs)
            self.record(None)
            return result

        return wrapper

    def capture(self):
        # Install probes only while constructing the graph in this CLI process.
        with ExitStack() as stack:
            for owner, name, label in [
                (Batch, "tick", "other_physics"),
                (Geometry, "__call__", "kinematics_paths"),
                (Rigid, "dynamics", "rigid"),
                (Constraints, "__call__", "constraint_setup"),
                (Batch, "forces", "fibers"),
                (Chart, "project", "knee"),
                (Chart, "integrate", "integration"),
                (Blades, "__call__", "scapula"),
                (dip_batch, "projected_step", "contact_projection"),
                (Lu, "__call__", "linear_solve"),
                (Sparse, "__call__", "linear_solve"),
                (Project, "__call__", "rigid"),
                (dip_batch.ContactBlock, "__init__", "contact_setup"),
                (dip_batch.ContactBlock, "advance", "contact_projection"),
            ]:
                stack.enter_context(
                    patch.object(owner, name, self.timed(getattr(owner, name), label))
                )
            return stack.pop_all()

    def sample(self):
        self.events[-1][1].synchronize()
        previous = None
        stack = []
        times = defaultdict(float)
        for label, event in self.events:
            if stack:
                times[stack[-1]] += previous.elapsed_time(event)
            if label is None:
                stack.pop()
            else:
                stack.append(label)
            previous = event
        self.samples.append(times)

    def report(self):
        means = {
            name: sum(row[name] for row in self.samples) / len(self.samples)
            for name in self.samples[0]
        }
        return dict(sorted(means.items(), key=lambda pair: -pair[1]))
