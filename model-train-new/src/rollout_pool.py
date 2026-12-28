"""Compatibility surface for the optional physical slot queue."""

from functools import partial

from motionlab.infra.compact import PhysicsPool
from motionlab.tasks.squat import MEASUREMENT_WIDTH
from motionlab.training.sampling import collect_pool as _collect_pool

__all__ = ["PhysicsPool", "collect_pool"]


collect_pool = partial(_collect_pool, measurement_width=MEASUREMENT_WIDTH)
