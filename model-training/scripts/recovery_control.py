"""Turn on the existing sagittal feedback only on the way back up."""

import numpy as np
from dip_balance import Balance, hip_terms
from dip_policy import Dip


class Recovery(Dip):
    """Evaluation only. A new Monitor must be connected on each reset."""

    def reset(self, *, seed=None, options=None):
        self.ctrl = None
        return super().reset(seed=seed, options=options)

    def connect(self, monitor, mode):
        self.ctrl = ctrl = Balance(
            self.body,
            monitor,
            self.h,
            {"balance": "upright", "hip": "combined", "ankle": "momentum"}[mode],
        )
        inertia, stiffness = hip_terms(self.body, self.h, ctrl)
        ctrl.pitch_lead = 2 * np.sqrt(inertia / stiffness)

    def distribute(self, y):
        self.extra = [0.0] * 4
        if not self.body.bottom:
            return super().distribute(y)
        c = self.ctrl
        if c is None:
            raise ValueError("connect fresh monitor after reset")
        command = c.allocate(y)
        self.extra = [
            1000 * c.pivot_error,
            getattr(c, "current_pitch", 0.0),
            getattr(c, "current_rate", 0.0),
            float(np.max(abs(c.last_delta - y))),
        ]
        return command
