"""Compatibility imports still resolve to the same public objects."""

import unittest

from motionlab.experiments.runner import run
from motionlab.models import MusclePolicy
from motionlab.training.objective import Objective

from . import family_scale, motor_ppo, phase_ppo


class Compatibility(unittest.TestCase):
    def test_former_imports(self):
        self.assertIs(family_scale.run, run)
        self.assertIs(phase_ppo.Objective, Objective)
        self.assertIs(motor_ppo.MusclePolicy, MusclePolicy)
