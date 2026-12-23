"""Experimental fixed-pose probe implementation for the 33+17 shoulder model."""
import numpy as np
import opensim as osim


def build(p, target, n, dof):
    # prepare_pose has already assembled the pose. Only forces are changing.
    # Keep every column including reserves, since the rank test uses them.
    model, state = p._model, p._state
    controls = p._modelControls
    zero, one = osim.Vector(1, 0.), osim.Vector(1, 1.)
    for act in p._actuators[33:]:
        act.setControls(zero, controls)
    for m, passive in zip(p._muscles, p._forcePassive, strict=True):
        m.setOverrideActuation(state, passive)
    acc = np.empty((dof, n + 1))
    force = np.empty((3, n + 1))
    for k in range(n+1):
        j = k-1
        if 0 <= j < 33:
            p._muscles[j].setOverrideActuation(state, p._forcePassive[j]+p._forceActive[j])
        elif j >= 33:
            p._actuators[j].setControls(one, controls)
        model.realizeVelocity(state)
        model.setControls(state, controls)
        model.realizeAcceleration(state)
        acc[:, k] = [c.getAccelerationValue(state) for c in p._coordinates]
        reaction = p._GHjoint.calcReactionOnParentExpressedInGround(state)
        force[:, k] = reaction.get(1).to_numpy()
        if 0 <= j < 33:
            p._muscles[j].setOverrideActuation(state, p._forcePassive[j])
        elif j >= 33:
            p._actuators[j].setControls(zero, controls)
    return (acc[:, 1:]-acc[:, :1], target-acc[:, 0],
            force[:, 1:]-force[:, :1], force[:, 0])
