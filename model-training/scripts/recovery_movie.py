"""Synchronized 3D and muscle comparisons. Only use accepted windows."""

import argparse
from pathlib import Path

import numpy as np
from balance_review import load
from bridge_movie import compare, render
from squat_view import BLUE, TEAL


def series(folder, scene, muscles, indices=None):
    states = load(folder, "states")["cases"]
    pairs = [
        ("dip", 20, "前推 20 N", "original", "原控制"),
        ("dip", -20, "后推 20 N", "original", "原控制"),
        ("bridge", 0, "无扰动", "balance", "踝髋腰反馈"),
    ]
    for task, force, pulse, mode, label in pairs:
        if indices and force != 0:
            continue
        trials = []
        goal = 40 if task == "dip" else 80
        for policy, name, color in ((mode, label, BLUE), ("ankle", "踝反馈", TEAL)):
            key = f"{task}-{policy}-0.5-{force}"
            d = load(folder, key)
            q = np.array(states[key]["trace"])[1:]
            support = np.array(d["trace"])
            loads = np.array(load(folder, "loads-" + key)["trace"])
            with np.load(folder / (key + ".npz")) as z:
                obs = z["obs"]
                np.testing.assert_array_equal(muscles, z["names"][:416])
            if len(obs) != len(q) + 1 or not d["valid"] == len(q) == len(
                support
            ) == len(loads):
                raise ValueError("timeline")
            np.testing.assert_array_equal(q[:, 0], loads[:, 0])
            np.testing.assert_array_equal(q[:, 0], support[:, 0])
            # Map the four chart inputs plus joint and task labels to compare().
            data = np.zeros((len(q), 16))
            data[:, [1, 4, 7, 9, 14, 15]] = q[:, [1, 6, 4, 9, 11, 12]]
            data[:, 11] = support[:, 9]
            data[:, 8] = support[:, 10:12].sum(1)
            data[:, 10] = support[:, 12:14].sum(1)
            trials.append((dict(d, label=name), data, obs, loads, color))
        title = f"徒手浅蹲    /    {goal} mm    ·    {pulse}"
        yield from compare(scene, trials, indices, feedback=title, goal=goal)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--preview", type=int)
    a = p.parse_args()
    render(a.folder, a.out, a.preview, series)
