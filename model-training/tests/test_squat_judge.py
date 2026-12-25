import itertools
import math
import unittest
from dataclasses import replace

import torch
from r1_progress import advance, drift
from squat_judge import Interval, Judge, Spec

S = Spec("synthetic", 100, 0, -0.01, 0.04, 0.05, 0.1, 0.02, 0.1)
TOP = Interval(
    (-0.4, -0.4), (0.0,) * 4, 0.0, 0.0, (True, True), True, False, True, 0.0, True
)
LOW = replace(TOP, depth=(0.01, 0.01), extension=(1.0,) * 4)
MID = replace(LOW, depth=(-0.2, -0.2))


def run(frames, s=S):
    j = Judge(s)
    j.step(TOP)
    return [j.step(x, command=i == 0) for i, x in enumerate(frames)]


class Oracle(unittest.TestCase):
    def test_deadline(self):
        for hz in (50, 100, 200):
            s = replace(S, hz=hz)
            for miss in (0, 1):
                lock = hz // 2 - miss
                events = run(
                    [LOW] * s.dwell + [MID] * (6 * hz - s.dwell - lock) + [TOP] * lock,
                    s,
                )
                self.assertEqual(events[-1].status, "timeout" if miss else "success")
                self.assertFalse(events[-1].bootstrap)
                self.assertEqual(sum(e.reward for e in events), 0 if miss else 10)

    def test_precedence(self):
        seq = [LOW] * 4 + [TOP] * 49
        self.assertTrue(run(seq)[-1].bootstrap)
        for args, why in [
            ({"retained": False}, "drop"),
            ({"physical": False, "fell": True}, "invalid"),
            ({"depth": (math.nan, 0.0)}, "invalid"),
            ({"extension": (None, 0, 0, 0)}, "invalid"),
            ({"fell": True}, "fall"),
            ({"slip": 0.03}, "support"),
            ({"feet": (True, False)}, "support"),
            ({"supported": False}, "support"),
            ({"bar_speed": None}, "invalid"),
        ]:
            self.assertEqual(run(seq + [replace(TOP, **args)])[-1].status, why)

    def test_reset(self):
        events = run(
            [LOW] * 4 + [TOP] * 49 + [replace(TOP, torso_speed=0.11)] + [TOP] * 50
        )
        self.assertEqual(events[-2].locked, 49)
        self.assertEqual(events[-1].status, "success")
        self.assertFalse(run([TOP])[0].bottom)

    def test_hysteresis(self):
        a = replace(LOW, depth=(-0.05, 0.02))
        b = replace(LOW, depth=(0.02, -0.05))
        for seq in (
            [a, b] * 10,
            [LOW, TOP] * 20,
            [MID] * 100,
            [LOW] * 3 + [MID] + [LOW] * 3,
        ):
            self.assertFalse(run(seq + [TOP] * 50)[-1].bottom)
        band = replace(LOW, depth=(-0.005, 0.01))
        self.assertFalse(run([LOW, band, band, LOW])[-1].bottom)
        e = run([LOW] * 4 + [MID, LOW] * 30)
        self.assertEqual(e[3].reward, 2)
        self.assertEqual(sum(x.reward for x in e), 2)

    def test_exhaustive(self):
        # Independent string oracle over four bilateral classes.
        samples = [
            LOW,
            replace(LOW, depth=(-0.005, 0.01)),
            replace(LOW, depth=(0.01, -0.005)),
            MID,
        ]
        for word in itertools.product("0123", repeat=7):
            e = run([samples[int(i)] for i in word])
            k = "".join(word).find("0000")
            self.assertEqual([x.tick for x in e if x.reward], [] if k < 0 else [k + 4])
            self.assertEqual(e[-1].bottom, k >= 0)

    def test_wait(self):
        j = Judge(S)
        with self.assertRaises(RuntimeError):
            j.step(LOW, command=True)
        self.assertEqual(j.step(LOW).status, "rejected")
        with self.assertRaises(RuntimeError):
            j.step(TOP)
        j = Judge(replace(S, bar_m_s=None))
        self.assertEqual(
            j.step(replace(TOP, bar_speed=None, retained=None)).status, "waiting"
        )
        self.assertEqual(j.step(TOP, command=True).status, "invalid")


class Progress(unittest.TestCase):
    def test_phase_and_terminal(self):
        for gamma in (0.99, 0.997):
            p = m = torch.zeros(2, dtype=torch.double)
            span = p + 0.4
            total = 0
            values = []
            for i, h in enumerate((-0.4, -0.2, 0.03, 0.03, -0.2, -0.4)):
                m, p, r = advance(
                    torch.full((2, 2), h, dtype=p.dtype),
                    m,
                    p,
                    span,
                    gamma,
                    torch.tensor([i == 3, i == 5]),
                )
                total += r[1] * gamma**i
                values.append(p[1].item())
                if i == 3:
                    self.assertEqual(float(p[0] + m[0]), 0.0)
                    self.assertGreater(float(m[1]), 0.5)
            self.assertGreater(values[4], values[1])
            self.assertEqual(values[2], values[3])
            self.assertAlmostEqual(float(total), 0.0, 12)

    def test_grad(self):
        x = torch.tensor(
            [[-0.17, -0.18], [-0.25, -0.21]], dtype=torch.double, requires_grad=True
        )
        m = torch.tensor([0.1, 0.9], dtype=x.dtype)

        def f(y):
            return advance(
                y, m, m, m * 0 + 0.4, 0.997, torch.zeros(2, dtype=torch.bool)
            )[2]

        self.assertTrue(torch.autograd.gradcheck(f, (x,)))
        v = torch.randn(
            x.shape, generator=torch.Generator().manual_seed(7), dtype=x.dtype
        )
        v /= v.norm()
        adj = (torch.autograd.grad(f(x).sum(), x)[0] * v).sum()
        for h in (0.001, 0.0001, 0.00001):
            diff = (f(x + h * v) - f(x - h * v)).sum() / (2 * h)
            self.assertLess(float(abs((diff - adj) / adj).detach()), 0.001)

    def test_parity(self):
        for dtype, tol in [(torch.double, 1e-6), (torch.float, 1e-4)]:
            x = torch.tensor([0.03, -0.03, 0.0], dtype=dtype)
            expected = 1 - math.exp(-0.5)
            self.assertTrue(
                torch.allclose(
                    drift(x, 0.03),
                    torch.tensor([expected, expected, 0], dtype=dtype),
                    atol=tol,
                    rtol=0,
                )
            )
            for z, mem in [(-0.18, 0.0), (-0.28, 0.9)]:
                q = 1 / (1 + math.exp(-8 * (z / 0.4 + 0.5)))
                y = torch.tensor([mem], dtype=dtype)
                r = advance(
                    torch.full((1, 2), z, dtype=dtype),
                    y,
                    y,
                    y * 0 + 0.4,
                    0.99,
                    torch.tensor([False]),
                )[2]
                self.assertLess(
                    abs(float(r) - (0.99 * max(mem, q * q) * (1 + (1 - q) ** 2) - mem)),
                    tol,
                )
