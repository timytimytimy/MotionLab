"""Experimental batched unloaded physics. Use only accepted steps for training."""

import numpy as np
import torch
from dip_curves import Chart, Shoulder
from dip_dynamics import HEIGHT, WIDTH, N, projected_step, sticking_system
from dip_geometry import Blades, Geometry
from dip_resident import MuscleBatch
from dip_rigid import Constraints, Rigid, mv
from rib_elastic import K_N_M


def first_exit(previous, q, limits, errors, bounds):
    # errors is cumulative, including this tick. Numerical and mixed
    # failures take precedence over a simultaneous range crossing.
    x = q[:, 7:]
    outside = (
        limits.limited & ((x < limits.range[:, 0]) | (x > limits.range[:, 1]))
    ).any(1)
    return previous | (outside & (errors < bounds).all(1) & torch.isfinite(q).all(1))


class ContactBlock:
    """Schur complement of the linear, non-contact coordinates for one step."""

    def __init__(self, data, keep, drop, solve):
        self.keep, self.drop = keep, drop
        k = len(keep)
        # Fold only equality forces into the mass and RHS. Foot contact and
        # shoulder normals have no direct support on the eliminated axes.
        eq = data[:, N : N + 45]
        system = torch.baddbmm(
            data[:, :N], eq[:, :, :N].mT * data[:, None, -6, :45], eq
        )
        block = system[:, drop]
        rhs = torch.cat([-block[:, :, keep], block[:, :, N:]], 2)
        # Principal block of mass plus positive equality stiffness.
        self.map, self.status = getattr(solve, "positive", solve)(
            block[:, :, drop], rhs
        )
        top = system[:, keep]
        prod = top[:, :, drop] @ self.map
        prod[:, :, :k] += top[:, :, keep]
        prod[:, :, k:] = top[:, :, N:] - prod[:, :, k:]
        small = data.new_zeros(len(data), k + 48 + 6, k + 1)
        small[:, :k] = prod
        feet = data[:, N + 45 : N + 93]
        small[:, k:-6, :k] = feet[:, :, keep]
        small[:, k:-6, k] = feet[:, :, N]
        self.weights = data[:, -6, 45:93, None]
        self.base = torch.baddbmm(
            prod, small[:, k:-6, :k].mT * self.weights.mT, small[:, k:-6]
        )
        self.small = small
        self.solve = solve
        self.unsupported = (feet[:, :, drop] != 0).any((1, 2))

    def advance(self, data, warm, rounds):
        k = len(self.keep)
        s = self.small
        s[:, -1, :k] = data[:, -1, self.keep]
        s[:, -5:-3, :k] = data[:, -5:-3, self.keep]
        self.unsupported |= (data[:, -5:-3, self.drop] != 0).any((1, 2))
        # Implicit damping couples all accelerations into the end gap.
        L = data[:, -3:-1]
        term = L[:, :, self.drop] @ self.map
        s[:, -3:-1, :k] = L[:, :, self.keep] + term[:, :, :k]
        s[:, -3:-1, k] = L[:, :, N] - term[:, :, k]
        x, _, _, status = projected_step(
            s,
            None,
            None,
            None,
            rounds,
            self.solve,
            None if warm is None else warm[:, self.keep],
            self.base,
            self.weights,
        )
        full = x.new_empty(len(x), N)
        full[:, self.keep] = x
        full[:, self.drop] = mv(self.map[:, :, :k], x) + self.map[:, :, k]
        return full, status | self.status | self.unsupported.int()


class Batch:
    def __init__(
        self,
        env,
        n,
        geometry,
        muscle=None,
        device="cuda",
        *,
        support_factory,
        lifters=False,
        web_demo=None,
    ):
        if n < 1 or device not in ("cpu", "cuda") or (device == "cuda" and not muscle):
            raise ValueError(
                "expected positive batch size, CPU or CUDA with muscle library"
            )

        from dip_backend import require_legacy_body

        if web_demo is not None and not lifters:
            raise ValueError("Web anatomy requires lifters physics")
        self.lifters = lifters
        if lifters:
            from high_knee import model_id

            expected = "lai140-glmax2-lifters-v1"
            if web_demo is not None:
                from web_body import record, tag, verified_subject

                subject = verified_subject(web_demo)
                expected += tag(subject)
                live = record(env.body)
                if (
                    "ablation" in subject
                    or str(web_demo["knee_model"]) != expected
                    or not live
                    or verified_subject(dict(live, knee_model=model_id())) != subject
                ):
                    raise ValueError("unmatched Web anatomy")
                ratio = web_demo["web_ratio"]
                if ratio.shape != (416,) or not np.all(
                    np.isfinite(ratio) & (ratio > 0)
                ):
                    raise ValueError("invalid Web fiber ratios")
                np.testing.assert_allclose(live["web_ratio"], ratio, atol=1e-9, rtol=0)

            if (
                model_id() != expected
                or not env.body.hard_contact
                or model_id() not in env.body.config
            ):
                raise ValueError("requires lifters and simultaneous mesh contact")
        else:
            require_legacy_body(env.body)
        self.n = n
        self.device = device
        m = env.body.m
        s = env.body.session
        live = s.live
        self.h = m.opt.timestep
        self.geo = Geometry(env, geometry, device)
        self.solve = Lu(geometry) if device == "cuda" else torch.linalg.solve_ex
        self.blades = Blades(env, geometry, device)
        self.rig = Rigid(m, device)
        self.rig.enable_spatial(getattr(self.solve, "spatial", None))
        self.rig.enable_points(getattr(self.solve, "points", None))
        self.constraints = Constraints(m, self.rig, device, s.cache["reset"][1])
        self.chart = Chart(live.knee, device)
        if self.lifters:
            from dip_lifters import Compression, Unilateral

            if self.geo.excursions is None:
                raise ValueError("missing donor muscle paths")
            self.compression = Compression(live.knee.tissue, self.rig, device)
            self.stops = Unilateral(live.knee.stops, self.put, device)
        self.extra = Shoulder(live.drive.parts, device)
        drive = live.drive
        self.case = s.cache["reset"][0].case
        if drive.indices != list(range(416, 438)) or live.method != "euler":
            raise ValueError("activation order")
        params = np.vstack(
            [
                drive.base.params,
                [
                    [
                        a.getActivationTimeConstant(),
                        a.getDeactivationTimeConstant(),
                        a.getMinimumActivation(),
                    ]
                    for a, _ in drive.parts
                ],
            ]
        )
        self.params = self.put(params)
        self.cuda = (
            MuscleBatch(muscle, {**self.case.t, "params": params, "h": self.h})
            if device == "cuda"
            else None
        )
        self.rib = int(m.geom("torso_geom_13").bodyid[0])
        self.mask = (
            self.rig.anc[[int(m.geom("scapula_" + i).bodyid[0]) for i in "lr"]]
            - self.rig.anc[self.rib]
        )
        # Derive structural support from the tree, including knee dependencies.
        active = torch.cat([self.mask, self.constraints.mask]).bool().any(0)
        active[self.chart.j[active[self.chart.i]].unique()] = True
        reduced = active[self.chart.keep]
        self.keep = torch.where(reduced)[0]
        self.drop = torch.where(~reduced)[0]
        if getattr(self.solve, "factor", None):
            from dip_sparse import prepare

            self.solve.sparse = prepare(self.solve.factor, self)
        self.condense = not self.lifters and 0 < len(self.keep) < N
        self.margin = self.put(live.knee.surface.margin)
        _, d, f = live.boundary
        self.init = [
            self.put(x) for x in (d.qpos, d.qvel, drive.history[-1], f, live.knee.last)
        ] + [self.extra.initial]
        self.reset()
        self.support = support_factory(self, env)
        self.window = self.q.new_zeros(self.n, self.support.width)

    def put(self, x):
        return torch.tensor(np.asarray(x), device=self.device, dtype=torch.double)

    def reset(self):
        # Captured graphs retain the input addresses across episodes.
        if hasattr(self, "q"):
            for name, initial in zip(self.state[:6], self.init, strict=True):
                getattr(self, name).copy_(initial)
            self.errors.zero_()
            self.range_first.zero_()
            self.push.zero_()
            self.window.zero_()
            return
        self.q, self.v, self.act, self.fiber, self.warm, self.shoulder = [
            x.repeat(self.n, 1) for x in self.init
        ]
        self.push = self.q.new_zeros((self.n, 2) if self.lifters else self.n)
        self.errors = self.q.new_zeros(self.n, 6)
        self.range_first = self.q.new_zeros(self.n, dtype=torch.bool)

    def forces(self, u, l, r):
        h = self.h
        extra, self.shoulder, bad = self.extra.advance(
            l[:, 416:], -mv(r[:, 416:], self.v), self.act[:, 416:], self.shoulder, h
        )
        if self.cuda:
            f = torch.empty_like(self.fiber)
            error = torch.empty_like(f)
            self.cuda.advance(
                u, l[:, :416].contiguous(), self.act, self.fiber, f, error
            )
        else:
            outputs = [
                self.case.step(x.copy(), y.copy(), z.copy(), h)
                for x, y, z in zip(
                    l[:, :416].numpy(),
                    self.fiber.numpy(),
                    self.act[:, :416].numpy(),
                    strict=True,
                )
            ]
            self.fiber, f, error = [
                self.put(np.array(a)) for a in zip(*outputs, strict=True)
            ]
            scale = 0.5 + 1.5 * self.act
            delta = u - self.act
            a, b, c = self.params.T
            self.act = (
                self.act + h * delta / torch.where(delta > 0, a * scale, b / scale)
            ).maximum(c)
        self.force = torch.cat([f, extra], 1)
        return mv(r.mT, self.force), bad, error.abs().amax(1)

    def tick(self, u, corrections=4, refinements=12, static=False, screen=False):
        h, q, v = self.h, self.q, self.v
        p, axis, l, r = self.geo(q)
        project = getattr(self.solve, "project", None) if static else None
        mass, bias, com, _ = self.rig.dynamics(p, axis, v, spatial=bool(project))
        J, D, ref, bad, points = self.constraints(q, v, p, axis)
        tau, invalid, fiber_err = self.forces(u, l, r)
        if self.lifters:
            internal, self.tissue_force, self.tissue_energy = self.compression.apply(
                p, axis
            )
            tau += internal
        t = self.support.torso
        jt = self.rig.point(axis, com[:, t : t + 1], self.rig.anc[t : t + 1])[:, 0]
        if self.push.ndim == 2:
            tau += mv(jt[:, :2].mT, self.push)
        else:
            tau += jt[:, 0] * self.push[:, None]
        P, c, outside = self.chart.project(q, v)
        if project:
            mass, A, system = project(self.rig, mass, P, h)
        else:
            A = P.mT @ mass @ P
            system = A + h * (P.mT @ (self.rig.damping[:, None] * P))
        transition_solver = (
            getattr(self.solve, "positive", self.solve) if static else self.solve
        )
        if self.lifters:
            A = system
            advance = P
            status = q.new_zeros(len(q), dtype=torch.int32)
        else:
            transition, status = transition_solver(system, A)
            advance = P @ transition
        data = q.new_zeros(self.n, HEIGHT, WIDTH)
        data[:, :N, :N] = A
        data[:, :N, N] = mv(P.mT, tau - mv(mass, c) - bias - self.rig.damping * v)
        data[:, N : N + 93, :N] = J @ P
        data[:, N : N + 93, N] = ref - mv(J, c)
        data[:, -6, :93] = D
        history = getattr(self, "blade_cache", None) if static else None
        saved = getattr(self, "start_contact", None)
        if saved is None:
            gap, x, y, reference = self.blades(p, history, save=True)
        else:
            # A retry starts at exactly the graph's input pose. Only the
            # initial witnesses can be shared, never the predicted endpoint.
            best, bounds = saved
            gap, x, y = best[:, :, 0].sqrt(), best[:, :, 1:4], best[:, :, 4:]
            reference = (p, best, bounds)
            del self.start_contact
        if history:
            for prev, current in zip(history, reference, strict=True):
                prev.copy_(current)
        rot = p[:, self.rib, None, 1:].mT
        unit = mv(rot, y - x) / gap[:, :, None]
        point = p[:, self.rib, None, 0] + mv(rot, y)
        start = mv(self.rig.point(axis, point, self.mask).mT, unit)
        block = (
            ContactBlock(data, self.keep, self.drop, self.solve)
            if static and self.condense
            else None
        )
        sticking = sticking_system(data) if block is None else None
        normal = start
        initial_bad = bad | invalid | outside | (gap <= 0).any(1)
        bad = initial_bad
        if self.lifters and not static:
            refinements = (
                refinements
                if screen
                else getattr(self, "retry_limit", max(refinements, 262))
            )
            previous = None
            weight = torch.full_like(gap, 0.6)
        local = None
        if self.lifters and not static and hasattr(self, "schur_stats"):
            from dip_schur import ShoulderUpdate

            local = ShoulderUpdate(self.schur_stats, v[:, self.chart.keep])
        prefix = (
            []
            if static
            and self.lifters
            and refinements == 1
            and not hasattr(self, "first_rounds")
            else None
        )
        reactions = [] if static and hasattr(self, "first_rounds") else None
        for i in range(refinements + 1):
            data[:, -1, :N] = self.warm
            data[:, -5:-3, :N] = normal @ P
            data[:, -3:-1, :N] = h * h * (normal @ advance)
            data[:, -3:-1, N] = self.margin - gap - h * mv(normal, v)
            # After a secant update the preceding solution is already close.
            warm = self.warm if static and i else None
            rounds = 1 if warm is not None else corrections
            if prefix is not None and i == 1:
                # The short solve is the first three corrections of the long
                # one only when both the normal and warm active set match.
                a, _, res, info = prefix[0]
            elif self.lifters:
                planes = self.stops.rows(q, v, P, h, normal, gap)
                coupled = getattr(self, "coupled", None)
                project_step = (
                    coupled
                    if not static and self.n == 1 and coupled is not None
                    else projected_step
                )
                proposal = (
                    local.attempt(data, planes, h) if local is not None and i else None
                )
                if proposal is not None:
                    a, _, res, info = proposal
                else:
                    if local is not None:
                        project_step = projected_step
                    solve_args = {}
                    guess = None
                    budget = max(10, corrections)
                    if static:
                        budget = 3 if i else 6
                        if reactions is not None:
                            budget = 1 if i else self.first_rounds
                            guess = (
                                self.warm
                                if i or getattr(self, "predict", False)
                                else None
                            )
                            # The active set depends on the reaction even at
                            # zero penetration. Reuse both Newton variables
                            # within this tick only, never across lane resets.
                            solve_args["reaction_history"] = reactions
                            if i:
                                solve_args["initial_lam"] = reactions[-1]
                    a, _, res, info = project_step(
                        data,
                        None,
                        None,
                        None,
                        budget,
                        self.solve,
                        guess,
                        sticking,
                        unilateral=(*planes, h, self.stops.ids if static else None),
                        **solve_args,
                        **({"shoulder": local} if local is not None else {}),
                        **({"prefix": prefix} if prefix is not None else {}),
                    )
            elif block is None:
                a, _, res, info = projected_step(
                    data, None, None, None, rounds, self.solve, warm, sticking
                )
            else:
                a, info = block.advance(data, warm, rounds)
            status = status | info
            if prefix is not None:
                # batch_solve reads warm only through these two active flags.
                # Once these and the secant planes are fixed, repeating the
                # same 3 Newton steps has exactly the same inputs.
                tissue = data[:, -3:-1]

                def active(x, tissue=tissue):
                    return tissue[:, :, N:] > tissue[:, :, :N] @ x[:, None, :].mT

                same = (active(self.warm) == active(a)).all((1, 2))
                self.fixed_contact = same if i == 0 else (self.fixed_contact & same)
            self.warm = a
            vel = v + h * mv(advance, a)
            delta = h * vel
            new_q, extrap = self.chart.integrate(q, vel, h)
            end = self.blades(self.geo(new_q, only_pose=True), reference)[0]
            if self.lifters and not static and not screen:
                # Never commit a predicted intersection. Use a secant to the
                # last separated point, as in Discrete.refine, then re-solve.
                cut = end <= 0
                if cut.any() and i < refinements:
                    lo = torch.zeros_like(end)
                    hi = torch.ones_like(end)
                    for _ in range(24):
                        mid = (lo + hi) * 0.5
                        frac = 1.0 + ((mid - 1) @ self.mask)
                        probe = self.chart.integrate(q, (delta / h) * frac, h)[0]
                        safe = (
                            self.blades(self.geo(probe, only_pose=True), reference)[0]
                            > 0
                        )
                        lo = torch.where(safe, mid, lo)
                        hi = torch.where(safe, hi, mid)
                    rel = self.mask * delta[:, None, :] * lo[:, :, None]
                    change = (-gap - (start * rel).sum(2)) / rel.square().sum(
                        2
                    ).clamp_min(1e-40)
                    normal = torch.where(
                        cut[:, :, None], start + change[:, :, None] * rel, normal
                    )
                    bad |= (cut & (lo <= 0)).any(1)
                    continue
            bad = bad | extrap | (end <= 0).any(1)
            dx = mv(normal, delta)
            force = K_N_M * (self.margin - gap - dx).relu()
            err = torch.where(
                (force > 0) | (end < self.margin), (dx - (end - gap)).abs(), 0.0
            )
            if prefix is not None:
                self.fixed_contact &= (err < 1e-12).all(1)
            if i == refinements or (not static and not (err >= 1e-12).any().item()):
                break
            rel = self.mask * delta[:, None, :]
            scale = (end - gap - mv(start, delta)) / rel.square().sum(2).clamp_min(
                1e-40
            )
            candidate = torch.where(
                (err >= 1e-12)[:, :, None], start + scale[:, :, None] * rel, normal
            )
            if self.lifters and not static and i >= 12:
                diff = candidate - normal
                if previous is not None:
                    # Vector Aitken relaxation, independent for each
                    # shoulder and trajectory. The fixed point and the
                    # required work/geometry tolerances stay unchanged.
                    change = diff - previous
                    denom = change.square().sum(2)
                    factor = -(previous * change).sum(2) / denom.clamp_min(1e-40)
                    weight = torch.where(
                        denom > 1e-40, (weight * factor).clamp(0.001, 1.0), weight
                    )
                previous = diff
                normal = normal + weight[:, :, None] * diff
            else:
                normal = candidate
        if block is not None:
            # Test the original equations after reconstruction. A failed
            # candidate is retried from the original state without reduction.
            _, _, res, _ = projected_step(
                data, None, None, None, corrections=0, initial=a
            )
        jar = mv(data[:, N : N + 93, :N], a) - data[:, N : N + 93, N]
        measurement = self.support.measure(self, p, axis, points, jar, D)
        self.window = self.window.maximum(measurement)
        if self.lifters and self.support.width == 10:
            self.window[:, 6:] = measurement[:, 6:]
        bad = (
            bad
            | self.support.invalid(new_q)
            | (~torch.isfinite(new_q)).any(1)
            | (~torch.isfinite(vel)).any(1)
        )
        self.checks = torch.stack(
            [initial_bad, bad, status != 0, extrap, self.support.invalid(new_q)], 1
        )
        self.q, self.v = new_q, vel
        energy = force * dx + 0.5 * K_N_M * (
            (self.margin - end).relu().square() - (self.margin - gap).relu().square()
        )
        peak = res.abs().amax(1)
        power = (res * v[:, self.chart.keep]).sum(1).abs()
        metrics = torch.stack(
            [
                (bad | (status != 0)).double(),
                peak,
                power,
                err.amax(1),
                energy.amax(1).relu(),
                fiber_err,
            ],
            1,
        )
        self.errors = self.errors.maximum(metrics)
        if hasattr(self, "event_bounds"):
            # A later tick may start outside the supported domain. Preserve
            # the first certified exit before that tick taints the window.
            self.range_first = first_exit(
                self.range_first,
                new_q,
                self.constraints,
                self.errors,
                self.event_bounds,
            )

    state = (
        "q",
        "v",
        "act",
        "fiber",
        "warm",
        "shoulder",
        "errors",
        "window",
        "push",
        "range_first",
    )

    def capture(self, command, corrections=3):
        """Capture common case, commit only after checking both contact residuals."""
        import copy

        self.command = command.clone()
        # Use a tighter residual gate for the speculative path than for
        # final acceptance, so marginal cases get a full pivoted solve.
        self.limits = self.put([1.0, 1e-9, 1e-9, 1e-12, 1e-9, 1e-6])
        self.retry_count = 0
        self.graph = torch.cuda.CUDAGraph()
        if self.blades.refresh:
            self.blade_cache = self.blades(self.geo(self.q, only_pose=True), save=True)[
                -1
            ]
        work = copy.copy(self)

        def step():
            for name in self.state:
                setattr(work, name, getattr(self, name).clone())
            # Speculative pass. replay() restores and solves unconverged
            # worlds from the original state with the full iteration budget.
            work.tick(
                self.command,
                corrections,
                getattr(self, "speculative_refinements", 3) if self.lifters else 1,
                static=True,
            )
            return (work.errors < self.limits).all(1)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.valid = step()
            if hasattr(work, "fixed_contact"):
                # A fixed but rejected candidate must go directly to the
                # original pivoted solver, never into the simulated state.
                self.unsettled = ~(
                    work.fixed_contact & (work.errors[:, 3] < self.limits[3])
                )
            self.needs_retry = ~self.valid
            if self.lifters:
                # A failed earlier substep already disqualifies this lane.
                # Do not solve it repeatedly while other worlds continue.
                self.needs_retry &= (self.errors < self.limits).all(1)
        self.work = work

    def capture_direct(self, command):
        """Capture a warm start with two discrete-normal refinements."""
        if not self.lifters or self.device != "cuda" or hasattr(self, "fast"):
            raise ValueError("requires plain lifters CUDA physics")
        self.predict = True
        self.first_rounds = 5
        self.speculative_refinements = 2
        self.capture(command)

    def capture_recovery(self, width):
        """Retry compacted worlds in a fixed graph before the pivoted fallback."""
        import copy

        if (
            not hasattr(self, "first_rounds")
            or not 1 <= width <= self.n
            or hasattr(self, "recovery")
        ):
            raise ValueError("invalid recovery graph")
        small = copy.copy(self)
        small.n = width
        for name in self.state:
            setattr(small, name, getattr(self, name)[:width].clone())
        small.speculative_refinements = 7
        small.first_rounds = 7
        small.predict = False
        small.capture(self.command[:width])
        self.recovery = small
        self.recovered = self.recovery_calls = 0

    def recover(self, ids, u, work):
        small = self.recovery
        pending = []
        for group in ids.split(small.n):
            # Inactive padding lanes retain their previous input. They cannot
            # affect another world's equations or be copied into the output.
            n = len(group)
            for name in self.state:
                getattr(small, name)[:n].copy_(
                    getattr(self, name).index_select(0, group)
                )
            small.command[:n].copy_(u.index_select(0, group))
            small.graph.replay()
            self.recovery_calls += 1
            for name in self.state:
                getattr(work, name).index_copy_(0, group, getattr(small.work, name)[:n])
            pending.append(~small.valid[:n].clone())
        failed = ids[torch.cat(pending)]
        self.recovered += len(ids) - len(failed)
        return failed

    def enable_fast(self, command):
        import copy

        if not self.lifters or not hasattr(self, "graph"):
            raise ValueError("requires captured lifters physics")
        fast = copy.copy(self)
        fast.speculative_refinements = 1
        fast.capture(command)
        self.fast = fast
        self.backoff = 0
        self.fast_misses = 0

    def replay(self, u):
        import copy

        candidate = self
        if hasattr(self, "fast"):
            if self.backoff:
                self.backoff -= 1
            else:
                fast = self.fast
                fast.command.copy_(u)
                fast.graph.replay()
                if not fast.unsettled.any().item():
                    candidate = fast
                else:
                    self.fast_misses += 1
                    self.backoff = 9
        if candidate is self:
            self.command.copy_(u)
            self.graph.replay()
        ids = torch.where(candidate.needs_retry)[0]
        work = candidate.work
        self.retry_count += len(ids)
        profile = getattr(self, "profile", None)
        if len(ids) and profile is not None:
            profile.begin(candidate, ids)
        if len(ids) and hasattr(self, "recovery"):
            ids = self.recover(ids, u, work)
        # Recompute difficult lanes from the original state. Never mix
        # partial Newton iterates or commit an unverified screen result.
        for screen in (True, False) if self.lifters and len(ids) > 16 else (False,):
            if not len(ids):
                break
            retry = copy.copy(self)
            retry.n = len(ids)
            for name in self.state:
                setattr(retry, name, getattr(self, name)[ids])
            if (
                getattr(self, "reuse_contact", False)
                and self.blades.screen
                and hasattr(candidate, "blade_cache")
            ):
                _, best, bounds = candidate.blade_cache
                retry.start_contact = (
                    best.index_select(0, ids),
                    bounds.index_select(2, ids),
                )
            if hasattr(self, "probe_contact"):
                self.probe_contact(candidate, ids)
            stats = getattr(retry, "schur_stats", None)
            before = stats["accepted"] if stats is not None else 0
            retry.tick(u[ids], 4, 5 if screen else 12, screen=screen)
            changed = stats is not None and stats["accepted"] > before
            shadow = getattr(self, "schur_shadow", False)
            if changed and (shadow or not (retry.errors < self.limits).all().item()):
                # A local algebraic certificate does not certify the integrated
                # geometry or work. Restore every pre-step buffer before retry.
                if shadow:
                    trial = retry.q, retry.v, (retry.errors < self.limits).all(1)
                else:
                    stats["substep_fallback"] += 1
                del retry.schur_stats
                for name in self.state:
                    setattr(retry, name, getattr(self, name)[ids])
                retry.tick(u[ids], 4, 5 if screen else 12, screen=screen)
                if shadow:
                    from dip_schur import compare_substep

                    compare_substep(stats, trial, retry, self.limits)
            for name in self.state:
                getattr(work, name)[ids] = getattr(retry, name)
            if screen:
                ids = ids[~(retry.errors < self.limits).all(1)]
        if profile is not None:
            profile.finish()
        for name in self.state:
            getattr(self, name).copy_(getattr(work, name))


class Lu:
    def __init__(self, library):
        import ctypes as ct

        lib = ct.CDLL(str(library))
        self.cones = getattr(lib, "newton_terms", None)
        if self.cones:
            self.cones.argtypes = [
                ct.c_void_p,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
                ct.c_int,
                ct.c_void_p,
                ct.c_double,
                ct.c_void_p,
                ct.c_void_p,
            ]
            self.cones.restype = ct.c_int
        self.spatial = getattr(lib, "spatial_terms", None)
        self.points = getattr(lib, "point_terms", None)
        self.factor = getattr(lib, "factor_tree_packed", None)
        self.project_fn = getattr(lib, "project_mass", None)
        self.capacity = 8000 if self.factor and lib.enable_sparse() == 0 else 6000
        self.sparse = {}
        self.tile = lib.solve_tile if lib.enable_tile() == 0 else None
        if self.tile:
            self.tile.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
            self.tile.restype = ct.c_int
        self.small = getattr(lib, "solve_contact", None)
        if self.small:
            self.small.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
            self.small.restype = ct.c_int
        self.solve = lib.solve_lu
        self.solve.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 3 + [ct.c_void_p] * 5
        self.solve.restype = ct.c_int

    def correct(self, data, weights, a, steps, status):
        assert data.is_contiguous() and weights.stride(1) == 1
        for _ in range(steps):
            h = a.new_empty(len(a), 34, 34)
            r = a.new_empty(a.shape)
            a = a.contiguous()
            rc = self.cones(
                torch.cuda.current_stream().cuda_stream,
                len(a),
                data.data_ptr(),
                weights.data_ptr(),
                weights.stride(0),
                a.data_ptr(),
                K_N_M,
                h.data_ptr(),
                r.data_ptr(),
            )
            if rc:
                raise RuntimeError(("cone correction", rc))
            dx, info = self(h, r)
            a = a - dx
            status = status | info
        return a, status

    def positive(self, A, B):
        """Only for SPD mass systems. Failed candidates retry with pivots."""
        kernel = self.sparse.get(A.shape[1])
        x, info = kernel(A, B) if kernel else self(A, B, pivot=False)
        residual = torch.baddbmm(B, A, x, beta=-1).abs().amax((1, 2))
        return x, info | (~(residual < 1e-9)).int()

    def __call__(self, A, B, *, pivot=True):
        count, n, _ = A.shape
        tile = self.small if n == 34 else self.tile
        if (
            tile
            and n in (N, 34)
            and B.numel() == count * n
            and torch.cuda.is_current_stream_capturing()
        ):
            matrix = A.contiguous()
            rhs = B.contiguous()
            out = torch.empty_like(rhs)
            info = A.new_empty(count, dtype=torch.int32)
            rc = tile(
                torch.cuda.current_stream().cuda_stream,
                count,
                *(t.data_ptr() for t in (matrix, rhs, out, info)),
            )
            if rc:
                raise RuntimeError(("tile solve", rc))
            return out, info
        matrix = A.mT.clone(memory_format=torch.contiguous_format)
        b = B.reshape(count, n, -1).mT.clone(memory_format=torch.contiguous_format)
        pool = A.new_empty(count * 2, dtype=torch.long)
        piv = A.new_empty((count, n), dtype=torch.int32) if pivot else None
        info = A.new_empty(count, dtype=torch.int32)
        rc = self.solve(
            torch.cuda.current_stream().cuda_stream,
            torch.cuda.current_blas_handle(),
            n,
            b.shape[1],
            count,
            matrix.data_ptr(),
            b.data_ptr(),
            pool.data_ptr(),
            piv.data_ptr() if pivot else None,
            info.data_ptr(),
        )
        if rc:
            raise RuntimeError(("cuBLAS LU", rc))
        return b.mT.reshape(B.shape), info
