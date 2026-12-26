"""Time device-resident physics candidates from real simulation states, excluding transfers."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from dip_dynamics import HEIGHT, WIDTH, batch_solve, direct, pack
from dip_policy import Dip
from rib_elastic import K_N_M


def capture(folder):
    with np.load(folder / "decoder.npz") as z:
        env = Dip(dict(z))
    with np.load(folder / "r00-0.npz") as z:
        actions = z["actions"]
    inputs = []
    reference = []
    last = -1
    try:
        env.reset(seed=7)
        knee = env.body.session.live.knee

        def record(*args):
            nonlocal last
            x = direct(*args)
            step = len(knee.rows)
            if step != last and step % 2 == 0 and len(inputs) < 1024:
                slot = np.zeros((HEIGHT, WIDTH))
                if pack(slot, *args):
                    inputs.append(slot)
                    reference.append(x)
                    last = step
            return x

        knee.acceleration_solver = record
        for a in actions:
            _, _, end, cut, info = env.step(a.clip(-1, 1))
            if end or cut:
                break
        if not info["success"] or len(inputs) != 1024:
            raise ValueError("expected a complete clean 40 mm recovery")
        return np.stack(inputs), np.stack(reference)
    finally:
        env.close()


def run(folder, device):
    import torch

    torch.set_num_threads(1)
    data, reference = capture(folder)
    results = []
    for count in (16, 128, 1024):
        tensor = torch.from_numpy(data[:count]).to(device)

        def sync():
            if device == "cuda":
                torch.cuda.synchronize()

        for _ in range(2):
            batch_solve(tensor, K_N_M)
        sync()
        times = []
        for _ in range(10):
            start = time.perf_counter()
            x, status = batch_solve(tensor, K_N_M)
            sync()
            times.append(time.perf_counter() - start)
        if status.any():
            raise RuntimeError("factorization failure")
        error = np.abs(x.cpu().numpy() - reference[:count])
        np.testing.assert_allclose(
            x.cpu().numpy(), reference[:count], atol=1e-7, rtol=1e-9
        )
        row = {
            "batch": count,
            "median_s": float(np.median(times)),
            "systems_s": float(count / np.median(times)),
            "max_abs": float(error.max()),
            "device": device,
        }
        results.append(row)
        print(json.dumps(row), flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder",
        type=Path,
        help="trusted original 6-worker first batch, seed 7, no push in lane 0",
    )
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    run(args.folder, args.device)
