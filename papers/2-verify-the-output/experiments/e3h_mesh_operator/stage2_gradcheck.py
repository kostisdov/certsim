"""Stage 2 gradient check of the training path (PyTorch env): standardized latent output -> P ->
boundary values -> energy + nodal losses, float64 on the CPU; autograd directional derivative
against central finite differences (the loss is quadratic in the output, so they agree up to
rounding). Also checks that the MPS -> CPU float64 path gives the same head output as the CPU.

    uv run --project ../e3b_fno python stage2_gradcheck.py      # writes results/stage2/gradcheck.json
"""

import json

import numpy as np
import torch

from stage2common import Stiffness, members, write_json
from train_tri import DEVICE, E3C, OUT, Head, Member, losses


def main():
    meta0 = json.loads((E3C / "train_meta.json").read_text())
    head, K = Head(meta0), Stiffness()
    m = Member(members("train")[0], K)
    pred = np.load(E3C / "predictions.npz")
    base = torch.tensor(pred["calib"][0] / np.array([meta0["v_sd"], meta0["psi_sd"]])[:, None, None], dtype=torch.float64)
    rng = np.random.default_rng(0)

    def f(y):
        v, p = head(y)
        a, b, c = losses(v, p, m, head)
        return float(a + b + c)

    rows = []
    for t in range(3):
        x = base.clone().requires_grad_(True)
        v, p = head(x)
        lv, lp, nd = losses(v, p, m, head)
        (lv + lp + nd).backward()
        d = torch.tensor(rng.normal(size=tuple(x.shape))) * 1e-3
        g = float((x.grad * d).sum())
        with torch.no_grad():
            for h in (1.0, 0.1):
                fd = (f(base + h * d) - f(base - h * d)) / (2 * h)
                rows.append(dict(direction=t, step=h, autograd=g, fd=fd, rel=abs(g - fd) / abs(fd)))
                print(rows[-1], flush=True)
    x32 = base.float()
    v1, p1 = head(x32.to(DEVICE))
    v2, p2 = head(x32)
    dev = dict(device=DEVICE, max_abs_diff_v=float((v1 - v2).abs().max()), max_abs_diff_psi=float((p1 - p2).abs().max()))
    print(dev)
    write_json(OUT / "gradcheck.json", dict(rows=rows, device_path=dev))


if __name__ == "__main__":
    main()
