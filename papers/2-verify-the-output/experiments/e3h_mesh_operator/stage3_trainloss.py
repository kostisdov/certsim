"""Stage 3 diagnostic: energy loss of each final model on all 256 design members (PyTorch env).

For a model trained on the first N members, members 0..N-1 are its training set and N..255 are unseen
members from the same box (for N = 256 none). The gap between the two (and the calibration loss) says
whether the model is data-limited (train loss well below held-out loss) or not. No test member is used.

    uv run --project ../e3b_fno python stage3_trainloss.py NAME=WEIGHTS[:M1,M2]:N ...
Writes results/stage3/trainloss_<NAME>.json.
"""

import json
import sys

import numpy as np
import torch

from evaluate_stage3 import load_model
from stage2common import E3C, HERE, Stiffness, write_json
from train_stage3 import Member3, train_files
from train_tri import DEVICE, Head, evaluate, inputs


def main(specs):
    meta0 = json.loads((E3C / "train_meta.json").read_text())
    stats = {k: meta0[k] for k in ("lr_mu", "lr_sd", "L_mu", "L_sd", "v_sd", "psi_sd")}
    lay = dict(np.load(E3C / "layout.npz"))
    K, head = Stiffness(), Head(stats)
    mems = [Member3(f, K) for f in train_files(256)]
    X = inputs(np.array([m.rho for m in mems]), np.array([m.L for m in mems]), lay, stats)
    for spec in specs:
        name, w, *rest = spec.split("=")[0:1] + spec.split("=")[1].split(":")
        n = int(rest[-1])
        modes = tuple(int(x) for x in rest[0].split(",")) if len(rest) == 2 else (48, 24)
        model = load_model(HERE / w, modes)
        rows = []
        for k in range(0, 256, 32):
            rows.append(evaluate(model, X[k:k + 32].to(DEVICE), mems[k:k + 32], head))
        e = np.concatenate(rows)
        tot = e[:, 0] + e[:, 1]
        res = dict(name=name, weights=w, modes=list(modes), n_train=n, seen_mean=float(tot[:n].mean()),
                   seen_max=float(tot[:n].max()), unseen_mean=float(tot[n:].mean()) if n < 256 else None,
                   unseen_max=float(tot[n:].max()) if n < 256 else None,
                   first64_mean=float(tot[:64].mean()), per_member=[float(x) for x in tot])
        write_json(HERE / "results" / "stage3" / f"trainloss_{name}.json", res)
        print(name, {k: v for k, v in res.items() if k != "per_member"}, flush=True)
        del model
        torch.mps.empty_cache() if DEVICE == "mps" else None


if __name__ == "__main__":
    main(sys.argv[1:])
