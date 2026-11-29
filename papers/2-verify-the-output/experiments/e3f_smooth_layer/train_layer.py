"""Fine-tune the E3c operator through the fixed smoothing layer (combined env).

Network = FNO of E3c (starts from operator.pt, trained with the nodal loss) ->
boundary values and shaft value imposed (to_dofs) -> k symmetric line Gauss-Seidel
sweeps on the potential, then k on the stream function (layer.SmoothLayer, not
trainable) -> exact energy loss against the member's exact discrete solution
(layer.EnergyLoss). The FNO runs on the GPU (MPS) in float32, the layer and loss on
the CPU in float64. Same 64 training members as E3c; batch 2; Adam with a cosine
schedule. No validation or test data is used during training; the final weights
are kept.

    uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python train_layer.py K EPOCHS LR [max_steps]

Writes results/weights/operator_k<K>.pt and train_k<K>.json (log and meta) after every epoch.
"""

import json
import sys
import time

import numpy as np
import torch
from neuralop.models import FNO

from layer import HERE, EnergyLoss, SmoothLayer, Structure, System, index_tensors, to_dofs

E3C = HERE.parent / "e3c_operator"
sys.path.insert(0, str(E3C))
from train_operator import BATCH, DEVICE, inputs, load  # noqa: E402

torch.manual_seed(0)


def model_from(path):
    model = FNO(n_modes=(48, 24), hidden_channels=32, in_channels=5, out_channels=2, n_layers=4,
                domain_padding=0.1).to(DEVICE)
    # weights written by our own training scripts, so a full load is safe
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
    return model


def main(k, epochs, lr, max_steps=None):
    lay = dict(np.load(E3C / "layout.npz"))
    meta0 = json.loads((E3C / "train_meta.json").read_text())
    stats = {key: meta0[key] for key in ("lr_mu", "lr_sd", "L_mu", "L_sd", "v_sd", "psi_sd")}
    files, rho, L, _ = load("train", lay)
    tags = [f.stem for f in files]
    X = inputs(rho, L, lay, stats).to(DEVICE)
    model = model_from(E3C / "operator.pt")
    model.train()
    st = Structure()
    idx = index_tensors(st)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    log, t0, steps = [], time.perf_counter(), 0
    tim = {"net": 0.0, "load_setup": 0.0, "layer_loss_fwd": 0.0, "backward": 0.0}
    for epoch in range(epochs):
        perm = torch.randperm(len(X)).tolist()
        losses, parts = [], []
        for b0 in range(0, len(X), BATCH):
            batch = perm[b0:b0 + BATCH]
            t1 = time.perf_counter()
            systems = [System.from_cache(st, tags[i]) for i in batch]
            t2 = time.perf_counter()
            out = model(X[batch])
            t3 = time.perf_counter()
            total = 0.0
            for j, i in enumerate(batch):
                x0, s0 = to_dofs(st, out[j, 0] * stats["v_sd"], out[j, 1] * stats["psi_sd"], idx)
                xk, sk = SmoothLayer.apply(x0, s0, systems[j], k)
                Lj = EnergyLoss.apply(xk, sk, systems[j])
                total = total + Lj / len(batch)
                losses.append(float(Lj.detach()))
            t4 = time.perf_counter()
            opt.zero_grad()
            total.backward()
            opt.step()
            if DEVICE == "mps":
                torch.mps.synchronize()
            t5 = time.perf_counter()
            tim["load_setup"] += t2 - t1
            tim["net"] += t3 - t2
            tim["layer_loss_fwd"] += t4 - t3
            tim["backward"] += t5 - t4
            steps += 1
            if max_steps:  # pilot: per-step losses
                print(f"  step {steps:3d}  loss {float(total):.3e}", flush=True)
            if max_steps and steps >= max_steps:
                break
        sched.step()
        Ls = np.array(losses)
        row = dict(epoch=epoch, mean=float(Ls.mean()), median=float(np.median(Ls)), max=float(Ls.max()),
                   seconds=time.perf_counter() - t0, lr=opt.param_groups[0]["lr"])
        log.append(row)
        print(f"k {k} epoch {epoch:3d}  loss mean {row['mean']:.3e}  median {row['median']:.3e}  max {row['max']:.3e}  "
              f"{row['seconds']:.0f} s  " + " ".join(f"{a} {b / steps:.2f}" for a, b in tim.items()), flush=True)
        if max_steps and steps >= max_steps:
            break
        if not max_steps:  # checkpoint after every epoch (the last one is the result)
            (HERE / "results" / "weights").mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), HERE / "results" / "weights" / f"operator_k{k}.pt")
            meta = dict(k=k, epochs=epochs, epochs_done=epoch + 1, lr=lr, batch=BATCH,
                        start="e3c operator.pt (nodal loss)", device=DEVICE, train_seconds=time.perf_counter() - t0,
                        per_step_seconds={a: b / steps for a, b in tim.items()}, log=log)
            (HERE / f"train_k{k}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), float(a[2]), int(a[3]) if len(a) > 3 else None)
