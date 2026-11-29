"""Stage 3: data scaling (and one capacity variant) of Stage 2's training (PyTorch env of e3b_fno).

Identical to train_tri.py (Stage 2) in network, initialisation (E3c operator.pt), head (fixed map P, exact
boundary values), loss (exact FEniCSx energy loss), optimiser (Adam, batch 2), learning rate (3e-5) and
schedule, except for the training set, which is the first N members of results/stage3/design.json
(N = 64, 128 or 256; members 0-63 = data/train_*.npz, 64-255 = data/ext_*.npz).

Step rule (fixed before any Stage 3 result): every run takes the same 4 480 optimisation steps as Stage 2
(140 epochs x 32 steps of 64 members), arranged as 140 "blocks" of 32 steps. The cosine learning-rate
schedule steps once per block (T_max = 140), and the 24 calibration members are evaluated after every
block, keeping the weights with the lowest mean calibration energy loss; so the learning rate, the number
of steps and the model-selection points are the same as Stage 2's for every N; only the data differ.
Members are drawn as a stream of random permutations of the N members (a new permutation when the
previous is used up), two per step. For N = 64 this is Stage 2's schedule (Stage 2's run is reused as
N = 64). Test members are not loaded.

Capacity variant (`--modes 96,48`): the same FNO with twice the Fourier modes in each direction. Its
spectral weights are E3c's, zero-padded to the new modes (the new modes start at zero), so the initial
network computes the same function as E3c's operator.pt (checked at start-up on one calibration member).

    uv run --project ../e3b_fno python train_stage3.py N TAG [--modes 96,48] [--blocks 140] [--max-steps K]

Writes results/stage3/weights/<TAG>_best.pt, <TAG>_last.pt and results/stage3/train_<TAG>.json.
"""

import argparse
import json
import time

import numpy as np
import torch
from neuralop.models import FNO

from stage2common import DATA, E3C, HERE, Stiffness, members
from train_tri import BATCH, DEVICE, Head, evaluate, inputs, losses, model_from

OUT = HERE / "results" / "stage3"
LR, STEPS_PER_BLOCK, BLOCKS = 3e-5, 32, 140
BASE_MODES = (48, 24)


class Member3:
    """A member's FEniCSx pair and stiffness matrices (as train_tri.Member, without the E3c reference)."""

    def __init__(self, path, K):
        d = np.load(path)
        self.tag, self.rho, self.L, self.v, self.psi = path.stem, float(d["rho"]), float(d["L"]), d["v"], d["psi"]
        self.Kv, self.Kp = K.matrix("v", self.rho, self.L), K.matrix("psi", self.rho, self.L)
        self.Ev, self.Wp = float(self.v @ (self.Kv @ self.v)), float(self.psi @ (self.Kp @ self.psi))


def train_files(n):
    base = members("train")
    assert len(base) == 64
    ext = [DATA / f"ext_{k:03d}.npz" for k in range(64, n)]
    files = (base + ext)[:n]
    design = json.loads((OUT / "design.json").read_text())["design"]
    for k, f in enumerate(files):  # the files must be the design's members, in order
        d = np.load(f)
        assert abs(float(d["rho"]) - design[k][0]) < 1e-12 and abs(float(d["L"]) - design[k][1]) < 1e-15, f
    return files


def widened_model(modes):
    """FNO with more modes, spectral weights of operator.pt zero-padded (function-preserving)."""
    model = FNO(n_modes=modes, hidden_channels=32, in_channels=5, out_channels=2, n_layers=4,
                domain_padding=0.1).to(DEVICE)
    sd0 = torch.load(E3C / "operator.pt", map_location="cpu", weights_only=False)
    sd = model.state_dict()
    new = {}
    for k, v in sd.items():
        if k == "_metadata":
            continue
        w0 = sd0[k]
        if k.endswith("weight.tensor") and "convs" in k:
            w = torch.zeros_like(v.cpu())
            n0, m0 = w0.shape[-2:]
            n1 = w.shape[-2]
            a = (n1 - n0) // 2  # the first (fft-shifted) mode axis is centred on frequency 0
            w[..., a:a + n0, :m0] = w0
            new[k] = w
        else:
            assert w0.shape == v.shape, k
            new[k] = w0
    model.load_state_dict(new, strict=False)
    after = model.state_dict()
    for k in new:  # every tensor was loaded
        assert torch.equal(after[k].cpu(), new[k].to(after[k].dtype)), k
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("tag")
    ap.add_argument("--modes", default="48,24")
    ap.add_argument("--blocks", type=int, default=BLOCKS)
    ap.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args()
    modes = tuple(int(x) for x in a.modes.split(","))
    torch.manual_seed(0)
    meta0 = json.loads((E3C / "train_meta.json").read_text())
    stats = {k: meta0[k] for k in ("lr_mu", "lr_sd", "L_mu", "L_sd", "v_sd", "psi_sd")}
    lay = dict(np.load(E3C / "layout.npz"))
    K = Stiffness()
    head = Head(stats)
    t0 = time.perf_counter()
    train = [Member3(f, K) for f in train_files(a.n)]
    calib = [Member3(f, K) for f in members("calib")]
    assert len(train) == a.n and len(calib) == 24
    X = inputs(np.array([m.rho for m in train]), np.array([m.L for m in train]), lay, stats)  # CPU; batches moved
    Xc = inputs(np.array([m.rho for m in calib]), np.array([m.L for m in calib]), lay, stats).to(DEVICE)
    print(f"setup {time.perf_counter() - t0:.0f} s, N = {a.n}, modes {modes}", flush=True)
    if modes == BASE_MODES:
        model = model_from(E3C / "operator.pt")
    else:
        model = widened_model(modes)
        ref = model_from(E3C / "operator.pt")
        ref.eval()
        model.eval()
        with torch.no_grad():
            d = float((model(Xc[:1]) - ref(Xc[:1])).abs().max())
            s = float(ref(Xc[:1]).abs().max())
        print(f"widened model vs operator.pt on calib_000: max abs diff {d:.3e} (output scale {s:.3e})", flush=True)
        assert d <= 1e-4 * s, "zero-padding is not function-preserving"
        del ref
    nparam = sum(p.numel() for p in model.parameters())
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.blocks)
    c0 = evaluate(model, Xc, calib, head)
    best = float((c0[:, 0] + c0[:, 1]).mean())
    log = [dict(block=-1, steps=0, calib_energy=best, calib_v=float(c0[:, 0].mean()), calib_psi=float(c0[:, 1].mean()),
                calib_nodal=float(c0[:, 2].mean()), calib_energy_max=float((c0[:, 0] + c0[:, 1]).max()))]
    print(f"{a.tag} start: calib energy {best:.4e} max {log[0]['calib_energy_max']:.3e}, {nparam} parameters", flush=True)
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    t0, steps, best_block, queue, seen = time.perf_counter(), 0, -1, [], 0
    for block in range(a.blocks):
        tr = []
        for _ in range(STEPS_PER_BLOCK):
            if len(queue) < BATCH:
                queue += torch.randperm(a.n).tolist()
            batch, queue = queue[:BATCH], queue[BATCH:]
            out = model(X[batch].to(DEVICE))
            total = 0.0
            for j, i in enumerate(batch):
                v, p = head(out[j])
                lv, lp, nd = losses(v, p, train[i], head)
                total = total + (lv + lp) / len(batch)
                tr.append((float(lv), float(lp), float(nd)))
            opt.zero_grad()
            total.backward()
            opt.step()
            steps += 1
            seen += len(batch)
            if a.max_steps:
                print(f"  step {steps:3d}  loss {float(total):.4e}  {time.perf_counter() - t0:.2f} s", flush=True)
                if steps >= a.max_steps:
                    return
        sched.step()
        tr = np.array(tr)
        c = evaluate(model, Xc, calib, head)
        ce = float((c[:, 0] + c[:, 1]).mean())
        row = dict(block=block, steps=steps, epochs_of_data=seen / a.n, train_energy=float((tr[:, 0] + tr[:, 1]).mean()),
                   train_v=float(tr[:, 0].mean()), train_psi=float(tr[:, 1].mean()), train_nodal=float(tr[:, 2].mean()),
                   calib_energy=ce, calib_v=float(c[:, 0].mean()), calib_psi=float(c[:, 1].mean()),
                   calib_nodal=float(c[:, 2].mean()), calib_energy_max=float((c[:, 0] + c[:, 1]).max()),
                   calib_per_member=[float(x) for x in c[:, 0] + c[:, 1]],
                   lr=opt.param_groups[0]["lr"], seconds=time.perf_counter() - t0)
        log.append(row)
        if ce < best:
            best, best_block = ce, block
            torch.save(model.state_dict(), OUT / "weights" / f"{a.tag}_best.pt")
        torch.save(model.state_dict(), OUT / "weights" / f"{a.tag}_last.pt")
        print(f"{a.tag} block {block:3d} steps {steps}  train energy {row['train_energy']:.4e} | calib energy {ce:.4e} "
              f"(v {row['calib_v']:.3e} psi {row['calib_psi']:.3e}) max {row['calib_energy_max']:.3e} "
              f"nodal {row['calib_nodal']:.3e}  {row['seconds']:.0f} s", flush=True)
        meta = dict(n_train=a.n, modes=list(modes), n_parameters=nparam, lr=LR, batch=BATCH, device=DEVICE,
                    blocks=a.blocks, steps_per_block=STEPS_PER_BLOCK, blocks_done=block + 1,
                    start="e3c operator.pt (nodal loss)" + ("" if modes == BASE_MODES else ", spectral weights zero-padded"),
                    best_block=best_block, best_calib_energy=best, train_seconds=time.perf_counter() - t0, log=log)
        (OUT / f"train_{a.tag}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
