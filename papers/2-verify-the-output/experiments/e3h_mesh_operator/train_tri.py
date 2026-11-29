"""Stage 2: train the E3c FNO through the fixed map P onto the triangle P3 dofs (PyTorch env of e3b_fno).

Network = E3c's FNO on its latent index grid (inputs and standardization as train_operator.py,
starting from operator.pt, nodal loss) -> output scaled to physical units -> moved to the CPU
(two steps: .cpu() then .double(), see ../e3f_smooth_layer) -> P_v, P_psi (fixed sparse, float64)
-> exact boundary values (v = 1 on the electrode, 0 on the ground; psi = 0 on the axis and the mean
of its shaft values on the shaft) -> loss, float64 on the CPU:
  energy: e_v^T K_v e_v / E_v* + e_psi^T K_psi e_psi / W_F*  (FEniCSx P3 stiffness of the member;
          equals eta^2 minus the FEniCSx pair's own, relative; see stage2common.py)
  nodal:  mean squared error over the free triangle dofs, standardized by E3c's v_sd, psi_sd.
Training: the 64 training members only; Adam, cosine schedule, batch 2. After every epoch the
mean energy loss on the 24 calibration members is computed and the weights with the lowest value
are kept (early stopping); test members are never touched.

    uv run --project ../e3b_fno python train_tri.py MODE EPOCHS LR [tag] [max_steps] [init]

Writes results/stage2/weights/<tag>_best.pt, <tag>_last.pt and results/stage2/train_<tag>.json.
"""

import json
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from neuralop.models import FNO

from stage2common import E3C, HERE, Stiffness, load_member, load_P, members

sys.path.insert(0, str(E3C))
from train_operator import BATCH, DEVICE, inputs  # noqa: E402

torch.manual_seed(0)
OUT = HERE / "results" / "stage2"


def model_from(path):
    model = FNO(n_modes=(48, 24), hidden_channels=32, in_channels=5, out_channels=2, n_layers=4,
                domain_padding=0.1).to(DEVICE)
    # weights written by our own training scripts, so a full load is safe
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
    return model


class SparseApply(torch.autograd.Function):
    """y = M x for a fixed scipy CSR matrix, float64 on the CPU; x: (n,)."""

    @staticmethod
    def forward(ctx, x, M, MT):
        ctx.MT = MT
        return torch.from_numpy(M @ x.detach().numpy())

    @staticmethod
    def backward(ctx, g):
        return torch.from_numpy(ctx.MT @ g.numpy()), None, None


class Quad(torch.autograd.Function):
    """(x - x*)^T K (x - x*) / norm for a fixed symmetric scipy matrix K."""

    @staticmethod
    def forward(ctx, x, xstar, K, norm):
        e = x.detach().numpy() - xstar
        Ke = K @ e
        ctx.save_for_backward(torch.from_numpy(2 * Ke / norm))
        return torch.tensor(float(e @ Ke) / norm, dtype=torch.float64)

    @staticmethod
    def backward(ctx, g):
        (grad,) = ctx.saved_tensors
        return g * grad, None, None, None


class Head:
    """Network output (2, 997, 508), standardized, on the device -> admissible triangle dofs (float64, CPU)."""

    def __init__(self, stats):
        self.Pv, self.Pp, self.bc = load_P()
        self.PvT, self.PpT = self.Pv.T.tocsr(), self.Pp.T.tocsr()
        self.n = self.Pv.shape[0]
        self.sd = (stats["v_sd"], stats["psi_sd"])
        fixed = np.zeros(self.n, bool)
        fixed[self.bc["el_v"]] = fixed[self.bc["gr_v"]] = True
        self.v_keep = torch.from_numpy(~fixed).double()
        self.v_val = torch.zeros(self.n, dtype=torch.float64)
        self.v_val[self.bc["el_v"]] = 1.0
        fp = np.zeros(self.n, bool)
        fp[self.bc["axis_p"]] = fp[self.bc["shaft_p"]] = True
        self.p_keep = torch.from_numpy(~fp).double()
        self.shaft = torch.from_numpy(self.bc["shaft_p"])
        sh = np.zeros(self.n)
        sh[self.bc["shaft_p"]] = 1.0
        self.shaft_ind = torch.from_numpy(sh)
        self.free_v, self.free_p = ~fixed, ~fp

    def __call__(self, out):
        """out: (2, H, W) on the device (one member)."""
        o = out.cpu().double()  # two steps: a combined .to("cpu", float64) from MPS was wrong in E3f
        v = SparseApply.apply(o[0].reshape(-1) * self.sd[0], self.Pv, self.PvT)
        p = SparseApply.apply(o[1].reshape(-1) * self.sd[1], self.Pp, self.PpT)
        v = v * self.v_keep + self.v_val
        p = p * self.p_keep + p[self.shaft].mean() * self.shaft_ind
        return v, p


class Member:
    def __init__(self, path, K):
        m = load_member(path)
        self.__dict__.update(m)
        self.Kv, self.Kp = K.matrix("v", m["rho"], m["L"]), K.matrix("psi", m["rho"], m["L"])
        self.Ev, self.Wp = float(m["v"] @ (self.Kv @ m["v"])), float(m["psi"] @ (self.Kp @ m["psi"]))


def losses(v, p, m, head):
    lv = Quad.apply(v, m.v, m.Kv, m.Ev)
    lp = Quad.apply(p, m.psi, m.Kp, m.Wp)
    dv = (v - torch.from_numpy(m.v))[torch.from_numpy(head.free_v)] / head.sd[0]
    dp = (p - torch.from_numpy(m.psi))[torch.from_numpy(head.free_p)] / head.sd[1]
    nodal = 0.5 * ((dv**2).mean() + (dp**2).mean())
    return lv, lp, nodal


def evaluate(model, X, mems, head):
    model.eval()
    rows = []
    with torch.no_grad():
        for k, m in enumerate(mems):
            v, p = head(model(X[k:k + 1])[0])
            lv, lp, nd = losses(v, p, m, head)
            rows.append((float(lv), float(lp), float(nd)))
    model.train()
    return np.array(rows)


def main(mode, epochs, lr, tag=None, max_steps=None, init=None):
    tag = tag or f"{mode}_{lr:g}"
    meta0 = json.loads((E3C / "train_meta.json").read_text())
    stats = {k: meta0[k] for k in ("lr_mu", "lr_sd", "L_mu", "L_sd", "v_sd", "psi_sd")}
    lay = dict(np.load(E3C / "layout.npz"))
    K = Stiffness()
    head = Head(stats)
    t0 = time.perf_counter()
    train = [Member(f, K) for f in members("train")]
    calib = [Member(f, K) for f in members("calib")]
    assert len(train) == 64 and len(calib) == 24
    X = inputs(np.array([m.rho for m in train]), np.array([m.L for m in train]), lay, stats).to(DEVICE)
    Xc = inputs(np.array([m.rho for m in calib]), np.array([m.L for m in calib]), lay, stats).to(DEVICE)
    print(f"setup {time.perf_counter() - t0:.0f} s", flush=True)
    model = model_from(init or E3C / "operator.pt")
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    c0 = evaluate(model, Xc, calib, head)
    best = float((c0[:, 0] + c0[:, 1]).mean())
    log = [dict(epoch=-1, calib_energy=best, calib_v=float(c0[:, 0].mean()), calib_psi=float(c0[:, 1].mean()),
                calib_nodal=float(c0[:, 2].mean()), calib_energy_max=float((c0[:, 0] + c0[:, 1]).max()))]
    print(f"{tag} start: calib energy {best:.4e} (v {c0[:, 0].mean():.3e} psi {c0[:, 1].mean():.3e}) "
          f"max {log[0]['calib_energy_max']:.3e} nodal {c0[:, 2].mean():.3e}", flush=True)
    OUT.joinpath("weights").mkdir(parents=True, exist_ok=True)
    t0, steps, best_epoch = time.perf_counter(), 0, -1
    for epoch in range(epochs):
        perm = torch.randperm(len(train)).tolist()
        tr = []
        for b0 in range(0, len(train), BATCH):
            batch = perm[b0:b0 + BATCH]
            out = model(X[batch])
            total = 0.0
            for j, i in enumerate(batch):
                v, p = head(out[j])
                lv, lp, nd = losses(v, p, train[i], head)
                L_ = (lv + lp) if mode == "energy" else nd
                total = total + L_ / len(batch)
                tr.append((float(lv), float(lp), float(nd)))
            opt.zero_grad()
            total.backward()
            opt.step()
            steps += 1
            if max_steps:
                print(f"  step {steps:3d}  loss {float(total):.4e}  {time.perf_counter() - t0:.1f} s", flush=True)
                if steps >= max_steps:
                    break
        sched.step()
        tr = np.array(tr)
        if max_steps and steps >= max_steps:
            break
        c = evaluate(model, Xc, calib, head)
        ce = float((c[:, 0] + c[:, 1]).mean())
        row = dict(epoch=epoch, train_energy=float((tr[:, 0] + tr[:, 1]).mean()), train_v=float(tr[:, 0].mean()),
                   train_psi=float(tr[:, 1].mean()), train_nodal=float(tr[:, 2].mean()), calib_energy=ce,
                   calib_v=float(c[:, 0].mean()), calib_psi=float(c[:, 1].mean()), calib_nodal=float(c[:, 2].mean()),
                   calib_energy_max=float((c[:, 0] + c[:, 1]).max()), lr=opt.param_groups[0]["lr"],
                   seconds=time.perf_counter() - t0)
        log.append(row)
        if ce < best:
            best, best_epoch = ce, epoch
            torch.save(model.state_dict(), OUT / "weights" / f"{tag}_best.pt")
        torch.save(model.state_dict(), OUT / "weights" / f"{tag}_last.pt")
        print(f"{tag} epoch {epoch:3d}  train energy {row['train_energy']:.4e} (v {row['train_v']:.3e} psi "
              f"{row['train_psi']:.3e}) nodal {row['train_nodal']:.3e} | calib energy {ce:.4e} max "
              f"{row['calib_energy_max']:.3e} nodal {row['calib_nodal']:.3e}  {row['seconds']:.0f} s", flush=True)
        meta = dict(mode=mode, epochs=epochs, epochs_done=epoch + 1, lr=lr, batch=BATCH, device=DEVICE,
                    start=str(init or "e3c operator.pt (nodal loss)"), best_epoch=best_epoch, best_calib_energy=best,
                    train_seconds=time.perf_counter() - t0, log=log)
        (OUT / f"train_{tag}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), float(a[2]), a[3] if len(a) > 3 and a[3] != "-" else None,
         int(a[4]) if len(a) > 4 and a[4] != "0" else None, a[5] if len(a) > 5 else None)
