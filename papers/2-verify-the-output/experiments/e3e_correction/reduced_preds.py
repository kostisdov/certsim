"""Regenerate the reduced-order surrogate's predictions for the E3c test members (certsim env).

Same construction as ../e3c_operator/reduced_basis.py (12 POD modes per field,
2-32-32-24 tanh network, seed 0, 20 000 Adam steps), which is deterministic, so
the predictions are those certified there. Writes reduced_predictions.npz with
arrays test_in and test_out of shape (members, 2, 997, 508) in float64.

    uv run --project ../../../.. python reduced_preds.py
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E3C = HERE.parent / "e3c_operator"
sys.path.insert(0, str(E3C))
import reduced_basis as rb  # noqa: E402
from common import L0, grid_for, spec_for  # noqa: E402


def main():
    r0, z0 = grid_for(L0)
    lay = rb.Layout(spec_for(2.8, L0), r0, z0)
    train = rb.load("train", lay)
    V = np.array([t["v"] for t in train])
    P = np.array([t["p"] for t in train])

    def pod(X):
        mean = X.mean(0)
        _, sv, Vt = np.linalg.svd(X - mean, full_matrices=False)
        return mean, Vt[:rb.MODES], (X - mean) @ Vt[:rb.MODES].T

    v_mean, v_basis, v_coef = pod(V)
    p_mean, p_basis, p_coef = pod(P)
    targets = np.hstack([v_coef, p_coef])
    mu, sd = targets.mean(0), targets.std(0) + 1e-30
    x = np.array([[np.log(t["rho"]), t["L"]] for t in train])
    xm, xs = x.mean(0), x.std(0)
    net = rb.MLP(2, targets.shape[1], width=32)
    net.fit((x - xm) / xs, (targets - mu) / sd)
    out = {}
    for name in ("test_in", "test_out"):
        preds, files = [], []
        for f in sorted((E3C / "data").glob(f"{name}_*.npz")):
            d = np.load(f)
            rho, L = float(d["rho"]), float(d["L"])
            y = net.forward(((np.array([[np.log(rho), L]]) - xm) / xs))[0][0] * sd + mu
            r, z = grid_for(L)
            cert = lay.certificate(r, z, v_mean + y[:rb.MODES] @ v_basis, p_mean + y[rb.MODES:] @ p_basis)
            preds.append(np.stack([cert.v, cert.psi]))
            files.append(f.name)
        out[name] = np.array(preds)
        out[name + "_files"] = np.array(files)
    np.savez(HERE / "reduced_predictions.npz", **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
