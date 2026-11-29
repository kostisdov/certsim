"""Why the main runs do not use algebraic multigrid (certsim env, with pyamg).

On the first in-range member, CG from zero on both systems with three
preconditioners: pyamg smoothed aggregation on the symmetrically diagonal-scaled
matrix (one V-cycle), one symmetric line Gauss-Seidel sweep, and the two-level
p-multigrid cycle used in correct.py. Prints the relative residual and the
relative energy-norm error against the direct solution. Writes amg_check.json.

    uv run --project ../../../.. --with pyamg python amg_check.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from systems import PMG, LineGS, Member, amg_scaled, pcg  # noqa: E402

KS = [0, 1, 2, 5, 10, 20, 50, 100, 200]


class Pre:
    def __init__(self, f):
        self.f = f

    def __matmul__(self, r):
        return self.f(r)


def main():
    d = np.load(HERE.parent / "e3c_operator" / "data" / "test_in_000.npz")
    m = Member(float(d["rho"]), float(d["L"]))
    v, psi, _ = m.direct()
    out = {}
    for name, A, b, xd, lines in (("v", m.Kff, m.bv, m.v_dofs(v), m.v_lines),
                                  ("psi", m.A, m.s_rhs(v), m.s_dofs(psi), m.s_lines)):
        En = np.sqrt(xd @ (A @ xd))
        lg = LineGS(A, lines)
        amg, t_amg = amg_scaled(A)
        pres = {"pyamg SA (scaled)": amg,
                "line SGS": Pre(lambda r: lg.sweep(np.zeros_like(r), r)),
                "two-level p-multigrid": PMG(m, "v" if name == "v" else "s", smoother=lg)}
        out[name] = {}
        for pname, M in pres.items():
            xs, tt, res, conv = pcg(A, b, np.zeros(len(b)), M, KS)
            rows = []
            for k in KS:
                e = xs[k] - xd
                rows.append(dict(k=k, residual=res.get(k), energy_err=float(np.sqrt(max(e @ (A @ e), 0.0)) / En),
                                 t=tt[k]))
            out[name][pname] = rows
            print(f"{name:4s} {pname:22s} " + "  ".join(f"k{r['k']}:{r['energy_err']:.0e}" for r in rows), flush=True)
    (HERE / "amg_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
