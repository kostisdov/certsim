"""Stage 2 pieces that need only numpy / scipy (used in the PyTorch environment and the certsim one).

Stiffness matrices of a member (rho, L), from the band pieces of fem.py stiffness (reference
geometry): on band b the z-map is z = a_b z0 + c_b, so int f_r g_r dz = a_b int f_r g_r dz0 and
int f_z g_z dz = (1 / a_b) int f_z0 g_z0 dz0. With sigma = 0.25 in the tissue (z < 0) and
0.25 rho in the blood,
    K_v   = sum_b sigma_b   (a_b K_v,r^b   + K_v,z^b / a_b)      (2 pi int sigma grad v . grad w r)
    K_psi = sum_b sigma_b^-1 (a_b K_psi,r^b + K_psi,z^b / a_b)    (pi int (4 psi_s q_s + psi_z q_z / s) / sigma)
with a_t = 1, a_l = L / L0, a_u = (ztop - L) / (ztop - L0). For admissible fields (exact boundary
values; psi's shaft value free) and the FEniCSx Galerkin pair (v*, psi*), whose shaft value is the
optimal one, E_v(v) - E_v(v*) = e_v^T K_v e_v and (W_F - 2 V Phi)(psi) - (W_F - 2 V Phi)(psi*) =
e_psi^T K_psi e_psi (Galerkin orthogonality, FEniCSx's quadrature for the 1/s term), so the energy
loss is eta^2 minus the FEniCSx pair's own (about 1e-15 relative).
"""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
E3C = HERE.parent / "e3c_operator"
DATA = HERE / "data"
L0, ZTOP, SIG_T, VOLT = 3.0e-3, 50e-3, 0.25, 1.0
SHAPE = (997, 508)


def _csr(d, key):
    M = sp.csr_matrix((d[f"{key}_data"], d[f"{key}_indices"], d[f"{key}_indptr"]), shape=tuple(d[f"{key}_shape"]))
    M.eliminate_zeros()
    return M


class Stiffness:
    def __init__(self):
        d = np.load(HERE / "cache" / "K.npz")
        self.pieces = {f: {f"{dr}{b}": _csr(d, f"{f}_{dr}{b}") for dr in "rz" for b in "tlu"} for f in ("v", "psi")}

    @staticmethod
    def coeffs(rho, L):
        a = {"t": 1.0, "l": L / L0, "u": (ZTOP - L) / (ZTOP - L0)}
        sig = {"t": SIG_T, "l": SIG_T * rho, "u": SIG_T * rho}
        out = {}
        for f in ("v", "psi"):
            c = {}
            for b in "tlu":
                s = sig[b] if f == "v" else 1.0 / sig[b]
                c[f"r{b}"], c[f"z{b}"] = s * a[b], s / a[b]
            out[f] = c
        return out

    def matrix(self, field, rho, L):
        c = self.coeffs(rho, L)[field]
        return sum(c[k] * M for k, M in self.pieces[field].items()).tocsr()


def load_P():
    d = np.load(HERE / "cache" / "maps_P.npz")
    Pv = sp.csr_matrix((d["v_data"], d["v_indices"], d["v_indptr"]), shape=tuple(d["v_shape"]))
    Pp = sp.csr_matrix((d["psi_data"], d["psi_indices"], d["psi_indptr"]), shape=tuple(d["psi_shape"]))
    bc = {k: d[k].astype(np.int64) for k in ("el_v", "gr_v", "axis_p", "shaft_p")}
    return Pv, Pp, bc


def members(name):
    return sorted(DATA.glob(f"{name}_*.npz"))


def load_member(path):
    d = np.load(path)
    ref = np.load(E3C / "data" / path.name)
    return dict(tag=path.stem, rho=float(d["rho"]), L=float(d["L"]), v=d["v"], psi=d["psi"],
                G=float(d["conductance"]), G_dual=float(d["dual_conductance"]), psi_shaft=float(d["psi_shaft"]),
                fem_s=float(d["primal_s"]) + float(d["dual_s"]), primal_s=float(d["primal_s"]),
                dual_s=float(d["dual_s"]), Z_true=0.5 * (float(ref["Z_lo"]) + float(ref["Z_hi"])))


def admissible_np(v, psi, bc):
    v, psi = v.astype(float).copy(), psi.astype(float).copy()
    v[bc["el_v"]] = VOLT
    v[bc["gr_v"]] = 0.0
    psi[bc["axis_p"]] = 0.0
    psi[bc["shaft_p"]] = float(np.mean(psi[bc["shaft_p"]]))
    return v, psi


def energy_loss_np(v, psi, mem, Kv, Kp):
    """Relative energy errors (e_v^T K_v e_v / E_v*, e_psi^T K_psi e_psi / W_F*), float64."""
    ev, ep = v - mem["v"], psi - mem["psi"]
    Ev, Wp = mem["v"] @ (Kv @ mem["v"]), mem["psi"] @ (Kp @ mem["psi"])
    return float(ev @ (Kv @ ev) / Ev), float(ep @ (Kp @ ep) / Wp)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
