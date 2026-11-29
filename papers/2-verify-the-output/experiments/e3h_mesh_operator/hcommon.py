"""Shared certsim-side pieces of E3h: the triangle meshes, the two transfer maps, admissibility,
the rigorous transfer-route certificate and the float64 triangle evaluator.

Maps (all member-independent: the piecewise-affine z-map of each member is affine on every
triangle and on every certificate cell, so local coordinates do not change with L):
  T_v, T_psi: triangle dofs -> active nodes of the e3c certificate grid (exact evaluation of the
              cubic triangle field at the tensor nodes; v nodes in (r, z), psi nodes in (s, z)).
  P_v, P_psi: nodes of the e3c index grid (latent grid of the FNO) -> triangle dofs, by bilinear
              interpolation on the node lattice, in (r, z) for v and in (s, z) for psi.
"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import p3

HERE = Path(__file__).resolve().parent
E3C = HERE.parent / "e3c_operator"
sys.path.insert(0, str(E3C))
from certify_operator import admissible  # noqa: E402
from common import DEGREE, grid_for, masks_for, spec_for  # noqa: E402

from certsim.fastcheck import fast_check  # noqa: E402
from certsim.solver import Certificate  # noqa: E402

VOLT = 1.0
SHAPE = (997, 508)


def nodes(g, p=DEGREE):
    return np.append((g[:-1, None] + np.outer(np.diff(g), np.arange(p) / p)).ravel(), g[-1])


class Mesh:
    def __init__(self):
        m = np.load(HERE / "mesh.npz")
        for k in m.files:
            setattr(self, k, m[k])
        self.nv, self.np_ = len(self.dofxy_v), len(self.dofxy_p)
        # cells in the tissue (z < 0) by their centroid; the interface z = 0 is a mesh line
        self.tissue_v = self.vert_v[self.cells_v, 1].mean(1) < 0
        self.tissue_p = self.vert_p[self.cells_p, 1].mean(1) < 0
        self.free_v = np.ones(self.nv, bool)
        self.free_v[self.el_v] = self.free_v[self.gr_v] = False
        self.free_p = np.ones(self.np_, bool)
        self.free_p[self.axis_p] = self.free_p[self.shaft_p] = False
        self._T = self._P = None

    # geometry of a member: vertex z mapped as common.grid_for maps grid lines
    @staticmethod
    def zmap(z0, L):
        L0, ztop = 3.0e-3, 50e-3
        z = z0.copy()
        lower = (z0 > 0) & (z0 < L0)
        upper = (z0 > L0) & (z0 < ztop)
        z[lower] = z0[lower] * (L / L0)
        z[upper] = L + (z0[upper] - L0) * (ztop - L) / (ztop - L0)
        z[z0 == L0] = L
        return z

    def verts(self, L):
        vv, vp = self.vert_v.copy(), self.vert_p.copy()
        vv[:, 1] = self.zmap(vv[:, 1], L)
        vp[:, 1] = self.zmap(vp[:, 1], L)
        return vv[self.cells_v], vp[self.cells_p]

    def sigma(self, rho):
        return np.where(self.tissue_v, 0.25, 0.25 * rho), np.where(self.tissue_p, 0.25, 0.25 * rho)

    # --- maps ---
    def T(self):
        if self._T is None:
            cache = HERE / "cache" / "maps_T.npz"
            if cache.exists():
                d = np.load(cache)
                self._T = [sp.csr_matrix((d[f"{n}_data"], d[f"{n}_indices"], d[f"{n}_indptr"]), shape=tuple(d[f"{n}_shape"]))
                           for n in ("v", "psi")]
                self.T_worst = d["worst"]
            else:
                loc = np.load(HERE / "locate.npz")
                flat = np.ravel_multi_index((loc["jj"], loc["ii"]), SHAPE)
                mats, worst = [], []
                for name, vert, cells, dofs, n in (("v", self.vert_v, self.cells_v, self.dofs_v, self.nv),
                                                   ("psi", self.vert_p, self.cells_p, self.dofs_p, self.np_)):
                    cl, _ = p3.locate_refine(vert, cells, loc[f"pts_{name}"], loc[f"cells_{name}"])
                    rows, cols, vals, w = p3.eval_matrix(vert[cells], dofs, cl, loc[f"pts_{name}"])
                    mats.append(sp.csr_matrix((vals, (flat[rows], cols)), shape=(SHAPE[0] * SHAPE[1], n)))
                    worst.append(w)
                self._T, self.T_worst = mats, np.array(worst)
                cache.parent.mkdir(exist_ok=True)
                np.savez(cache, worst=self.T_worst, **{f"{n}_{a}": getattr(M, a) for n, M in zip(("v", "psi"), mats)
                                                       for a in ("data", "indices", "indptr")},
                         v_shape=mats[0].shape, psi_shape=mats[1].shape)
        return self._T

    def to_tensor(self, v_dofs, psi_dofs, rho, L):
        """Transfer route: evaluate both triangle fields at the certificate nodes of member (rho, L),
        then impose the boundary values exactly (as e3c's admissible)."""
        Tv, Tp = self.T()
        v = (Tv @ v_dofs).reshape(SHAPE)
        psi = (Tp @ psi_dofs).reshape(SHAPE)
        return admissible(spec_for(rho, L), v, psi, masks_for(L))

    def P(self):
        if self._P is None:
            r_lines, z_lines = grid_for(3.0e-3)
            rn, zn, sn = nodes(r_lines), nodes(z_lines), nodes(r_lines**2)
            self._P = [bilinear(rn, zn, self.dofxy_v), bilinear(sn, zn, self.dofxy_p)]
        return self._P

    def admissible_tri(self, v, psi, psi_shaft=None):
        v, psi = v.astype(float).copy(), psi.astype(float).copy()
        v[self.el_v] = VOLT
        v[self.gr_v] = 0.0
        psi[self.axis_p] = 0.0
        psi[self.shaft_p] = float(np.mean(psi[self.shaft_p])) if psi_shaft is None else psi_shaft
        return v, psi

    # --- float64 evaluator (not rigorous) ---
    def evaluate(self, v, psi, rho, L, n=10, depth=6):
        cv, cp = self.verts(L)
        sv, sp_ = self.sigma(rho)
        E_v, _ = p3.energy_v(cv, self.dofs_v, sv, v)
        W_F, _ = p3.energy_psi(cp, self.dofs_p, 1 / sp_, psi, n=n, depth=depth)
        c = float(psi[self.shaft_p][0])
        return bounds(E_v, W_F, 2 * np.pi * c)


def bounds(E_v, W_F, Phi, V=VOLT):
    """The checker's conductance bounds from the three numbers (float64), using
    <sigma grad v, F> = V Phi for admissible fields."""
    eta2 = E_v + W_F - 2 * V * Phi
    eta = np.sqrt(max(eta2, 0.0))
    cn = np.sqrt((E_v + W_F + 2 * V * Phi) / 4)
    G_lo = max(Phi**2 / W_F, max(cn - eta / 2, 0) ** 2 / V**2)
    G_hi = min(E_v / V**2, (cn + eta / 2) ** 2 / V**2)
    Z = (1 / G_hi, 1 / G_lo if G_lo > 0 else np.inf)
    return dict(E_v=E_v, W_F=W_F, Phi=Phi, eta2=eta2, eta=eta, Z=Z, rel_width=(Z[1] - Z[0]) / (0.5 * (Z[0] + Z[1])))


def bilinear(xn, yn, pts):
    """Sparse bilinear interpolation from the lattice xn x yn (array index [y, x]) to points."""
    nx = len(xn)
    i = np.clip(np.searchsorted(xn, pts[:, 0], side="right") - 1, 0, nx - 2)
    j = np.clip(np.searchsorted(yn, pts[:, 1], side="right") - 1, 0, len(yn) - 2)
    tx = (pts[:, 0] - xn[i]) / (xn[i + 1] - xn[i])
    ty = (pts[:, 1] - yn[j]) / (yn[j + 1] - yn[j])
    assert tx.min() > -1e-9 and tx.max() < 1 + 1e-9 and ty.min() > -1e-9 and ty.max() < 1 + 1e-9
    tx, ty = np.clip(tx, 0, 1), np.clip(ty, 0, 1)
    rows = np.repeat(np.arange(len(pts)), 4)
    cols = np.stack([j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1], 1).ravel()
    vals = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1).ravel()
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(pts), len(yn) * nx))


def certify(rho, L, v, psi):
    """Rigorous: the vectorized checker (ball arithmetic) on tensor fields."""
    r, z = grid_for(L)
    empty = np.zeros((0, *v.shape))
    rep = fast_check(spec_for(rho, L), Certificate(r, z, v, psi, empty, empty, DEGREE, {}))
    Z = rep.impedance
    return dict(Z=(Z.lo, Z.hi), rel_width=(Z.hi - Z.lo) / Z.mid, eta=rep.eta.hi)
