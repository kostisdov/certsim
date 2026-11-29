"""The solver's two linear systems for one E3c member, and iterative methods on them.

The matrices are assembled exactly as in certsim.solver.solve (same _Elements,
same _stream_system): the potential system K_ff v_f = -K_fD v_D on the free nodes
(electrode and ground values imposed), and the stream-function system
(P^T M P) s = P^T C v, whose unknowns are the free nodal values of psi plus one
shared value on the shaft (psi is zero on the axis).

Iterative methods, each returning the iterates at requested iteration counts:
- LineGS: symmetric multicolour line Gauss-Seidel, alternating lines along z
  (constant r) and along r (constant z). Degree-3 node lines couple only to
  lines at most 3 apart, so lines with the same index mod 4 are independent and
  each colour is one block-diagonal solve. One iteration = one symmetric sweep
  in both directions (16 colour solves, plus the shaft value of psi);
- pcg: conjugate gradients with any symmetric preconditioner, here
  PMG, a two-level p-multigrid cycle (line sweep, exact coarse correction on the
  degree-1 space of the same grid, line sweep), or amg_scaled, pyamg smoothed
  aggregation (used only in amg_check.py: it stalls on the potential and
  diverges on the stream function).
"""

import time

import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from certsim.solver import _Elements
from certsim.spec import node_masks

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e3c_operator"))
from common import DEGREE, grid_for, spec_for  # noqa: E402


class Member:
    def __init__(self, rho, L):
        t0 = time.perf_counter()
        self.spec = spec = spec_for(rho, L)
        self.r, self.z = r, z = grid_for(L)
        p = DEGREE
        self.shape = shape = (p * (len(z) - 1) + 1, p * (len(r) - 1) + 1)
        n = shape[0] * shape[1]
        self.m2d = node_masks(spec, r, z, p)
        masks = {k: m.ravel() for k, m in self.m2d.items()}
        el = _Elements(spec, r, z, p)
        K = el.assemble(el.local(el.Gr, el.Gr, el.Gz, el.Gz, el.sigma), n)
        dirichlet = masks["electrode"] | masks["ring"] | masks["ground"]
        self.free = free = np.nonzero(masks["active"] & ~dirichlet)[0]
        vD = np.zeros(n)
        vD[masks["electrode"]] = spec.tip_voltage
        vD[masks["ring"]] = spec.ring_voltage
        self.vD = vD
        Kc = K.tocsr()
        self.Kff = Kc[free][:, free].tocsr()
        self.bv = -(Kc[free] @ vD)
        self.K = Kc
        # stream function system (shares the solver's code, which also factorizes;
        # the factorization time is measured separately below)
        zero = masks["axis"]
        shaft = np.nonzero(masks["shaft"] & ~zero)[0]
        fixed = zero | masks["shaft"]
        self.own = own = np.nonzero(masks["active"] & ~fixed)[0]
        rows = np.concatenate([own, shaft])
        cols = np.concatenate([np.arange(len(own)), np.full(len(shaft), len(own))])
        n_dof = len(own) + 1
        self.P = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n_dof)).tocsc()
        M = el.assemble(el.local(el.Fr, el.Fr, el.Fz, el.Fz, 1 / el.sigma), n)
        self.C = el.assemble(el.local(el.Fr, el.Gr, el.Fz, el.Gz, np.ones_like(el.sigma)), n).tocsr()
        self.A = (self.P.T @ M @ self.P).tocsr()
        self.n = n
        self.assemble_s = time.perf_counter() - t0
        # line ids of every unknown: (row j, column i) on the node grid
        jj, ii = np.divmod(np.arange(n), shape[1])
        self.v_lines = (jj[free], ii[free])
        self.s_lines = (np.concatenate([jj[own], [-1]]), np.concatenate([ii[own], [-1]]))

    # --- conversions --------------------------------------------------------
    def v_full(self, xf):
        v = self.vD.copy()
        v[self.free] = xf
        return v.reshape(self.shape)

    def psi_full(self, s):
        return (self.P @ s).reshape(self.shape)

    def v_dofs(self, v_adm):
        return v_adm.ravel()[self.free].copy()

    def s_dofs(self, psi_adm):
        f = psi_adm.ravel()
        shaft = self.m2d["shaft"].ravel() & ~self.m2d["axis"].ravel()
        return np.concatenate([f[self.own], [float(f[shaft][0])]])

    def s_rhs(self, v):
        return self.P.T @ (self.C @ v.ravel())

    # --- direct solves (as in the solver) -------------------------------------
    def direct(self):
        t0 = time.perf_counter()
        lu = spla.splu(self.Kff.tocsc())
        t1 = time.perf_counter()
        xf = lu.solve(self.bv)
        t2 = time.perf_counter()
        v = self.v_full(xf)
        luA = spla.splu(self.A.tocsc())
        t3 = time.perf_counter()
        s = luA.solve(self.s_rhs(v))
        t4 = time.perf_counter()
        return v, self.psi_full(s), dict(v_factor=t1 - t0, v_solve=t2 - t1, s_factor=t3 - t2, s_solve=t4 - t3,
                                         total=t4 - t0)


# --- iterative methods ------------------------------------------------------------


def amg(A):
    t0 = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(A, symmetry="hermitian", max_coarse=500)
    return ml.aspreconditioner(cycle="V"), time.perf_counter() - t0, ml


AMG_KW = {}  # pyamg defaults (symmetric strength, Jacobi smoothing)


class _ScaledPre:
    """B^-1 r = D^-1/2 AMG(D^-1/2 A D^-1/2)^-1 D^-1/2 r, symmetric diagonal scaling."""

    def __init__(self, ml, dg):
        self.M, self.dg = ml.aspreconditioner(cycle="V"), dg

    def __matmul__(self, r):
        return self.dg * (self.M @ (self.dg * r))


def amg_scaled(A, **kw):
    """Smoothed-aggregation AMG on the symmetrically diagonal-scaled matrix; returns
    (preconditioner for A, setup seconds)."""
    t0 = time.perf_counter()
    dg = 1 / np.sqrt(A.diagonal())
    D = sp.diags(dg)
    ml = pyamg.smoothed_aggregation_solver((D @ A @ D).tocsr(), symmetry="hermitian", max_coarse=500,
                                           **(kw or AMG_KW))
    return _ScaledPre(ml, dg), time.perf_counter() - t0


def pcg(A, b, x0, M, ks, tol=1e-14):
    """Preconditioned CG from x0; returns {k: x_k} for k in ks (stopping early at
    relative residual tol, in which case later k get the final iterate) and the
    cumulative wall time at each k."""
    ks = sorted(ks)
    out, times = {}, {}
    x = x0.copy()
    r = b - A @ x
    bn = np.linalg.norm(b)
    t0 = time.perf_counter()
    z = M @ r
    p = z.copy()
    rz = r @ z
    k = 0
    res = {0: np.linalg.norm(r) / bn}
    if 0 in ks:
        out[0], times[0] = x.copy(), 0.0
    kmax = ks[-1]
    conv = None
    while k < kmax:
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        k += 1
        rn = np.linalg.norm(r) / bn
        res[k] = rn
        if k in ks:
            out[k], times[k] = x.copy(), time.perf_counter() - t0
        if rn < tol:
            conv = k
            break
        z = M @ r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    for kk in ks:
        if kk not in out:
            out[kk], times[kk] = x.copy(), time.perf_counter() - t0
    return out, times, res, conv


class LineGS:
    """Symmetric multicolour line Gauss-Seidel in both grid directions."""

    def __init__(self, A, lines):
        t0 = time.perf_counter()
        A = A.tocsr()
        self.A = A
        jl, il = lines
        self.groups = []  # (index set, A[S,:], factorized A[S,S])
        for line in (il, jl):  # lines along z (constant column i), then along r
            for c in range(4):
                S = np.nonzero((line >= 0) & (line % 4 == c))[0]
                self._add(A, S)
        extra = np.nonzero(il < 0)[0]  # shaft value of the stream function
        if len(extra):
            self._add(A, extra)
        self.setup_s = time.perf_counter() - t0

    def _add(self, A, S):
        AS = A[S]
        ASS = AS[:, S].tocsc()
        self.groups.append((S, AS, spla.splu(ASS, permc_spec="MMD_AT_PLUS_A")))

    def sweep(self, x, b):
        order = list(range(len(self.groups)))
        for g in order + order[::-1]:
            S, AS, lu = self.groups[g]
            x[S] += lu.solve(b[S] - AS @ x)
        return x

    def run(self, b, x0, ks):
        ks = sorted(ks)
        out, times = {}, {}
        x = x0.copy()
        bn = np.linalg.norm(b)
        res = {0: np.linalg.norm(b - self.A @ x) / bn}
        if 0 in ks:
            out[0], times[0] = x.copy(), 0.0
        t = 0.0
        for k in range(1, ks[-1] + 1):
            t0 = time.perf_counter()
            self.sweep(x, b)
            t += time.perf_counter() - t0
            if k in ks:
                out[k], times[k] = x.copy(), t
                res[k] = np.linalg.norm(b - self.A @ x) / bn
        return out, times, res


# --- two-level p-multigrid ----------------------------------------------------------


def _interp_1d(n_vert, p=DEGREE):
    """Linear interpolation from the n_vert grid lines to the degree-p node lines,
    in each cell's local coordinate."""
    nf = p * (n_vert - 1) + 1
    I = np.arange(nf)
    i = np.minimum(I // p, n_vert - 2)
    a = (I - p * i) / p
    rows = np.concatenate([I, I])
    cols = np.concatenate([i, i + 1])
    vals = np.concatenate([1 - a, a])
    keep = vals != 0
    return sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(nf, n_vert))


def coarse_prolongation(m, system):
    """Prolongation from a degree-1 space on the same grid (unknowns at the grid
    vertices) to the unknowns of the potential ("v") or stream-function ("s") system.
    Coarse unknowns: vertices whose node is an unknown of the fine system; for the
    stream function every shaft vertex maps to one shared coarse unknown."""
    p = DEGREE
    nz, nr = len(m.z), len(m.r)
    Pfull = sp.kron(_interp_1d(nz), _interp_1d(nr), format="csr")  # fine nodes x vertices
    vert_node = (p * np.arange(nz)[:, None] * m.shape[1] + p * np.arange(nr)[None, :]).ravel()
    fdof = np.full(m.n, -1)
    if system == "v":
        fdof[m.free] = np.arange(len(m.free))
        rows_nodes, shaft_node = m.free, None
    else:
        fdof[m.own] = np.arange(len(m.own))
        shaft_node = m.m2d["shaft"].ravel() & ~m.m2d["axis"].ravel()
        rows_nodes = m.own
    vd = fdof[vert_node]
    cmap = np.full(len(vert_node), -1)
    sel = vd >= 0
    cmap[sel] = np.arange(sel.sum())
    nc = int(sel.sum())
    if shaft_node is not None:
        cmap[shaft_node[vert_node]] = nc
        nc += 1
    keep = np.nonzero(cmap >= 0)[0]
    Q = sp.csr_matrix((np.ones(len(keep)), (keep, cmap[keep])), shape=(len(vert_node), nc))
    P = (Pfull[rows_nodes] @ Q).tocsr()
    if shaft_node is not None:
        P = sp.vstack([P, sp.csr_matrix(([1.0], ([0], [nc - 1])), shape=(1, nc))]).tocsr()
    return P


class PMG:
    """Two-level preconditioner: one symmetric line Gauss-Seidel sweep, an exact
    coarse correction on the degree-1 space (sparse direct), one more sweep.
    Symmetric, so usable with CG."""

    def __init__(self, m, system, smoother=None):
        t0 = time.perf_counter()
        A = m.Kff if system == "v" else m.A
        self.A = A
        self.smoother = smoother or LineGS(A, m.v_lines if system == "v" else m.s_lines)
        self.P = coarse_prolongation(m, system)
        Ac = (self.P.T @ A @ self.P).tocsc()
        self.nc = Ac.shape[0]
        self.lu = spla.splu(Ac)
        self.setup_s = time.perf_counter() - t0  # includes the smoother's setup if built here

    def __matmul__(self, r):
        x = self.smoother.sweep(np.zeros_like(r), r)
        x += self.P @ self.lu.solve(self.P.T @ (r - self.A @ x))
        return self.smoother.sweep(x, r)
