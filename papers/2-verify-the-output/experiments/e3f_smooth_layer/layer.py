"""The fixed smoothing layer of E3f and the exact energy loss, as torch autograd Functions.

The layer is affine and has no trainable parameters. For one member, from the
network's potential x0 (free nodes) and stream function s0 (own nodes plus the one
shaft value):

    x_j = x_{j-1} + B_v (bv - Kff x_{j-1}),           j = 1..k
    b_s = P^T C v(x_k) = PtCf x_k + bs0
    s_j = s_{j-1} + B_s (b_s - A s_{j-1}),            j = 1..k

where one step is one symmetric multicolour line Gauss-Seidel sweep of
../e3e_correction/systems.LineGS (forward then reverse over the same colour
groups). That sweep is symmetric multiplicative Schwarz, so its error propagator
E = I - B A is A-self-adjoint and B = (I - E) A^-1 is symmetric; the Jacobian of
one step is I - B A and its transpose I - A B. Backward, for incoming gradients
(g_x, g_s) on (x_k, s_k):

    h = 0, g = g_s;  k times: y = B_s g (one sweep from zero on rhs g); h += y; g -= A y
    grad s0 = g;     grad b_s = h;     g = g_x + PtCf^T h
    k times: y = B_v g; g -= Kff y;    grad x0 = g

The loss is the exact discrete energy of the error, in the norms the solver's
systems define, relative to the member's energy E* = v*^T K v*:

    loss = [ (x - x*)^T Kff (x - x*) + (s - s*)^T A (s - s*) ] / E*

The first term is the Dirichlet energy of the potential's error, the second the
complementary energy of the current's error (A = P^T M P, M the 1/sigma-weighted
mass of curl psi / r). For an admissible pair, eta^2 of the checker is the sum of
the two errors against the exact continuous solution (Prager-Synge); against the
discrete solution it differs by the solver's own discretization error
(eta ~ 1e-5), so this loss is what the checker measures, up to that floor.
"""

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e3e_correction"))
from systems import LineGS  # noqa: E402

CACHE = HERE / "results" / "scratch" / "cache"


class Structure:
    def __init__(self):
        s = np.load(CACHE / "structure.npz")
        self.s = {k: s[k] for k in s.files}
        self.free, self.own, self.shaft = self.s["free"], self.s["own"], self.s["shaft"]
        self.shape = tuple(int(a) for a in self.s["shape"])
        self.v_lines = (self.s["v_lines_j"], self.s["v_lines_i"])
        self.s_lines = (self.s["s_lines_j"], self.s["s_lines_i"])
        self.nv, self.ns = len(self.free), len(self.own) + 1


class System:
    """One member's two systems, line smoothers, and exact solution (from the cache),
    or from a systems.Member plus cached solution (evaluation)."""

    def __init__(self, st, Kff, A, PtCf, bv, bs0, vD, x_star, s_star, E_star):
        self.st = st
        self.Kff, self.A, self.PtCf = Kff, A, PtCf
        self.PtCfT = PtCf.T.tocsr()
        self.bv, self.bs0, self.vD = bv, bs0, vD
        self.x_star, self.s_star, self.E_star = x_star, s_star, E_star
        t0 = time.perf_counter()
        self.lv = LineGS(Kff, st.v_lines)
        self.ls = LineGS(A, st.s_lines)
        self.setup_s = time.perf_counter() - t0

    @classmethod
    def from_cache(cls, st, tag):
        d = np.load(CACHE / f"{tag}.npz")
        n_v, n_s = st.nv, st.ns
        Kff = sp.csr_matrix((d["kff_data"], st.s["kff_indices"], st.s["kff_indptr"]), shape=(n_v, n_v))
        A = sp.csr_matrix((d["a_data"], st.s["a_indices"], st.s["a_indptr"]), shape=(n_s, n_s))
        PtCf = sp.csr_matrix((d["ptc_data"], d["ptc_indices"], d["ptc_indptr"]), shape=(n_s, n_v))
        return cls(st, Kff, A, PtCf, d["bv"], d["bs0"], d["vD"], d["x_star"], d["s_star"], float(d["E_star"]))

    @classmethod
    def from_member(cls, st, m, tag):
        d = np.load(CACHE / f"{tag}.npz")
        PtC = (m.P.T @ m.C).tocsr()
        return cls(st, m.Kff, m.A, PtC[:, m.free].tocsr(), m.bv, PtC @ m.vD, m.vD, d["x_star"], d["s_star"],
                   float(d["E_star"]))

    # --- the layer --------------------------------------------------------------
    def forward(self, x0, s0, k, homogeneous=False):
        """k sweeps on the potential, then k on the stream function (rhs from the
        smoothed potential). homogeneous=True drops the constant terms (Jacobian)."""
        x = x0.copy()
        bv = np.zeros_like(self.bv) if homogeneous else self.bv
        for _ in range(k):
            self.lv.sweep(x, bv)
        bs = self.PtCf @ x + (0.0 if homogeneous else self.bs0)
        s = s0.copy()
        for _ in range(k):
            self.ls.sweep(s, bs)
        return x, s

    def adjoint(self, gx, gs, k):
        g = gs.copy()
        h = np.zeros_like(g)
        for _ in range(k):
            y = self.ls.sweep(np.zeros_like(g), g)
            h += y
            g -= self.A @ y
        g_s0 = g
        g = gx + self.PtCfT @ h
        for _ in range(k):
            y = self.lv.sweep(np.zeros_like(g), g)
            g -= self.Kff @ y
        return g, g_s0

    # --- loss -------------------------------------------------------------------
    def energy_errors(self, x, s):
        ex, es = x - self.x_star, s - self.s_star
        Kex, Aes = self.Kff @ ex, self.A @ es
        return float(ex @ Kex) / self.E_star, float(es @ Aes) / self.E_star, Kex, Aes


class SmoothLayer(torch.autograd.Function):
    """(x0, s0) float64 CPU tensors -> (x_k, s_k) float64 CPU tensors."""

    @staticmethod
    def forward(ctx, x0, s0, system, k):
        ctx.system, ctx.k = system, k
        x, s = system.forward(x0.detach().numpy(), s0.detach().numpy(), k)
        return torch.from_numpy(x), torch.from_numpy(s)

    @staticmethod
    def backward(ctx, gx, gs):
        g_x0, g_s0 = ctx.system.adjoint(gx.numpy().astype(np.float64), gs.numpy().astype(np.float64), ctx.k)
        return torch.from_numpy(g_x0), torch.from_numpy(g_s0), None, None


class EnergyLoss(torch.autograd.Function):
    """Relative energy error of (x, s) against the member's exact discrete solution."""

    @staticmethod
    def forward(ctx, x, s, system):
        ev, es, Kex, Aes = system.energy_errors(x.detach().numpy(), s.detach().numpy())
        ctx.save_for_backward(torch.from_numpy(2 * Kex / system.E_star), torch.from_numpy(2 * Aes / system.E_star))
        ctx.parts = (ev, es)
        return torch.tensor(ev + es, dtype=torch.float64)

    @staticmethod
    def backward(ctx, g):
        gx, gs = ctx.saved_tensors
        return g * gx, g * gs, None


def to_dofs(st, v_full, psi_full, idx):
    """Network fields (2-D, physical units, any device) -> (x0, s0) float64 CPU tensors,
    with the admissibility of certify_operator.admissible: free potential nodes only
    (boundary values are those of the system), psi on its own nodes, the shaft value
    the mean of the predicted shaft values. idx: dict of torch index tensors."""
    # move to the CPU first, then widen: a combined .to("cpu", float64) from MPS
    # (no float64 there) returned wrong values in a pilot run
    v = v_full.reshape(-1).to("cpu").to(torch.float64)
    p = psi_full.reshape(-1).to("cpu").to(torch.float64)
    x0 = v[idx["free"]]
    s0 = torch.cat([p[idx["own"]], p[idx["shaft"]].mean().reshape(1)])
    return x0, s0


def index_tensors(st):
    return {k: torch.from_numpy(getattr(st, k).astype(np.int64)) for k in ("free", "own", "shaft")}


def fields_from_dofs(st, system, x, s):
    """(x, s) -> full nodal (v, psi) arrays, as systems.Member.v_full / psi_full."""
    v = system.vD.copy()
    v[st.free] = x
    psi = np.zeros(st.shape[0] * st.shape[1])
    psi[st.own] = s[:-1]
    psi[st.shaft] = s[-1]
    return v.reshape(st.shape), psi.reshape(st.shape)
