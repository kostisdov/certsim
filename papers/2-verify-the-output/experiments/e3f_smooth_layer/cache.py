"""Cache the solver's systems and exact discrete solutions for E3f (certsim env + pyamg).

For each member, assembles the two systems exactly as ../e3e_correction/systems.Member
does and solves them directly (scipy SuperLU, float64): x* = Kff^-1 bv on the free
potential nodes, s* = A^-1 (P^T C v*) on the stream-function unknowns. Writes, under
results/scratch/cache/ (git-ignored, ~0.3 GB per training member):

  structure.npz       sparsity of Kff and A (identical for every member; checked),
                      free / own / shaft node indices, grid shape, line ids
  <member>.npz        training members: values of Kff and A, P^T C restricted to the
                      free potential nodes (CSR; its pattern differs by a few cancelled
                      entries between members, so it is stored whole), bv, the constant
                      part P^T C vD, vD, x*, s*, E* = v*^T K v*
                      test members: x*, s*, E* only (evaluation re-assembles, as E3e)

    uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python cache.py 4
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e3e_correction"))
sys.path.insert(0, str(HERE.parent / "e3c_operator"))
from systems import Member  # noqa: E402

CACHE = HERE / "results" / "scratch" / "cache"
DATA = HERE.parent / "e3c_operator" / "data"


def members():
    out = []
    for name, n in (("train", 64), ("test_in", 12), ("test_out", 8)):
        for k in range(n):
            out.append(f"{name}_{k:03d}")
    return out


def build(tag):
    f = CACHE / f"{tag}.npz"
    if f.exists():
        return tag, 0.0, None
    t0 = time.perf_counter()
    d = np.load(DATA / f"{tag}.npz")
    m = Member(float(d["rho"]), float(d["L"]))
    for M in (m.Kff, m.A):
        M.sort_indices()
    st = CACHE / "structure.npz"
    if st.exists():
        s = np.load(st)
        for name, M in (("kff", m.Kff), ("a", m.A)):
            assert np.array_equal(s[name + "_indptr"], M.indptr) and np.array_equal(s[name + "_indices"], M.indices)
        assert np.array_equal(s["free"], m.free) and np.array_equal(s["own"], m.own)
    xs = spla.splu(m.Kff.tocsc()).solve(m.bv)
    v = m.v_full(xs)
    PtC = (m.P.T @ m.C).tocsr()
    PtCf = PtC[:, m.free].tocsr()
    PtCf.sort_indices()
    bs0 = PtC @ m.vD
    ss = spla.splu(m.A.tocsc()).solve(PtC @ v.ravel())
    E = float(v.ravel() @ (m.K @ v.ravel()))
    # sanity: the float32 reference fields of E3c against this float64 solve
    dv = float(np.abs(v - d["v"]).max())
    dpsi = float(np.abs(m.psi_full(ss) - d["psi"]).max() / np.abs(d["psi"]).max())
    arrays = dict(x_star=xs, s_star=ss, E_star=E, rho=float(d["rho"]), L=float(d["L"]), Z_lo=float(d["Z_lo"]),
                  Z_hi=float(d["Z_hi"]), dv_ref=dv, dpsi_ref=dpsi)
    if tag.startswith("train"):
        arrays.update(kff_data=m.Kff.data, a_data=m.A.data, ptc_data=PtCf.data, ptc_indices=PtCf.indices,
                      ptc_indptr=PtCf.indptr, bv=m.bv, bs0=bs0, vD=m.vD)
    np.savez(f, **arrays)
    return tag, time.perf_counter() - t0, (dv, dpsi)


def write_structure():
    st = CACHE / "structure.npz"
    if st.exists():
        return
    d = np.load(DATA / "train_000.npz")
    m = Member(float(d["rho"]), float(d["L"]))
    for M in (m.Kff, m.A):
        M.sort_indices()
    shaft = np.nonzero(m.m2d["shaft"].ravel() & ~m.m2d["axis"].ravel())[0]
    np.savez(st, kff_indptr=m.Kff.indptr, kff_indices=m.Kff.indices, a_indptr=m.A.indptr, a_indices=m.A.indices,
             free=m.free, own=m.own, shaft=shaft, shape=np.array(m.shape), v_lines_j=m.v_lines[0],
             v_lines_i=m.v_lines[1], s_lines_j=m.s_lines[0], s_lines_i=m.s_lines[1])


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    write_structure()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with Pool(workers) as pool:
        for tag, t, chk in pool.imap_unordered(build, members()):
            print(f"{tag}: {t:.1f} s  max|v - v_ref| {chk and chk[0]:.1e}  rel max|psi - psi_ref| {chk and chk[1]:.1e}"
                  if chk else f"{tag}: cached", flush=True)
