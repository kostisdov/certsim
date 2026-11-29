"""Cubic Lagrange triangles in plain numpy (used by both environments).

Reference triangle (0,0), (1,0), (0,1); the ten nodes are the equispaced points
(i/3, j/3), i + j <= 3, in the order of REF. A cell is given by its three vertex
coordinates and its ten global dofs ordered as REF (``order_dofs`` finds that
order from FEniCSx's dof coordinates, so nothing depends on its numbering).

Also: the float64 evaluator of the two energies on triangles (non-rigorous):
    E_v = 2 pi int sigma |grad v|^2 r dr dz            (mesh in (r, z), exact quadrature)
    W_F = pi int (psi_z^2 / s + 4 psi_s^2) / sigma ds dz  (mesh in (s, z))
The 1/s term is integrated with a Duffy rule collapsed at the vertex of smallest s
and, near the axis, recursive subdivision; it is not exact (see ``energy_psi``).
"""

import numpy as np

P = 3
REF = np.array([(i / 3, j / 3) for j in range(4) for i in range(4 - j)])  # (X, Y)
_MON = [(a, b) for a in range(4) for b in range(4 - a)]
_C = np.linalg.inv(np.array([[X**a * Y**b for (a, b) in _MON] for X, Y in REF]))  # [mono, node]


def basis(X, Y):
    """Values and reference gradients of the 10 basis functions at points (X, Y): (n, 10), (n, 10), (n, 10)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    M = np.stack([X**a * Y**b for (a, b) in _MON], -1)
    MX = np.stack([a * X ** max(a - 1, 0) * Y**b if a else 0 * X for (a, b) in _MON], -1)
    MY = np.stack([b * X**a * Y ** max(b - 1, 0) if b else 0 * X for (a, b) in _MON], -1)
    return M @ _C, MX @ _C, MY @ _C


def order_dofs(vert, dof_xy, cell_dofs):
    """Reorder each cell's dofs as REF. vert: (nc, 3, 2) vertex coordinates; dof_xy: (ndof, 2)."""
    x0 = vert[:, 0]
    J = np.stack([vert[:, 1] - x0, vert[:, 2] - x0], -1)  # columns: (nc, 2, 2)
    Ji = np.linalg.inv(J)
    Xr = np.einsum("cij,ckj->cki", Ji, dof_xy[cell_dofs] - x0[:, None, :])  # (nc, 10, 2)
    k = np.rint(Xr * 3).astype(int)
    assert np.abs(Xr * 3 - k).max() < 1e-4, np.abs(Xr * 3 - k).max()
    idx = {(i, j): n for n, (i, j) in enumerate(np.rint(REF * 3).astype(int).tolist())}
    perm = np.vectorize(lambda i, j: idx[(i, j)])(k[..., 0], k[..., 1])
    out = np.empty_like(cell_dofs)
    np.put_along_axis(out, perm, cell_dofs, axis=1)
    assert np.all(np.sort(out, 1) == np.sort(cell_dofs, 1))
    return out


def ref_coords(vert, cells_of_pts, pts):
    """Reference coordinates of points in given cells."""
    v = vert[cells_of_pts]
    x0 = v[:, 0]
    J = np.stack([v[:, 1] - x0, v[:, 2] - x0], -1)
    return np.einsum("pij,pj->pi", np.linalg.inv(J), pts - x0)


def eval_matrix(vert, dofs, cells_of_pts, pts, tol=1e-6):
    """COO triplets of the matrix that evaluates a P3 field at points lying in the given cells.
    Barycentric coordinates slightly outside [0, 1] (points on edges, rounding) are clipped."""
    Xr = ref_coords(vert, cells_of_pts, pts)
    lam = np.stack([1 - Xr[:, 0] - Xr[:, 1], Xr[:, 0], Xr[:, 1]], -1)
    worst = float(-lam.min())
    assert worst < tol, f"point outside its cell by {worst:.2e} (reference units)"
    lam = np.clip(lam, 0, None)
    lam /= lam.sum(1, keepdims=True)
    phi, _, _ = basis(lam[:, 1], lam[:, 2])
    rows = np.repeat(np.arange(len(pts)), 10)
    return rows, dofs[cells_of_pts].ravel(), phi.ravel(), worst


# --- quadrature ------------------------------------------------------------------

def _duffy_rule(n):
    """Collapsed Gauss rule on the reference triangle, collapsed at vertex 0: points (u, v) -> X = u (1 - v), Y = u v."""
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = (g + 1) / 2, w / 2
    U, V = np.meshgrid(g, g, indexing="ij")
    W = np.outer(w, w) * U  # Jacobian u
    return (U * (1 - V)).ravel(), (U * V).ravel(), W.ravel()


def _phys_grads(vert):
    x0 = vert[:, 0]
    J = np.stack([vert[:, 1] - x0, vert[:, 2] - x0], -1)
    det = np.linalg.det(J)
    return x0, J, np.linalg.inv(J), np.abs(det)


def energy_v(vert, dofs, sigma_cell, v, n=6):
    """E_v = 2 pi sum_cells sigma int |grad v|^2 r (exact for P3: integrand of degree 5)."""
    X, Y, W = _duffy_rule(n)
    _, gX, gY = basis(X, Y)
    x0, J, Ji, det = _phys_grads(vert)
    vl = v[dofs]  # (nc, 10)
    dX, dY = vl @ gX.T, vl @ gY.T  # (nc, nq)
    # grad = J^{-T} (dX, dY)
    gr = Ji[:, 0, 0, None] * dX + Ji[:, 1, 0, None] * dY
    gz = Ji[:, 0, 1, None] * dX + Ji[:, 1, 1, None] * dY
    r = x0[:, 0, None] + J[:, 0, 0, None] * X + J[:, 0, 1, None] * Y
    per = (sigma_cell * det) * ((((gr**2 + gz**2) * r)) @ W)
    return 2 * np.pi * per.sum(), 2 * np.pi * per


def _psi_terms(vert, dofs, inv_sigma, psi, n):
    """Per-cell pi int (psi_z^2 / s + 4 psi_s^2) / sigma with the Duffy rule collapsed at vertex 0 of vert."""
    X, Y, W = _duffy_rule(n)
    _, gX, gY = basis(X, Y)
    x0, J, Ji, det = _phys_grads(vert)
    pl = psi[dofs]
    dX, dY = pl @ gX.T, pl @ gY.T
    ps = Ji[:, 0, 0, None] * dX + Ji[:, 1, 0, None] * dY
    pz = Ji[:, 0, 1, None] * dX + Ji[:, 1, 1, None] * dY
    s = x0[:, 0, None] + J[:, 0, 0, None] * X + J[:, 0, 1, None] * Y
    return np.pi * (inv_sigma * det) * ((pz**2 / s + 4 * ps**2) @ W)


# The ten REF nodes of the four children of a 4-way split, as REF coordinates of the parent.
def _children():
    m = {"a": (0, 0), "b": (1, 0), "c": (0, 1), "ab": (0.5, 0), "bc": (0.5, 0.5), "ca": (0, 0.5)}
    return [(m["a"], m["ab"], m["ca"]), (m["ab"], m["b"], m["bc"]), (m["ca"], m["bc"], m["c"]),
            (m["bc"], m["ca"], m["ab"])]


def energy_psi(vert, dofs, inv_sigma, psi, n=10, depth=6, ratio=0.5):
    """W_F per cell. Each cell is rotated so that vertex 0 has the smallest s (the Duffy rule then
    absorbs a 1/s singularity at an axis vertex). Cells whose s-extent exceeds ``ratio`` times their
    smallest s (and that do not touch the axis with a vertex only) are split 4-way, ``depth`` times
    at most, with the field restricted exactly (cubic interpolation at the children's nodes).
    Float64 quadrature: not exact; the caller checks convergence in n and depth."""
    nc = len(dofs)
    out = np.zeros(nc)
    # local field: nodal values at REF of each cell, plus the cell's vertices
    vals = psi[dofs].astype(float)
    V = vert.astype(float)
    ids = np.arange(nc)
    for level in range(depth + 1):
        # rotate so that vertex 0 has the smallest s
        k = np.argmin(V[:, :, 0], axis=1)
        V, vals = _rotate(V, vals, k)
        smin = V[:, 0, 0]
        ext = V[:, :, 0].max(1) - smin
        split = (ext > ratio * smin) & (level < depth)
        # cells touching the axis at vertex 0 only: the Duffy rule handles 1/s there exactly enough;
        # split them too, so that the variation along the opposite edge is resolved
        keep = ~split
        if keep.any():
            per = _psi_terms(V[keep], np.arange(keep.sum() * 10).reshape(-1, 10), inv_sigma[ids[keep]],
                             vals[keep].ravel(), n)
            np.add.at(out, ids[keep], per)
        if not split.any():
            break
        V, vals, ids = _split(V[split], vals[split], ids[split])
    return out.sum(), out


_ROT = {}


def _rotate(V, vals, k):
    """Cyclically relabel vertices so that the old vertex k becomes vertex 0 (same orientation)."""
    for kk in (1, 2):
        sel = k == kk
        if not sel.any():
            continue
        if kk not in _ROT:
            # new vertex i = old vertex (i + kk) % 3; node with barycentrics (l0, l1, l2) in the new
            # labelling has old barycentrics shifted
            lam_new = np.stack([1 - REF[:, 0] - REF[:, 1], REF[:, 0], REF[:, 1]], -1)
            lam_old = np.roll(lam_new, kk, axis=1)
            Xo, Yo = lam_old[:, 1], lam_old[:, 2]
            phi, _, _ = basis(Xo, Yo)
            _ROT[kk] = np.rint(phi).astype(int).argmax(1)  # permutation of nodes
        V[sel] = np.roll(V[sel], -kk, axis=1)
        vals[sel] = vals[sel][:, _ROT[kk]]
    return V, vals


_CH = None


def _split(V, vals, ids):
    global _CH
    if _CH is None:
        mats = []
        for ch in _children():
            c = np.array(ch)  # child vertices in parent REF coordinates
            pts = c[0] + np.outer(REF[:, 0], c[1] - c[0]) + np.outer(REF[:, 1], c[2] - c[0])
            phi, _, _ = basis(pts[:, 0], pts[:, 1])
            mats.append((c, phi))  # child nodal values = phi @ parent nodal values
        _CH = mats
    Vs, vs = [], []
    lamv = None
    for c, phi in _CH:
        # child vertices in physical coordinates
        x0 = V[:, 0]
        J = np.stack([V[:, 1] - x0, V[:, 2] - x0], -1)
        cv = x0[:, None, :] + np.einsum("nij,kj->nki", J, c)
        Vs.append(cv)
        vs.append(vals @ phi.T)
    return np.concatenate(Vs), np.concatenate(vs), np.tile(ids, 4)


def _outside(vert_c, cells_of_pts, pts):
    Xr = ref_coords(vert_c, cells_of_pts, pts)
    return -np.minimum(np.minimum(1 - Xr[:, 0] - Xr[:, 1], Xr[:, 0]), Xr[:, 1])


def locate_refine(vert, cells, pts, init, tol=1e-9, max_steps=50):
    """Correct an approximate point location (FEniCSx's collision search accepts points within an
    absolute tolerance, which is large in the units of s = r^2): walk from the initial cell to the
    vertex-neighbour that contains the point best, until every point lies in its cell to within
    ``tol`` in barycentric coordinates. Returns cells and the worst barycentric excess."""
    import scipy.sparse as sp
    vert_c = vert[cells]
    nc = len(cells)
    inc = sp.csr_matrix((np.ones(3 * nc), (np.repeat(np.arange(nc), 3), cells.ravel())))
    adj = (inc @ inc.T).tocsr()  # cells sharing a vertex (incl. itself)
    cur = init.copy()
    out = _outside(vert_c, cur, pts)
    for _ in range(max_steps):
        bad = np.nonzero(out > tol)[0]
        if not len(bad):
            break
        starts, ends = adj.indptr[cur[bad]], adj.indptr[cur[bad] + 1]
        cnt = ends - starts
        pidx = np.repeat(bad, cnt)
        cand = adj.indices[np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)])]
        o = _outside(vert_c, cand, pts[pidx])
        # best candidate per point
        order = np.lexsort((o, pidx))
        first = np.unique(pidx[order], return_index=True)[1]
        best = order[first]
        cur[pidx[best]] = cand[best]
        out[pidx[best]] = o[best]
    return cur, float(out.max())
