"""Write the member-independent maps for Stage 2 (certsim env), as CSR arrays readable without certsim:

cache/maps_P.npz: P_v (58 639 x 506 476) and P_psi, bilinear from the e3c index grid (array order
                  [z-node, r-node], flattened) to the triangle dofs; plus the triangle dofs' boundary
                  sets (electrode, ground, axis, shaft).
cache/maps_T.npz: T_v, T_psi, triangle dofs -> certificate nodes (written by hcommon.Mesh.T).
results/mesh.json: mesh statistics and where the thin triangles are.

    uv run --project ../../../.. python maps.py
"""

import json

import numpy as np

from hcommon import HERE, Mesh


def main():
    m = Mesh()
    Tv, Tp = m.T()
    Pv, Pp = m.P()
    np.savez(HERE / "cache" / "maps_P.npz",
             **{f"{n}_{a}": getattr(M, a) for n, M in (("v", Pv), ("psi", Pp)) for a in ("data", "indices", "indptr")},
             v_shape=Pv.shape, psi_shape=Pp.shape, el_v=m.el_v, gr_v=m.gr_v, axis_p=m.axis_p, shaft_p=m.shaft_p)
    st = json.loads((HERE / "mesh_stats.json").read_text())["rz"]
    v = m.vert_v[m.cells_v]
    le = np.linalg.norm(v - np.roll(v, 1, axis=1), axis=2).max(1)
    a, L0 = 1.25e-3, 3.0e-3
    cen = v.mean(1)
    dist = np.minimum(np.hypot(cen[:, 0] - a, cen[:, 1]), np.hypot(cen[:, 0] - a, cen[:, 1] - L0))
    out = dict(mesh=st, dofs_v=int(m.nv), dofs_psi=int(m.np_),
               max_corner_distance_of_cells_below_10nm=float(dist[le < 10e-9].max()),
               max_corner_distance_of_cells_below_1um=float(dist[le < 1e-6].max()),
               P_rows_sum_to_one=bool(np.allclose(Pv.sum(1), 1) and np.allclose(Pp.sum(1), 1)),
               T_rows_sum_to_one_on_located_nodes=bool(np.allclose(Tv.sum(1).A1[Tv.getnnz(1) > 0], 1)
                                                       and np.allclose(Tp.sum(1).A1[Tp.getnnz(1) > 0], 1)),
               T_worst_barycentric_outside=m.T_worst.tolist(),
               nnz=dict(P_v=int(Pv.nnz), P_psi=int(Pp.nnz), T_v=int(Tv.nnz), T_psi=int(Tp.nnz)))
    print(json.dumps(out, indent=1))
    (HERE / "results" / "mesh.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
