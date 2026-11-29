"""FEniCSx side of E3h (pixi environment of ../e1_fenicsx; imports nothing from certsim).

mesh:  gmsh meshes the reference geometry (L0 = 3 mm), graded geometrically to h0 at both
       electrode corners as in ../e1_fenicsx/fenics_unstructured.py, plus one embedded line
       z = L0 from the shaft corner to the outer wall, so that the piecewise-affine z-map of
       ../e3c_operator/common.grid_for is affine on every triangle. The same triangles with
       vertices mapped r -> s = r^2 form the stream function's mesh. Both carry cubic Lagrange
       elements (equispaced nodes). Writes mesh.npz (vertices, cells, dofs, boundary dofs) and
       locates every active node of the e3c certificate grid (v nodes in (r, z), psi nodes in
       (s, z)) in the reference meshes: locate.npz.
stiffness: the member-independent pieces of the P3 stiffness matrices of both forms (Stage 2's
       energy loss), in the reference geometry, per band (tissue z < 0; blood 0 < z < L0; blood
       z > L0) and per derivative direction. A member's z-map scales z by a constant a_b on each
       band, so K(rho, L) = sum_b c_b(rho) (a_b K_r^b + K_z^b / a_b) (see stage2common.py).
       Writes cache/K.npz (scipy CSR arrays, FEniCSx dof numbering of mesh.npz).
solve: for each member (rho, L) of ../e3c_operator/samples.json (or a subset), maps the
       vertex z-coordinates, solves the primal problem (P3, (r, z)) and the dual problem
       (complementary energy for psi, P3 on (s, z), quadrature degree 2p + 6 as in
       ../e1_fenicsx/fenics_dual.py) and writes data/<set>_<k>.npz.

    pixi run --manifest-path ../e1_fenicsx/pixi.toml python fem.py mesh [h_fine_mm=0.25] [h0_um=0.001]
    pixi run --manifest-path ../e1_fenicsx/pixi.toml python fem.py solve [set:k ...]
    pixi run --manifest-path ../e1_fenicsx/pixi.toml python fem.py stiffness
"""

import json
import sys
import time
from pathlib import Path

import basix
import basix.ufl
import gmsh
import numpy as np
import ufl
from dolfinx import fem, geometry, mesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io.gmsh import model_to_mesh
from mpi4py import MPI

import p3

HERE = Path(__file__).resolve().parent
E3C = HERE.parent / "e3c_operator"
DATA = HERE / "data"
A, R, H, ZTOP, L0, SIGMA_T, VOLT = 1.25e-3, 50e-3, 50e-3, 50e-3, 3.0e-3, 0.25, 1.0
ELECTRODE, GROUND = 10, 11


def build_mesh(h_fine=0.25e-3, h0=1e-9, kappa=0.25, growth=0.08):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("pfa")
    geo = gmsh.model.geo
    pts = {name: geo.addPoint(x, y, 0) for name, (x, y) in {
        "p1": (0, -H), "p2": (R, -H), "p3": (R, 0), "p4": (A, 0), "p5": (0, 0),
        "p9": (R, L0), "p6": (R, ZTOP), "p7": (A, ZTOP), "p8": (A, L0)}.items()}
    ln = lambda u, v: geo.addLine(pts[u], pts[v])  # noqa: E731
    bottom, right_t, iface, tip, axis = ln("p1", "p2"), ln("p2", "p3"), ln("p3", "p4"), ln("p4", "p5"), ln("p5", "p1")
    right_b1, mid, side = ln("p3", "p9"), ln("p9", "p8"), ln("p8", "p4")
    right_b2, top, shaft = ln("p9", "p6"), ln("p6", "p7"), ln("p7", "p8")
    tissue = geo.addPlaneSurface([geo.addCurveLoop([bottom, right_t, iface, tip, axis])])
    blood1 = geo.addPlaneSurface([geo.addCurveLoop([-iface, right_b1, mid, side])])
    blood2 = geo.addPlaneSurface([geo.addCurveLoop([-mid, right_b2, top, shaft])])
    geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [tissue], 1)
    gmsh.model.addPhysicalGroup(2, [blood1, blood2], 2)
    gmsh.model.addPhysicalGroup(1, [tip, side], ELECTRODE)
    gmsh.model.addPhysicalGroup(1, [bottom, right_t, right_b1, right_b2, top], GROUND)
    f = gmsh.model.mesh.field
    corners = f.add("Distance")
    f.setNumbers(corners, "PointsList", [pts["p4"], pts["p8"]])
    graded = f.add("MathEval")
    f.setString(graded, "F", f"{h0} + {kappa} * F{corners}")
    zone = f.add("MathEval")
    f.setString(zone, "F", f"{h_fine} + {growth} * (Max(0, x - 8e-3) + Max(0, -10e-3 - y) + Max(0, y - {L0 + 2e-3}))")
    size = f.add("Min")
    f.setNumbers(size, "FieldsList", [graded, zone])
    f.setAsBackgroundMesh(size)
    for opt in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber(f"Mesh.{opt}", 0)
    gmsh.model.mesh.generate(2)
    data = model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    gmsh.finalize()
    return data.mesh, data.facet_tags


def element():
    return basix.ufl.element("Lagrange", "triangle", p3.P, lagrange_variant=basix.LagrangeVariant.equispaced)


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def psi_mesh(msh):
    x = msh.geometry.x[:, :2].copy()
    cells = msh.geometry.dofmaps[0].astype(np.int64)
    xs = np.stack([x[:, 0] ** 2, x[:, 1]], 1)
    d0 = _cross(x[cells[:, 1]] - x[cells[:, 0]], x[cells[:, 2]] - x[cells[:, 0]])
    d1 = _cross(xs[cells[:, 1]] - xs[cells[:, 0]], xs[cells[:, 2]] - xs[cells[:, 0]])
    flips = int((np.sign(d0) != np.sign(d1)).sum())
    assert flips == 0, f"{flips} triangles invert under r -> r^2"
    coord = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    return mesh.create_mesh(MPI.COMM_WORLD, cells, coord, xs), flips


def mesh_arrays(msh, V):
    vert = msh.geometry.x[:, :2].copy()
    cells = msh.geometry.dofmaps[0].copy()
    dofxy = V.tabulate_dof_coordinates()[:, :2].copy()
    dofs = p3.order_dofs(vert[cells], dofxy, V.dofmap.list.copy())
    return vert, cells, dofs, dofxy


def setup(h_fine=0.25e-3, h0=1e-9):
    msh, ft = build_mesh(h_fine, h0)
    V = fem.functionspace(msh, element())
    mshs, flips = psi_mesh(msh)
    W = fem.functionspace(mshs, element())
    fdim = 1
    msh.topology.create_connectivity(fdim, 2)
    el_dofs = fem.locate_dofs_topological(V, fdim, ft.find(ELECTRODE))
    gr_dofs = fem.locate_dofs_topological(V, fdim, ft.find(GROUND))
    xd = W.tabulate_dof_coordinates()[:, :2]
    tol = 1e-9 * A * A
    axis = np.nonzero(np.abs(xd[:, 0]) <= tol)[0].astype(np.int32)
    shaft = np.nonzero((np.abs(xd[:, 0] - A * A) <= tol) & (xd[:, 1] >= L0 - 1e-12))[0].astype(np.int32)
    return dict(msh=msh, V=V, mshs=mshs, W=W, el=el_dofs, gr=gr_dofs, axis=axis, shaft=shaft, flips=flips)


def zmap(z0, L):
    z = z0.copy()
    lower = (z0 > 0) & (z0 < L0)
    upper = (z0 > L0) & (z0 < ZTOP)
    z[lower] = z0[lower] * (L / L0)
    z[upper] = L + (z0[upper] - L0) * (ZTOP - L) / (ZTOP - L0)
    z[z0 == L0] = L
    return z


def cell_sigma(msh, rho):
    S = fem.functionspace(msh, ("DG", 0))
    sig = fem.Function(S)
    x = msh.geometry.x
    zmid = x[msh.geometry.dofmaps[0], 1].mean(1)
    sig.x.array[S.dofmap.list[:, 0]] = np.where(zmid < 0, SIGMA_T, rho * SIGMA_T)
    return sig


def stats(vert, cells):
    v = vert[cells]
    e = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]], 1)
    le = np.linalg.norm(e, axis=2)
    area = 0.5 * np.abs(_cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
    hmax = le.max(1)
    inradius = 2 * area / le.sum(1)
    aspect = hmax / (2 * np.sqrt(3) * inradius)  # 1 for an equilateral triangle
    return dict(cells=len(cells), h_min=float(le.min()), h_max=float(hmax.max()),
                aspect_max=float(aspect.max()), aspect_p99=float(np.percentile(aspect, 99)),
                cells_below_10nm=int((hmax < 10e-9).sum()), cells_below_1um=int((hmax < 1e-6).sum()))


def locate(msh, pts):
    tree = geometry.bb_tree(msh, msh.topology.dim)
    p3d = np.concatenate([pts, np.zeros((len(pts), 1))], 1)
    hits = geometry.compute_colliding_cells(msh, geometry.compute_collisions_points(tree, p3d), p3d)
    cells = np.array([hits.links(i)[0] if len(hits.links(i)) else -1 for i in range(len(pts))], dtype=np.int64)
    return cells


def nodes(g, p):
    return np.append((g[:-1, None] + np.outer(np.diff(g), np.arange(p) / p)).ravel(), g[-1])


def cmd_mesh(h_fine=0.25e-3, h0=1e-9):
    t0 = time.perf_counter()
    S = setup(h_fine, h0)
    t_mesh = time.perf_counter() - t0
    vert_v, cells_v, dofs_v, dofxy_v = mesh_arrays(S["msh"], S["V"])
    vert_p, cells_p, dofs_p, dofxy_p = mesh_arrays(S["mshs"], S["W"])
    st = stats(vert_v, cells_v)
    st.update(dofs=len(dofxy_v), flips_under_r2=S["flips"], h_fine=h_fine, h0=h0, mesh_seconds=t_mesh)
    print("mesh (r, z):", st)
    print("mesh (s, z):", stats(vert_p, cells_p))
    np.savez(HERE / "mesh.npz", vert_v=vert_v, cells_v=cells_v, dofs_v=dofs_v, dofxy_v=dofxy_v,
             vert_p=vert_p, cells_p=cells_p, dofs_p=dofs_p, dofxy_p=dofxy_p,
             el_v=S["el"], gr_v=S["gr"], axis_p=S["axis"], shaft_p=S["shaft"])
    (HERE / "mesh_stats.json").write_text(json.dumps(dict(rz=st, sz=stats(vert_p, cells_p)), indent=1))

    # locate the certificate grid's active nodes (reference geometry, L0)
    lay = np.load(E3C / "layout.npz")
    p = int(lay["degree"])
    rn = lay["r_nodes"]
    r_lines = rn[::p]
    zn = nodes(lay["z_lines"], p)
    sn = nodes(r_lines**2, p)
    act = lay["active"]
    jj, ii = np.nonzero(act)
    t0 = time.perf_counter()
    out = {}
    for name, msh, xs in (("v", S["msh"], rn), ("psi", S["mshs"], sn)):
        pts = np.stack([xs[ii], zn[jj]], 1)
        cells = locate(msh, pts)
        assert (cells >= 0).all(), f"{(cells < 0).sum()} {name} nodes not found"
        out[f"cells_{name}"] = cells
        out[f"pts_{name}"] = pts
    out.update(jj=jj, ii=ii)
    np.savez(HERE / "locate.npz", **out)
    print(f"located {len(jj)} active certificate nodes in both meshes, {time.perf_counter() - t0:.1f} s")


PETSC = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


class Solver:
    def __init__(self, h_fine=0.25e-3, h0=1e-9):
        self.S = setup(h_fine, h0)
        m = np.load(HERE / "mesh.npz")
        # the stored mesh must be the one built here (gmsh is deterministic)
        assert np.array_equal(m["vert_v"], self.S["msh"].geometry.x[:, :2])
        self.z0_v = self.S["msh"].geometry.x[:, 1].copy()
        self.z0_p = self.S["mshs"].geometry.x[:, 1].copy()

    def solve(self, rho, L):
        S = self.S
        S["msh"].geometry.x[:, 1] = zmap(self.z0_v, L)
        S["mshs"].geometry.x[:, 1] = zmap(self.z0_p, L)
        t0 = time.perf_counter()
        msh, V = S["msh"], S["V"]
        sig = cell_sigma(msh, rho)
        u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
        rr = ufl.SpatialCoordinate(msh)[0]
        a = sig * ufl.inner(ufl.grad(u), ufl.grad(w)) * rr * ufl.dx
        rhs = fem.Constant(msh, 0.0) * w * rr * ufl.dx
        bcs = [fem.dirichletbc(fem.Constant(msh, VOLT), S["el"], V), fem.dirichletbc(fem.Constant(msh, 0.0), S["gr"], V)]
        uh = LinearProblem(a, rhs, bcs=bcs, petsc_options_prefix="e3hp_", petsc_options=PETSC).solve()
        uh = uh[0] if isinstance(uh, tuple) else uh
        energy = fem.assemble_scalar(fem.form(2 * np.pi * sig * ufl.inner(ufl.grad(uh), ufl.grad(uh)) * rr * ufl.dx))
        t_primal = time.perf_counter() - t0

        t0 = time.perf_counter()
        mshs, W = S["mshs"], S["W"]
        inv_sig = cell_sigma(mshs, rho)
        inv_sig.x.array[:] = 1.0 / inv_sig.x.array
        psi, q = ufl.TrialFunction(W), ufl.TestFunction(W)
        s = ufl.SpatialCoordinate(mshs)[0]
        form = inv_sig * (psi.dx(1) * q.dx(1) / s + 4 * psi.dx(0) * q.dx(0)) * ufl.dx(
            metadata={"quadrature_degree": 2 * p3.P + 6})
        rhs = fem.Constant(mshs, 0.0) * q * ufl.dx
        g = fem.Function(W)
        g.x.array[S["shaft"]] = 1.0
        bc = fem.dirichletbc(g, np.concatenate([S["axis"], S["shaft"]]))
        psi1 = LinearProblem(form, rhs, bcs=[bc], petsc_options_prefix="e3hd_", petsc_options=PETSC).solve()
        psi1 = psi1[0] if isinstance(psi1, tuple) else psi1
        A1 = float(fem.assemble_scalar(fem.form(ufl.replace(form, {psi: psi1, q: psi1}))))
        c = 2 * VOLT / A1
        psi_vec = c * psi1.x.array
        psi_vec[S["axis"]] = 0.0
        psi_vec[S["shaft"]] = c
        t_dual = time.perf_counter() - t0
        return dict(v=uh.x.array.copy(), psi=psi_vec, conductance=float(energy) / VOLT**2,
                    dual_conductance=2 * np.pi * c / VOLT, psi_shaft=c, primal_s=t_primal, dual_s=t_dual)


def cmd_solve(jobs):
    DATA.mkdir(exist_ok=True)
    sets = json.loads((E3C / "samples.json").read_text())
    if not jobs:
        jobs = [f"{name}:{k}" for name, pts in sets.items() for k in range(len(pts))]
    solver = Solver()
    for job in jobs:
        name, k = job.split(":")
        k = int(k)
        out = DATA / f"{name}_{k:03d}.npz"
        if out.exists():
            continue
        rho, L = sets[name][k]
        res = solver.solve(rho, L)
        ref = np.load(E3C / "data" / f"{name}_{k:03d}.npz")
        np.savez(out, rho=rho, L=L, **res)
        zt = 0.5 * (float(ref["Z_lo"]) + float(ref["Z_hi"]))
        print(f"{name} {k}: rho {rho:.3f} L {L * 1e3:.3f} mm; Z primal {1 / res['conductance']:.6f}, "
              f"dual {1 / res['dual_conductance']:.6f}, e3c reference {zt:.6f} ohm; "
              f"{res['primal_s']:.1f} + {res['dual_s']:.1f} s", flush=True)


def cmd_stiffness():
    """Unweighted band pieces of K_v (2 pi int v_r w_r r, 2 pi int v_z w_z r) and K_psi
    (pi int 4 psi_s q_s, pi int psi_z q_z / s, quadrature degree 2p + 6 as the dual solve),
    reference geometry, no boundary conditions."""
    S = setup()
    m = np.load(HERE / "mesh.npz")
    assert np.array_equal(m["vert_v"], S["msh"].geometry.x[:, :2])
    out = {}
    t0 = time.perf_counter()
    for name, msh, V in (("v", S["msh"], S["V"]), ("psi", S["mshs"], S["W"])):
        D = fem.functionspace(msh, ("DG", 0))
        x = msh.geometry.x
        zmid = x[msh.geometry.dofmaps[0], 1].mean(1)
        bands = {"t": zmid < 0, "l": (zmid > 0) & (zmid < L0), "u": zmid > L0}
        assert sum(b.sum() for b in bands.values()) == len(zmid)
        u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
        x0 = ufl.SpatialCoordinate(msh)[0]
        for b, sel in bands.items():
            ind = fem.Function(D)
            ind.x.array[D.dofmap.list[:, 0]] = sel.astype(float)
            if name == "v":
                forms = {"r": 2 * np.pi * ind * u.dx(0) * w.dx(0) * x0 * ufl.dx,
                         "z": 2 * np.pi * ind * u.dx(1) * w.dx(1) * x0 * ufl.dx}
            else:
                dxq = ufl.dx(metadata={"quadrature_degree": 2 * p3.P + 6})
                forms = {"r": np.pi * ind * 4 * u.dx(0) * w.dx(0) * dxq,
                         "z": np.pi * ind * u.dx(1) * w.dx(1) / x0 * dxq}
            for d, a in forms.items():
                M = fem.assemble_matrix(fem.form(a))  # MatrixCSR (no scipy in this environment)
                n = V.dofmap.index_map.size_local
                assert V.dofmap.index_map.num_ghosts == 0 and M.block_size == [1, 1]
                indptr = M.indptr[:n + 1].copy()
                key = f"{name}_{d}{b}"
                out.update({f"{key}_data": M.data[:indptr[-1]].copy(), f"{key}_indices": M.indices[:indptr[-1]].copy(),
                            f"{key}_indptr": indptr, f"{key}_shape": np.array([n, n])})
                print(key, n, int(indptr[-1]), flush=True)
    (HERE / "cache").mkdir(exist_ok=True)
    np.savez(HERE / "cache" / "K.npz", **out)
    print(f"stiffness pieces written, {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "stiffness":
        cmd_stiffness()
    elif args[0] == "mesh":
        cmd_mesh(float(args[1]) * 1e-3 if len(args) > 1 else 0.25e-3, float(args[2]) * 1e-6 if len(args) > 2 else 1e-9)
    else:
        cmd_solve(args[1:])
