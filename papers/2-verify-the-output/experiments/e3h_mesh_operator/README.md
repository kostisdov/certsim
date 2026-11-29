# E3h: operator outputs on a graded triangle mesh (Stages 0, 1 and 2)

E3c's neural operator writes free nodal values on the certificate grid, a tensor
grid graded to 1 nm whose thin cells (more than 9 000 thinner than 10 nm) span the
whole domain; its certified intervals are uninformative (widths of 10^3). The
design (`results/scratch/e3h_design.md`) proposes to keep the operator's index grid
as a latent grid and to output on a triangle mesh whose thin cells sit only at
the electrode corners, then certify through the existing checker by evaluating
the triangle fields at the certificate nodes (the transfer route). This folder
contains Stage 0 (does the mesh help, without training?) and Stage 1 (mesh,
maps, data, float64 evaluator, validation), in which no network was trained,
and Stage 2 (the operator trained through the map with an energy loss; at the
end of this file).

Same family, members and admissibility as E3c: rho in [1.7, 3.75], L in
[2.5, 3.5] mm, 64 training, 24 calibration, 12 in-range and 8 out-of-range test
members (`../e3c_operator/samples.json`); boundary values imposed exactly
(`certify_operator.admissible` on the tensor grid, `Mesh.admissible_tri` on the
triangles: electrode and ground values of v, psi = 0 on the axis and the mean of
the shaft values on the shaft).

## Files and commands

| Step | Environment | Script | Output |
|---|---|---|---|
| Mesh, dofs, location of the certificate nodes | FEniCSx (pixi of ../e1_fenicsx) | `fem.py mesh` | `mesh.npz`, `locate.npz`, `mesh_stats.json` |
| Primal and dual solves, 108 members | FEniCSx | `fem.py solve` | `data/<set>_<k>.npz` |
| Maps P (latent -> triangles), T (triangles -> certificate nodes) | certsim (uv) | `maps.py` | `cache/maps_P.npz`, `cache/maps_T.npz`, `results/mesh.json` |
| Validation of the evaluator and the transfer route | certsim | `validate.py` | `results/validate.json` |
| Stage 0: e3c error statistics | certsim | `stage0.py stats` | `results/stage0_stats.json` |
| Stage 0: perturbed fields, certified | certsim | `stage0.py run 0,3,4,6 2` | `results/stage0.json` |
| Stage 0: width against noise level | certsim | `stage0_sweep.py 0` | `results/stage0_sweep.json` |
| Stage 0: one field from the operator, the other from FEniCSx | certsim | `stage0_split.py` | `results/stage0_split.json` |
| Stage 0 summary table | certsim | `stage0_table.py` | `results/stage0_summary.json` |
| Stage 2: band pieces of the P3 stiffness matrices K_v, K_psi | FEniCSx | `fem.py stiffness` | `cache/K.npz` |
| Stage 2: checks of K, starting loss | certsim | `stage2_kcheck.py` | `results/stage2_kcheck.json` |
| Stage 2: gradient check of the training path | PyTorch (uv, ../e3b_fno) | `stage2_gradcheck.py` | `results/stage2/gradcheck.json` |
| Stage 2: training | PyTorch | `train_tri.py` | `results/stage2/weights/*.pt`, `results/stage2/train_<tag>.json` |
| Stage 2: evaluation, 20 test members | PyTorch + certsim | `evaluate_stage2.py` | `results/stage2/runs/<variant>/<member>.json` (+ `.npz` fields) |
| Stage 2: summary, loss against width | any | `stage2_table.py` | `results/stage2.json` |
| Stage 2: where the error energy sits | certsim | `stage2_diag.py` | `results/stage2_diag.json` |

```
pixi run --manifest-path ../e1_fenicsx/pixi.toml python fem.py mesh          # 5 s
pixi run --manifest-path ../e1_fenicsx/pixi.toml python fem.py solve         # 108 members, 78 s, one process
uv run --project ../../../.. python maps.py
uv run --project ../../../.. python validate.py                              # 2 min
uv run --project ../../../.. python stage0.py stats
uv run --project ../../../.. python stage0.py run 0,3,4,6 2                  # about 20 min, one process
uv run --project ../../../.. python stage0_sweep.py 0
uv run --project ../../../.. python stage0_split.py
uv run --project ../../../.. python stage0_table.py
```

`p3.py` (plain numpy, used on both sides) holds the cubic Lagrange triangle
(equispaced nodes; the dof order is recovered from FEniCSx's dof coordinates, so
nothing depends on its numbering), the evaluation matrices and the float64
energies. `hcommon.py` holds the maps, admissibility, the rigorous certificate
(`fast_check` on the transferred fields) and the float64 evaluator. `data/`,
`cache/`, `logs/` and the `.npz` files are not tracked.

## Stage 1: mesh, maps and data

**Mesh** (`fem.py mesh`): gmsh, the geometry and size field of
`../e1_fenicsx/fenics_unstructured.py` (h 0.25 mm near the electrode and in the
lesion zone, growth 0.08 outside, graded as h0 + 0.25 d towards both electrode
corners, h0 = 1 nm), plus one embedded line z = L0 = 3 mm from the shaft corner
to the outer wall, so that E3c's piecewise-affine z-map (`common.grid_for`) is
affine on every triangle.

| | Value |
|---|---|
| Triangles / cubic dofs per field | 12 911 / 58 639 |
| Smallest edge | 0.94 nm |
| Largest edge | 6.7 mm |
| Largest aspect ratio (longest edge / (2 sqrt 3 inradius); 1 = equilateral) | 1.80 (99th percentile 1.40) |
| Triangles smaller than 10 nm / 1 um | 452 / 1 870, all within 49 nm / 4.7 um of a corner |
| Certificate grid, for comparison (E3c) | 45 416 active cells, 9 157 thinner than 10 nm, aspect up to 3.3e6 |

The stream function lives on the same triangles with vertices mapped r -> s = r^2
(straight edges in (s, z)); no triangle inverts under the map. Both fields use
cubic Lagrange elements.

**Varying L.** Every member's meshes are the reference meshes with vertex z mapped
as `grid_for` maps grid lines. Because the map is affine on every triangle and on
every certificate cell, local coordinates do not change with L, so both maps
below are member-independent (computed once in the reference geometry). Both rho
and L vary, as in E3c.

**Maps.** T_v, T_psi evaluate a triangle field exactly at the 410 248 active
certificate nodes (v nodes in (r, z), psi nodes equispaced in s as the checker
reads them). FEniCSx's collision search accepts points within an absolute
tolerance that is large in s-units, so its cell is only a starting point;
`p3.locate_refine` walks to the vertex-neighbour that contains the point; every
node then lies in its triangle to within 4e-16 in barycentric coordinates. P_v,
P_psi interpolate from the E3c index grid (997 x 508 nodes) to the triangle dofs,
bilinearly on the node lattice, in (r, z) for v and (s, z) for psi; this is the
output map used for (d) below. Rows of P and T sum to one.

**Data** (`fem.py solve`): for every member, the primal problem (P3, (r, z),
MUMPS) and the dual problem (complementary energy for psi on the (s, z) mesh,
psi = 0 on the axis, 1 on the shaft, rescaled to the optimal shaft value, as
`../e1_fenicsx/fenics_dual.py`; FEniCSx quadrature degree 2p + 6 = 12, inexact for
the 1/s weight). Stored in float64: dof vectors of v and psi, FEniCSx's primal and
dual conductances, timings. 0.34 s primal + 0.35 s dual per member (median); all
108 members in 78 s wall time, one process. In all 108 members FEniCSx's primal
impedance lies within 1.8e-8 (relative) of the E3c reference, and the float64
interval [V^2/E_v, W_F/Phi^2] overlaps E3c's rigorous reference interval.

## Stage 1: float64 evaluator and validation

The evaluator (`Mesh.evaluate`, not rigorous) computes
E_v = 2 pi int sigma |grad v|^2 r dr dz on the (r, z) triangles (collapsed Gauss
rule, exact for the degree-5 integrand up to rounding) and
W_F = pi int (psi_z^2 / s + 4 psi_s^2) / sigma ds dz on the (s, z) triangles (Duffy
rule collapsed at the vertex of smallest s, 10 x 10 points, plus recursive 4-way
splitting, depth 6, of triangles whose s-extent exceeds half their smallest s;
not exact). With Phi = 2 pi psi_shaft and <sigma grad v, F> = V Phi for admissible
fields, eta^2 = E_v + W_F - 2 V Phi, and the conductance bounds are formed as in
`checker.check` (Thomson/Dirichlet intersected with the hypercircle bounds).

(i) **Cell level, against the checker's exact element algebra** (`_Cell`, `_grad`,
`_curl` in arb), on rectangles split into two triangles, with random fields of
total degree <= 3 in local coordinates (v in (r, z), psi in (s, z); psi = s q on
the axis cell):

| Cell | E_v, relative difference | W_F, relative difference |
|---|---|---|
| generic (r 2 - 2.5 mm) | 0 | 1.3e-15 |
| 1 nm thin in r, at r = a | 5.0e-16 | 3.8e-11 |
| 1 nm thin in z | 2.4e-15 | 1.5e-15 |
| near the axis, thick (r 0.1 - 1.1 mm) | 5.6e-16 | 2.2e-13 (1.2e-14 with 20 points, depth 8) |
| far field (r 20 - 28 mm) | 1.1e-15 | 4.2e-16 |
| on the axis (r 0 - 0.25 mm) | 1.8e-16 | 4.9e-16 |

The 3.8e-11 in the 1 nm cell at r = a does not shrink with more quadrature
points: it is the rounding of the vertex coordinates s = r^2 in float64
(s = 1.6e-6 m^2, cell width 2.5e-12 m^2), a limit of storing the (s, z) mesh in
floats, not of the quadrature.

(ii) **Galerkin identity**, all 108 members: E_v of FEniCSx's potential equals
FEniCSx's own conductance (assembled by FEniCSx) to 2.9e-14 at most. On the dual
side Phi^2 / W_F equals FEniCSx's dual conductance to 9.8e-13 at most (median
6.8e-13; FEniCSx's degree-12 quadrature of the 1/s term is the less accurate of
the two). Refining the evaluator's quadrature (16 points, depth 9) changes W_F by
8e-15 and eta^2 by 3e-7 (relative; eta^2 is a difference of numbers 3e7 times
larger). Native float64 width of the FEniCSx pairs: 2.7e-8 - 3.9e-8 over the 108
members.

(iii) **Transfer route against the native float64 interval** (20 test members):
every transfer-route interval (rigorous, `fast_check`) contains E3c's reference
interval, with width 2.5e-8 - 2.9e-8 in range (eta 1.4e-5 - 1.8e-5) and 2.4e-8 -
3.5e-8 out of range. **The design's check "transfer interval at least as wide as
the native one" fails on all 20 members:** the transfer interval lies inside the
native one and is 8 - 13% narrower. Both end points move inwards: the cubic
tensor interpolant of FEniCSx's fields on the (much finer near the electrode)
certificate grid has a lower Dirichlet energy, and a lower complementary energy,
than the Galerkin fields themselves; both are admissible, so both intervals are
valid, and nothing requires the transfer to lose. The check as stated is not a
property of the method; containment of the reference is what was verified. The
largest difference between the transferred potential and E3c's reference
potential at the certificate nodes is 1.0e-5 - 1.2e-5 V.

Timings (median, one process): transfer of both fields 0.04 s, `fast_check`
1.5 s, float64 evaluator 0.10 s; building T (point location and walk) 2.4 s once.

## Stage 0: is E3c's failure geometric?

### The operator's errors (`stage0.py stats`)

Nodal errors of E3c's operator trained with the nodal loss (boundary values
imposed), over the free active nodes of the 12 in-range tests (4.9 million values
per field):

| Field | RMS | median abs | 99th pct abs | max abs | scale |
|---|---|---|---|---|---|
| v | 8.2e-4 V | 4.2e-4 V | 2.8e-3 V | 9.6e-3 V | electrode at 1 V |
| psi | 1.35e-6 | 6.7e-7 | 4.3e-6 | 3.3e-5 | shaft value 1.2e-3 - 2.1e-3 |

(Member 0 alone: median 3.6e-4 V, as reported in E3c.) Normalized variogram
gamma(d) / var of the error, from node pairs along grid lines at index lags 1 -
512, binned by physical distance:

| d | < 10 nm | 0.1 - 1 um | 1 - 10 um | 30 - 100 um | 0.1 - 0.3 mm | 0.3 - 1 mm | 1 - 3 mm | 3 - 10 mm | 1 - 3 cm | > 3 cm |
|---|---|---|---|---|---|---|---|---|---|---|
| v | 0.083 | 0.066 | 0.098 | 0.20 | 0.42 | 0.78 | 0.69 | 0.63 | 0.68 | 1.0 |
| psi | 0.064 | 0.054 | 0.079 | 0.096 | 0.21 | 0.38 | 0.49 | 0.56 | 0.62 | 0.99 |

So about 8% (v) and 6% (psi) of the error variance is white down to 1 nm (nodes
1 - 10 nm apart differ by 0.4 times the RMS), and the rest is correlated over
roughly 0.3 - 1 mm (v) and several mm (psi). Noise models below: white at the
full RMS (a, b), correlated with Gaussian covariance and 1/e length 1 mm or 0.3 mm
at the full RMS (c), and a mixture (e) with the measured white fraction plus
correlation over 0.5 mm, the closest of the three to the measured error. The same
RMS is used per node on both discretizations; the pooled RMS is dominated by the
tensor grid's graded node clusters near the electrode, so on the triangles
(nodes spread over the domain) the models are pessimistic in the far field.

### Results

In-range test members 0, 3, 4, 6; noise rows with two seeds each (n = 8).
"Certified width" is (Z_hi - Z_lo) / Z_true from `fast_check` on the tensor
fields (for triangle fields: after the transfer route), as in E3c; the last
numeric column is the non-rigorous float64 interval on the triangles themselves.
Every interval contains the reference impedance (all 108 rows).

| Case | n | Certified width | eta | float64 width on triangles |
|---|---|---|---|---|
| reference fields (E3c, float32), tensor | 4 | 3.0e-6 - 4.2e-6 | 1.5e-4 - 2.3e-4 | |
| FEniCSx P3, triangles -> transfer | 4 | 2.5e-8 - 2.9e-8 | 1.4e-5 - 1.8e-5 | 2.7e-8 - 3.2e-8 |
| (a) white, tensor | 8 | 3.9e4 - 7.7e4 | 42 - 50 | |
| (b) white, triangles | 8 | 0.50 - 0.84 | 0.081 - 0.085 | 0.67 - 1.1 |
| (e) mixture, tensor | 8 | 2.7e3 - 5.5e3 | 12 - 14 | |
| (e) mixture, triangles | 8 | 0.14 - 0.20 | 0.040 - 0.045 | 0.17 - 0.25 |
| (c) correlated 1 mm, tensor | 8 | 1.3e2 - 4.5e2 | 1.3 - 1.8 | |
| (c') correlated 1 mm, tensor, tapered to 0 within 0.25 mm of the catheter | 8 | 0.16 - 0.29 | 0.041 - 0.048 | |
| (c) correlated 1 mm, triangles | 8 | 0.061 - 0.091 | 0.025 - 0.032 | 0.067 - 0.10 |
| (c) correlated 0.3 mm, tensor | 8 | 1.8e2 - 8.7e2 | 1.6 - 2.6 | |
| (c') correlated 0.3 mm, tensor, tapered | 8 | 0.39 - 0.63 | 0.069 - 0.085 | |
| (c) correlated 0.3 mm, triangles | 8 | 0.15 - 0.21 | 0.041 - 0.049 | 0.18 - 0.25 |
| (d) E3c operator, nodal loss, tensor (E3c's own certificate) | 4 | 1.0e3 - 3.5e3 | 3.0 - 6.8 | |
| (f) same, reference values within 10 um of electrode and shaft | 4 | 5.0 - 17 | 0.46 - 0.96 | |
| (f) same, reference values within 10 um of every graded line | 4 | 0.99 - 1.6 | 0.12 - 0.18 | |
| **(d) E3c operator, nodal loss -> P -> triangles** | 4 | **0.041 - 0.051** | 0.018 - 0.026 | 0.044 - 0.052 |
| (d) E3c operator, energy loss, tensor | 4 | 1.3e2 - 2.2e2 | 0.80 - 1.1 | |
| (d) E3c operator, energy loss -> P -> triangles | 4 | 5.4 - 8.6 | 0.50 - 0.62 | 5.6 - 8.8 |
| (d) reference fields -> P -> triangles (floor of the map P) | 4 | 6.6e-6 - 7.3e-6 | 2.3e-4 - 2.9e-4 | 8.1e-6 - 9.0e-6 |

The operator's tensor widths reproduce E3c's (1 004, 2 979, 3 478, 2 346 on these
members).

Which field limits the operator on the triangles (`stage0_split.py`: one field
from the operator through P, the other from FEniCSx): operator potential alone
1.3% - 2.1%, operator stream function alone 2.1% - 3.7%; both together 4.1% -
5.1%. Neither field alone reaches 1%.

Width against the noise level on the triangles (`stage0_sweep.py`, member 0, one
seed, noise scaled by a factor of the E3c RMS; transfer route, rigorous):

| Factor of the E3c RMS | 1 | 0.3 | 0.1 | 0.03 |
|---|---|---|---|---|
| white | 0.77 | 7.4e-2 | 8.3e-3 | 7.5e-4 |
| mixture | 0.19 | 1.8e-2 | 2.0e-3 | 1.8e-4 |
| correlated 1 mm | 7.4e-2 | 7.0e-3 | 7.8e-4 | 7.1e-5 |

The width scales as the square of the noise level, as expected for an energy
error; 1% needs about 0.11 (white), 0.23 (mixture) or 0.37 (correlated) times the
E3c RMS on this mesh.

## Interpretation

1. **The tensor grid's thin cells explain almost all of E3c's failure.** The same
   operator predictions, sampled at the triangle dofs by a fixed bilinear map and
   certified through the transfer route, give widths of 4.1% - 5.1% instead of
   10^3 - 3.5 x 10^3, and eta of 0.018 - 0.026 instead of 3 - 6.8. Every noise
   model shows the same gap: two to five orders of magnitude between the tensor
   grid and the triangles at the same nodal noise level.

2. **The dominant mechanism is the boundary, not the interior.** Replacing the
   operator's values by reference values on the nodes within 10 um of the
   electrode and shaft (where exactly imposed boundary values meet cells 1 nm
   thick, along the full 50 mm of the r = a line) narrows E3c's widths from 10^3
   to 5 - 17; doing the same within 10 um of every graded line takes them to
   1 - 1.6. Smooth noise behaves the same way: correlated over 1 mm it gives
   widths of 10^2 on the tensor grid, but 0.16 - 0.29 once tapered to zero near
   the catheter. E3c's explanation (free nodal values across thin cells) is
   right, but the larger part comes from the cells next to the electrode and
   shaft, where the network has to match an exact boundary value 1 nm away;
   interior thin cells contribute the next factor of 5 - 10.

3. **On the triangles, accuracy is the limit, and E3c's accuracy is not enough
   for 1%.** No perturbation at E3c's error level reaches 1% on this mesh: white
   0.50 - 0.84, measured-like mixture 0.14 - 0.20, correlated 1 mm 0.061 - 0.091,
   and the operator's own predictions 0.041 - 0.051 (better than the noise models,
   because the pooled RMS is weighted towards the graded node clusters near the
   electrode, where the errors are largest, while the triangle dofs are spread over
   the domain). By the sweep, an operator would need an error energy about 4 - 5
   times smaller than this one's (nodal errors about 2 times smaller, if they
   keep the same structure) for 1%. The design's guesses (about 10% white, about
   0.5% correlated) were optimistic for the correlated case: 6 - 9% at 1 mm.

4. **The energy-loss operator gets worse on the triangles (5.4 - 8.6).** Its
   fine-tuning traded nodal accuracy for consistency across thin cells: its nodal
   errors are about 100 times larger than the nodal-loss operator's (RMS of v
   9e-2 V against 8e-4 V on members 0 and 3; its shaft value of psi is off by about
   half). That consistency is worth nothing on a mesh without thin cells.

5. **Stage 1 infrastructure works.** The triangle data cost 0.7 s per member and
   certify to 2.5e-8 - 2.9e-8 through the transfer route, 100 times narrower than
   E3c's float32 references (3e-6 - 4.2e-6); the float64 evaluator agrees with the
   checker's exact cell algebra to 1e-13 (one 4e-11 case explained by the float
   storage of s) and with FEniCSx's own energies to 1e-12.

### What Stage 0 can and cannot conclude

It shows that the output geometry, not the operator family, is what makes E3c's
certificates uninformative: the same network, with no retraining, goes from 10^3
to about 5% once its fields are expressed on a mesh whose thin cells sit only at
the corners. It also shows that at E3c's accuracy the transfer route does not
reach 1%. It cannot say whether training through the map P (nodal, then energy
loss on the triangles, Stage 2) will lower the error enough, by the factor of
about 2 in nodal error the sweep asks for: the noise models are synthetic
(Gaussian, stationary, the same RMS everywhere), the operator's errors were
shaped by a loss on a different grid, and four members with two seeds is a small
sample. A negative Stage 2 would still not be conclusive about the approach,
since the operator architecture and data are unchanged from E3c.

## Caveats

- **Not rigorous:** the "float64 on triangles" column and every eta or width
  from `Mesh.evaluate`. The 1/s integral is computed by quadrature (Duffy rule and
  splitting near the axis), checked for convergence and against the checker on
  single cells, not bounded. All widths called "certified" come from `fast_check`
  on the transferred tensor fields.
- What the transfer route certifies is the cubic tensor interpolant of the
  triangle fields on the certificate grid, not the triangle fields themselves; for
  FEniCSx's fields the two intervals differ by about 10% (validation iii), for the
  perturbed fields by 5 - 30% (the transfer is narrower in every row here).
- Validation (iii) as written in the design ("transfer interval at least as wide
  as native") does not hold: on all 20 test members the transfer interval lies
  inside the native one. It is not a property the method needs; both intervals
  contain the reference.
- The noise RMS is pooled over the tensor grid's free nodes (mostly in graded
  clusters near the electrode) and applied uniformly on both discretizations; the
  correlated noise is a random-Fourier-feature Gaussian field (2 000 features) in
  physical (r, z), also for psi; the variogram is pooled over positions and only
  along grid lines.
- The output map P is bilinear on the node lattice; the operator was trained for
  the tensor grid, not through P. A different map (e.g. the cubic tensor
  interpolant) would sample slightly differently; P's own floor on reference
  fields is 6.6e-6 - 7.3e-6, far below the effects measured.
- The (s, z) mesh is the image of the (r, z) triangles with straight edges; its
  aspect ratios are not meaningful (mixed units), and vertex coordinates s = r^2
  are rounded in float64 (4e-11 relative effect on a 1 nm cell's W_F).
- One mesh (h 0.25 mm, h0 1 nm); the triangle-side numbers depend on the number
  of dofs (white-noise energy grows with it).
- Stage 0 covers four of the 12 in-range members and no out-of-range member.

## Not done (scope cut)

The alternative 1/s treatment ("1/s split" or FEniCSx quadrature 2p + 6 vs
2p + 12 as the evaluator). (Stage 0 (d) on all 20 test members, the export of
K_v, K_psi and Stage 2 training were done in Stage 2, below.)

## Stage 2: the operator trained through the map P

### What was run

```
pixi run --manifest-path ../e1_fenicsx/pixi.toml python fem.py stiffness            # 2 s
uv run --project ../../../.. python stage2_kcheck.py
uv run --project ../e3b_fno python stage2_gradcheck.py
uv run --project ../e3b_fno python train_tri.py energy 1 1e-4 pilot_1e-4 16          # pilots, 16 steps each
uv run --project ../e3b_fno python train_tri.py energy 1 3e-5 pilot_3e-5 16          #   (also 1e-5)
uv run --project ../e3b_fno python train_tri.py energy 140 3e-5 energy               # 1 h 54 min GPU
uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python evaluate_stage2.py \
    untrained=e3c trained=results/stage2/weights/energy_best.pt
uv run --project ../../../.. python stage2_table.py
uv run --project ../../../.. python stage2_diag.py
uv run --project ../e3b_fno python train_tri.py energy 40 1e-5 energy_restart 0 \
    results/stage2/weights/energy_best.pt                                            # convergence test, 33 min GPU
```

**Network** (`train_tri.py`). E3c's FNO (same architecture, inputs and
standardization; 2.57 M parameters) on its latent index grid (997 x 508), started
from `operator.pt` (nodal loss). Its two output channels, in physical units, go
to the CPU (`.cpu()` then `.double()`, as in E3f), through the fixed sparse maps
P_v, P_psi (bilinear, Stage 1) onto the 58 639 cubic dofs of each field, and the
boundary values are imposed inside the forward pass (v = 1 V on the electrode,
0 on the ground; psi = 0 on the axis and the mean of its shaft values on the
shaft). Nothing after the network is trainable.

**Loss.** Only the energy loss was used; the nodal phase on the triangle dofs
was skipped (the network starts from E3c's nodal weights):

    loss = e_v^T K_v e_v / E_v* + e_psi^T K_psi e_psi / W_F*

with e the difference from the member's FEniCSx P3 pair and K_v, K_psi the
FEniCSx P3 stiffness matrices of the primal form and of the dual
(complementary-energy) form, the latter with FEniCSx's quadrature (degree 12) for
the 1/s term. `fem.py stiffness` exports them once, in the reference geometry, in
pieces per band (tissue; blood below and above z = L0) and per derivative
direction; a member's matrices are a combination with coefficients in rho and L,
since the z-map is affine with a constant factor on each band
(`stage2common.Stiffness`). For admissible fields and the FEniCSx pair (whose
shaft value of psi is optimal), Galerkin orthogonality makes this loss exactly
eta^2 / (V^2 G) minus the FEniCSx pair's own (1e-15), up to FEniCSx's quadrature
of the 1/s term: the quantity the certificate measures, in the solver's norms.

**Checks before training.** `stage2_kcheck.py`, all 108 members: v*^T K_v v*
equals FEniCSx's conductance to 1.2e-13 and psi*^T K_psi psi* equals V^2 times its
dual conductance to 7.0e-13 (relative); K v* and K psi* vanish on the free dofs
to 5e-12 of their largest entry; the shaft rows of K psi* sum to 2 pi V to 2e-12
(optimality of the shaft value). `stage2_gradcheck.py`: the autograd directional
derivative of the whole path (output -> P -> boundary values -> energy + nodal
loss) agrees with central differences to 2e-13 - 9e-13 at step 1 and 2e-11 at
step 0.1 (3 random directions; the loss is quadratic, the rest is rounding); the
head's output is identical from MPS and from the CPU.

**Training.** The 64 training members only; Adam, batch 2, cosine schedule. The
24 calibration members are evaluated after every epoch and the weights with the
lowest mean calibration loss are kept (`energy_best.pt`: epoch 136 of 140, equal
to the last to 3 digits); the test members were not used before the evaluation.
Learning rate from 16-step pilots: 1e-4 jumped from 0.056 to 0.18 - 0.20 within
four steps; 3e-5 and 1e-5 were stable and indistinguishable over 16 steps; 3e-5
was used. 48 - 49 s per epoch (FNO on the GPU, MPS; P and the loss on the CPU,
float64).

Training curve (mean relative energy errors, i.e. the loss; calibration = 24
members):

| Epoch | train | calib | calib v | calib psi | calib max | calib nodal MSE (standardized) |
|---|---|---|---|---|---|---|
| start (E3c weights) | | 0.0408 | 0.0131 | 0.0278 | 0.082 | 5.1e-6 |
| 0 | 0.0309 | 0.0252 | 0.0104 | 0.0148 | 0.057 | 1.0e-5 |
| 9 | 0.0196 | 0.0175 | 0.0085 | 0.0090 | 0.030 | 6.3e-5 |
| 19 | 0.0169 | 0.0164 | 0.0082 | 0.0082 | 0.032 | 8.2e-5 |
| 39 | 0.0145 | 0.0139 | 0.0072 | 0.0067 | 0.025 | 9.8e-5 |
| 59 | 0.0130 | 0.0125 | 0.0066 | 0.0058 | 0.021 | 9.8e-5 |
| 99 | 0.0117 | 0.0118 | 0.0064 | 0.0054 | 0.018 | 9.7e-5 |
| 139 | 0.0114 | 0.0115 | 0.0062 | 0.0052 | 0.018 | 9.3e-5 |

The loss fell by a factor of 3.6, most of it in the first 40 epochs; over the
last 40 epochs (learning rate decaying to zero) it moved by 3%. Training and
calibration losses stay equal (no overfitting). The nodal error grows 18-fold
while the energy error falls, but stays bounded (E3c's tensor-grid energy loss
let it grow 100-fold and lost the shaft value of psi).

**Convergence test** (decided after the main run's test evaluation had shown
the criterion missed; see caveats): one more cosine cycle from `energy_best.pt`,
40 epochs at 1e-5. Calibration loss 0.01148 -> 0.01112 (best at epoch 35 of 40;
max over members 0.0183 -> 0.0174), training loss 0.01136 -> 0.01101. It is
evaluated below as "restart". GPU time in total: 1 h 54 min main run, 33 min
restart, about 5 min for pilots and evaluations (2 h 33 min).

### Results on the test members (`evaluate_stage2.py`, `stage2_table.py`)

"untrained" = E3c's `operator.pt` through P with boundary values (Stage 0 (d),
now on all 20 members; its fresh predictions equal E3c's `predictions.npz` to
6e-8); "trained" = `energy_best.pt` (main run); "restart" =
`energy_restart_best.pt` (the convergence test above). Certified width = (Z_hi - Z_lo) / Z_true from
`fast_check` on the transferred fields (rigorous); "float64" = the native interval
on the triangles (`Mesh.evaluate`, not rigorous); Z_true = midpoint of E3c's
rigorous reference interval (width 3e-6 - 4e-6). Every interval, rigorous and
float64, contains Z_true (60 of 60 rows).

In range, against the pre-registered criterion:

| | untrained | trained | restart |
|---|---|---|---|
| (a) certified width < 1% | 0 of 12 | 5 of 12 (not met) | 6 of 12 (not met) |
| certified width, min / median / max | 2.8% / 3.9% / 5.1% | 0.89% / 1.02% / 1.37% | 0.87% / 0.99% / 1.31% |
| eta, min / median / max | 0.017 / 0.019 / 0.026 | 0.0090 / 0.0101 / 0.0131 | 0.0089 / 0.0100 / 0.0127 |
| float64 width on the triangles (not rigorous) | 2.9% - 5.2% | 0.98% - 1.47% | 0.96% - 1.41% |
| relative energy error v / psi (median; the loss is their sum) | 0.0124 / 0.0250 | 0.0061 / 0.0051 | 0.0060 / 0.0049 |
| contains Z_true | 12 of 12 | 12 of 12 | 12 of 12 |
| (b) forward: network + P + boundary values (median; max) | 0.275 s | 0.275 s (0.277 s) | 0.275 s (0.275 s) |
| of which P + boundary values | 0.4 ms | 0.4 ms | 0.4 ms |
| transfer T + boundary values on the certificate grid; `fast_check` | 0.022 s; 1.05 s | 0.022 s; 1.05 s | 0.022 s; 1.04 s |

Baselines: CG + p-multigrid from zero to 1% on the tensor grid, 1.20 s median
(1.16 - 1.29 s; E3e's runs as quoted by E3f; assembly, 1.25 s, excluded);
FEniCSx's own primal + dual solve on this triangle mesh (LinearProblem with
MUMPS, assembly included, Stage 1 timings), 0.69 s median (0.65 - 0.94 s, and
one outlier of 5.9 s on test_in_000, see caveats). Both solvers
deliver far more than 1%: CG certifies 1.4e-5 in its 1.2 s, the FEniCSx pair
2.5e-8 - 2.9e-8 through the transfer route.

Per member (in range):

| member | rho | L (mm) | untrained | trained | eta | float64 | energy v | energy psi | restart |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.91 | 3.32 | 4.5% | 1.01% | 0.0091 | 1.10% | 6.2e-3 | 4.8e-3 | **0.98%** |
| 1 | 2.92 | 3.29 | 3.3% | **0.90%** | 0.0102 | 0.98% | 5.4e-3 | 4.5e-3 | **0.88%** |
| 2 | 1.98 | 3.30 | 4.2% | **0.97%** | 0.0090 | 1.06% | 5.9e-3 | 4.7e-3 | **0.95%** |
| 3 | 1.98 | 2.58 | 4.1% | 1.26% | 0.0097 | 1.35% | 7.0e-3 | 6.6e-3 | 1.22% |
| 4 | 3.34 | 3.36 | 5.1% | 1.24% | 0.0128 | 1.33% | 7.1e-3 | 6.4e-3 | 1.18% |
| 5 | 3.40 | 2.97 | 3.6% | **0.97%** | 0.0111 | 1.06% | 5.7e-3 | 4.9e-3 | **0.94%** |
| 6 | 2.11 | 2.51 | 4.3% | 1.37% | 0.0104 | 1.47% | 7.6e-3 | 7.2e-3 | 1.31% |
| 7 | 2.83 | 3.22 | 3.2% | **0.89%** | 0.0100 | 0.98% | 5.4e-3 | 4.5e-3 | **0.87%** |
| 8 | 3.29 | 2.78 | 2.8% | **0.94%** | 0.0105 | 1.02% | 5.5e-3 | 4.8e-3 | **0.92%** |
| 9 | 2.02 | 3.14 | 3.7% | 1.03% | 0.0093 | 1.12% | 6.0e-3 | 5.3e-3 | 1.004% |
| 10 | 3.21 | 3.46 | 4.6% | 1.31% | 0.0131 | 1.41% | 7.3e-3 | 6.9e-3 | 1.24% |
| 11 | 1.92 | 2.98 | 3.6% | 1.10% | 0.0093 | 1.19% | 6.3e-3 | 5.7e-3 | 1.07% |

Training narrows the in-range widths by a factor of 3.0 - 4.4 (median 3.6); the
restart cycle narrows them by a further 2 - 4% per member (member 0 moves from
1.01% to 0.98%; member 9 stays at 1.004%). The widest members sit at the edges of
the box (L = 2.5 - 2.6 mm; rho > 3.2 with L > 3.3 mm). The worst would need 1.31
times less loss to reach 1%.

Out of range (8 members; untrained -> trained certified width; all intervals
contain Z_true):

| member | rho | L (mm) | untrained | trained | energy v / psi (trained) | restart |
|---|---|---|---|---|---|---|
| 0 | 0.7 | 3.0 | 20 | 18 | 5.3 / 19 | 18 |
| 1 | 1.0 | 3.0 | 2.8 | 1.9 | 0.70 / 1.6 | 1.9 |
| 2 | 5.0 | 3.0 | 0.69 | 0.27 | 0.17 / 0.12 | 0.26 |
| 3 | 10 | 3.0 | 5.6 | 3.9 | 6.4 / 1.7 | 3.9 |
| 4 | 2.8 | 2.0 | 0.21 | 0.11 | 0.055 / 0.065 | 0.11 |
| 5 | 2.8 | 4.0 | 0.18 | 0.079 | 0.048 / 0.036 | 0.074 |
| 6 | 0.7 | 2.0 | 46 | 40 | 23 / 36 | 40 |
| 7 | 10 | 4.0 | 8.5 | 5.7 | 8.4 / 2.0 | 5.6 |

0 of 8 below 1% (all three variants). Outside the trained L range the width is 8 - 11%; outside the
rho range 27% (rho = 5) to 40 times the impedance (rho = 0.7, L = 2 mm).
Training on the range helps by a factor of 1.1 - 2.5 but does not change the
picture.

### Does the loss track the certified width?

Over the 60 evaluated rows (three variants, all 20 members), log10(certified
width) against log10(loss) has slope 0.95 (R^2 = 0.998); in range alone (36 rows,
widths 0.87% - 5%) slope 1.03, R^2 = 0.9998, and width / loss = 0.91 - 0.97. The
float64 native width is the loss itself to within 1% in range (ratio
0.99 - 1.01), as the Galerkin identity predicts (relative width ~ eta^2 / (V^2 G)
for small errors). Out of range the ratio drops to 0.43 - 0.95, because the
interval end points are no longer linear in eta^2 at widths of order one. So the
training loss is, in range, the certified width up to a factor of 0.92 that the
transfer route contributes (the transfer interval is 7 - 9% narrower than the
native one, as in Stage 1 (iii)). A target of 1% is a target of about 1.08% loss.

### Where the remaining error sits (`stage2_diag.py`)

Fraction of the error energy (median over members) by distance of the triangle
from the nearer electrode corner, next to the fraction of the field's own energy
(not rigorous; float64 per-triangle energies):

| distance | < 1 um | 1 - 10 um | 10 - 100 um | 0.1 - 1 mm | 1 - 10 mm | > 1 cm |
|---|---|---|---|---|---|---|
| field energy (v and psi alike) | 0.0002 | 0.0015 | 0.018 | 0.25 | 0.61 | 0.11 |
| v error, untrained, in range | 0.044 | 0.023 | 0.031 | 0.10 | 0.33 | 0.47 |
| v error, trained, in range | 0.026 | 0.006 | 0.016 | 0.16 | 0.57 | 0.23 |
| psi error, untrained, in range | 0.11 | 0.06 | 0.11 | 0.19 | 0.46 | 0.06 |
| psi error, trained, in range | 0.046 | 0.014 | 0.031 | 0.24 | 0.56 | 0.11 |
| v error, trained, out of range | 0.052 | 0.038 | 0.058 | 0.059 | 0.10 | 0.66 |
| psi error, trained, out of range | 0.053 | 0.044 | 0.086 | 0.16 | 0.39 | 0.19 |

After training, the error energy in range is distributed roughly like the
field's energy: about 75 - 80% between 0.1 mm and 1 cm from the corners, and
5 - 9% within 100 um of them (more than the field's 2%, but not dominant). The
shares moved where the untrained error was over-represented: the far-field share
of the potential's error fell from 47% to 23% and the share within 100 um of the
corners of the stream function's error from 28% to 9% (shares of totals that
fell 2 - 5 times). The restart variant's shares agree with "trained" to 0.01. The
remaining error is a broad, global accuracy deficit of about 7.5% in energy norm
per field (sqrt of 0.0057), not a local defect at the singular corners or at the
1 nm cells. Neither field limits on its own (v 5.3e-3 - 7.6e-3, psi 4.3e-3 -
7.2e-3, v slightly larger in every member), so the psi = s q head of the design's
risk list, meant for a psi-limited width near the axis, was not tried. Out of
range two thirds of the potential's error energy lies beyond 1 cm, in the far
field: the global solution changes with rho in a way the network has not learned
outside [1.7, 3.75].

### Against the pre-registered criterion

(a) certified width < 1% in all 12 in-range tests from the forward pass alone:
**not met.** 5 of 12 after the main run (widths 0.89% - 1.37%), 6 of 12 after the
restart cycle (0.87% - 1.31%); 0 of 12 before training (2.8% - 5.1%). (b) forward
time well below the solvers: **met.** 0.275 s (network on the GPU including the
copy back; P and boundary values 0.4 ms), against 1.20 s for CG + p-multigrid to
1% on the tensor grid and 0.69 s for FEniCSx's own primal + dual solve on this
triangle mesh. The certificate itself costs 1.07 s more (transfer 0.022 s,
`fast_check` 1.05 s), as for any other field pair. Out of range: 0 of 8 below 1%
(7.4% at best, rho = 2.8, L = 4 mm; up to 40 times the impedance at rho = 0.7).

### Interpretation

1. **The geometric fix holds up under training.** Trained through P with the
   exact energy loss, the same network and data narrow the certified widths from
   3.9% to 1.0% (median), five orders of magnitude below E3c's tensor-grid
   certificates (10^3) and with no smoothing or solver iterations. Every interval
   contains the reference.
2. **The miss is small and is a matter of accuracy, not of the method.** The
   loss is the certified width up to a constant 0.92 (slope 1.03 on log-log,
   R^2 = 0.9998 in range), so 1% everywhere needs the worst member's loss 1.3
   times lower. The remaining error is spread over the domain like the field's
   own energy; the corners and thin cells are not where it sits.
3. **This training run is converged for what it is.** The loss fell 3.6-fold,
   then moved 3% over the last 40 epochs of the cosine cycle; a second cycle at
   a lower rate gained another 3% on calibration and 2 - 4% per test member. The
   last factor of 1.3 is unlikely to come from more epochs of the same setup at
   this rate of return; what would change it (larger network or more Fourier
   modes, more training members near the edges of the box, where the widest
   members are) was not tried.
4. **Against the fair baseline, the margin is time, not accuracy.** The forward
   pass is 2.5 times faster than FEniCSx on the same mesh and 4.4 times faster
   than CG to 1% on the tensor grid, but in that time both solvers deliver far
   narrower widths (CG 1.4e-5, about 700 times; the FEniCSx pair 2.5e-8 - 2.9e-8,
   about 4e5 times) and work outside the range; the operator does not.
5. **Out of range the operator fails as E3c's did**, by a global error (two
   thirds of the potential's error energy beyond 1 cm) that grows with the
   distance in rho; training on the range does not move it. The certificate
   still contains the truth in all 8 members: it reports the failure, which is
   the point of certifying.

### Caveats (Stage 2)

- **Not rigorous:** every "float64" width and every per-region energy share
  (`Mesh.evaluate`, `p3` quadrature of the 1/s term). The rigorous numbers are
  the transfer-route widths and eta from `fast_check`; what they certify is the
  cubic tensor interpolant of the triangle fields on the certificate grid,
  7 - 9% narrower than the native interval in range.
- The restart cycle was decided after the main run's test evaluation had shown
  the miss; its weights were selected by the calibration loss, not by the test
  members, but the decision to run it was informed by the tests. The main run
  (5 of 12) is the pre-registered result; the restart (6 of 12) is reported as a
  convergence test. Neither meets (a).
- One learning rate per cycle (3e-5, then 1e-5), from 16-step pilots; one seed;
  no nodal pre-phase on the triangle dofs (the design's step 1); no change of
  architecture, data or map P. The psi = s q head was not tried (psi does not
  limit). GPU time 2 h 33 min of the 3 h box.
- The loss uses FEniCSx's quadrature (degree 12) for the 1/s term; the checker
  integrates exactly. The tracking of width by loss (ratio 0.91 - 0.97) shows the
  difference is immaterial here.
- Timing: the network runs on the GPU (MPS) in float32, P and the boundary values
  on the CPU; median of 5 repetitions per member after a warm-up, synchronized.
  The machine entered maintenance sleep intermittently during training and
  evaluation; `perf_counter` excludes sleep, per-member network times were steady
  at 0.275 s, and E3f measured the same network at 0.27 s. The CG figure is E3e's
  (as quoted by E3f; assembly excluded); the FEniCSx figure is from the Stage 1
  solves (assembly included), not re-measured. test_in_000's 5.9 s comes from an
  earlier, separate solve whose log is not in `logs/solve_all.log` (probably
  including form compilation); the median is quoted, so it does not enter.
- Z_true is the midpoint of E3c's rigorous float32-reference interval (width
  3e-6 - 4e-6), far below the widths here, so containment is a meaningful check.
- One mesh, one map P (bilinear); 12 in-range test members.
- Weights (`results/stage2/weights/*.pt`, 10 MB each) are not covered by this
  folder's ignore rules (only `*.npz`, `data/`, `cache/`, `logs/` are).

## Stage 3: training-set size and network capacity

Question: is the remaining width of Stage 2 (5 of 12 in-range tests below 1%,
worst 1.37%) a data limit or a capacity limit?

Protocol (fixed before training): nested designs, block 0 = the E3c training set
(LHS seed 0, 64 members), block 1 = LHS seed 1 (64), block 2 = LHS seed 2 (128);
a design of size n is its first n members, all in the same (log rho, L) box
(`results/stage3/design.json`). New members solved with FEniCSx as in Stage 1.
Same 24 calibration and 20 test members as before; test members never used for
training or selection. Same architecture, start (e3c `operator.pt`), exact
energy loss, Adam, lr 3e-5 with cosine schedule, batch 2, and the same number of
optimisation steps for every size (140 blocks of 32 steps); the model is the
block with the lowest calibration loss. Capacity variant: the same FNO with
twice the Fourier modes in each direction (96 x 48 instead of 48 x 24; 9.8 M
instead of 2.6 M parameters), started from `operator.pt` with the spectral
weights zero-padded, trained on n = 256 under the same protocol.

Deviation from the pre-registered order: after the n = 64 and n = 256 results
were known (identical), the n = 128 run was stopped and the capacity variant run
first; n = 128 was rerun afterwards to complete the table. The decision was taken
before any capacity result existed.

Results (rigorous transfer route + `fast_check`; widths relative to the true
impedance; all 80 intervals contain it):

| Training members | Parameters | Best calib loss | In range below 1% | In-range width min / median / max | Out-of-range width median (range) |
|---|---|---|---|---|---|
| 64 (Stage 2) | 2.6 M | 0.0115 | 5 / 12 | 0.89 / 1.02 / 1.37% | 2.9 (0.079 - 40) |
| 128 | 2.6 M | 0.0114 | 5 / 12 | 0.92 / 1.02 / 1.32% | 2.8 (0.098 - 40) |
| 256 | 2.6 M | 0.0115 | 5 / 12 | 0.93 / 1.03 / 1.30% | 2.8 (0.098 - 41) |
| 256, 96 x 48 modes | 9.8 M | 0.0074 | **12 / 12** | **0.57 / 0.62 / 0.84%** | 2.8 (0.089 - 42) |

Forward time (network + P + boundary values) is 0.27 s for every variant
(median; MPS; the larger network's extra cost is not resolved at this size).

- Training-set size has no measurable effect: the slope of log calibration loss
  against log n is -0.0006 +- 0.0074 (member intercepts, 47 dof), indistinguishable
  from zero, so no extrapolation to a size that would reach 1% is meaningful.
- Capacity is the limit inside the training range: doubling the modes lowers the
  calibration loss by a factor 0.65 and the in-range widths by 0.58 - 0.65, and
  every in-range test falls below 1%. The pre-registered criterion of Stage 2
  ((a) all 12 below 1% from the forward pass alone, (b) well below 1.2 s) is met
  by this variant.
- Outside the training range nothing changes (0 of 8 below 1% for every
  variant); the error there is the global far-field extrapolation error of
  Stage 2, which neither data from inside the box nor capacity removes.

Caveats: one seed per variant; one capacity step (modes only, not channels or
depth); the capacity variant was given priority after the data results were
seen (see the deviation above); calibration-based selection only; same mesh and
map P as Stage 2. `results/stage3/width_vs_n.png` plots width against n.
