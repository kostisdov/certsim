# E3e: correcting surrogate fields with a few solver iterations, then certifying

Can the neural operator of E3c be made informative by a cheap correction, and
how does that compare with solving? The same 12 in-range and 8 out-of-range test
members, the same certificate grid (degree 3, 997 x 508 nodes, graded to 1 nm),
the same admissibility step (`certify_operator.admissible`) and the same checker
(`fast_check`).

`systems.py` assembles our solver's two systems exactly as `certsim.solver.solve`
does: the potential, K_ff v_f = -K_fD v_D on 408 k free nodes (10 M nonzeros),
and the stream function, (P^T M P) s = P^T C v on 410 k unknowns (the free nodal
values of psi plus the one shared shaft value). Methods:

- **line Gauss-Seidel** (`LineGS`): symmetric multicolour line relaxation,
  alternating lines along z and along r, so both thin directions of the graded
  cells are relaxed exactly. Degree-3 node lines couple only to lines at most 3
  apart, so lines with equal index mod 4 form one block-diagonal solve. One
  iteration is one symmetric sweep in both directions (0.04 s).
- **CG with a two-level p-multigrid preconditioner** (`PMG`): one line sweep, an
  exact coarse correction on the degree-1 space of the same grid (unknowns at the
  45 k grid vertices, linear interpolation to the degree-3 nodes, the shaft
  vertices sharing one unknown; sparse LU of the 45 k coarse matrix), one more
  line sweep. One iteration costs 0.09 s per system.
- pyamg smoothed aggregation (5.4.1, on the diagonally scaled matrix) was tried
  first and is not usable here (`amg_check.py`, first in-range member, CG from
  zero, relative energy error): on the potential it stalls at 7e-4 after 200
  iterations; on the stream function it does not converge (0.9 after 200). Line
  Gauss-Seidel as a CG preconditioner is also slow on the stream function (6e-3
  after 200). The stream-function system is driven only through the shaft value,
  a global mode that local relaxation cannot move; the coarse space carries it.

| CG from zero, relative energy error | k = 1 | 2 | 5 | 20 | 200 |
|---|---|---|---|---|---|
| potential, pyamg SA | 0.2 | 7e-2 | 3e-2 | 5e-3 | 7e-4 |
| potential, line SGS | 3e-2 | 4e-3 | 2e-3 | 7e-4 | 5e-7 |
| potential, two-level p-multigrid | 4e-3 | 5e-5 | 3e-9 | 2e-12 | 2e-12 |
| stream function, pyamg SA | 1.0 | 1.0 | 1.0 | 1.0 | 0.9 |
| stream function, line SGS | 1.0 | 1.0 | 1.0 | 1.0 | 6e-3 |
| stream function, two-level p-multigrid | 1e-3 | 1e-4 | 6e-7 | 6e-7 | 6e-7 |

(6e-7 is the accuracy of the direct solution used as reference, not a stall.)

`correct.py` starts each method from four points: zero (boundary values only,
psi = 0), the operator trained with the nodal loss, the operator after
energy-loss fine-tuning (both from E3c's prediction files), and the reduced-order
surrogate (`reduced_preds.py`, deterministic, reproduces E3c's certificates
exactly). At each k it runs k iterations on the potential, then k iterations on
the stream function from the surrogate's own psi with the right-hand side of the
corrected potential, makes the pair admissible and certifies it. Times are wall
times of the iterations on both systems, single process, Apple M5 Pro; setup
(line factorizations, coarse LU: 0.65 s median) is listed separately; assembly
(1.5 s) is needed by every method and excluded. The direct solve is the solver's
own (scipy SuperLU on both systems, 8.1 s, of which 8.0 s factorization). The
first three in-range members were also run with line Gauss-Seidel up to 200
sweeps.

```
uv run --project ../../../.. python reduced_preds.py
uv run --project ../../../.. --with pyamg python amg_check.py
uv run --project ../../../.. --with pyamg python correct.py test_in:0 test_in:1 ... test_out:7   # runs/*.json, 2-3 min each
uv run --project ../../../.. python aggregate.py     # results.json, fig_correction.pdf
```

## Results

All 1 144 certified intervals contain the reference impedance (and overlap the
reference interval). The direct solve certifies a relative width of 1.4e-8 -
1.7e-8 in range ("solver width" below: within twice that).

CG with the two-level preconditioner, in range (12 members, medians; iteration
time for both systems, setup 0.65 s and direct solve 8.1 s not included):

| Start | width k = 0 | k = 1 | k = 2 | k = 3 | k = 5 | k to < 1% | k to solver width | time to solver width |
|---|---|---|---|---|---|---|---|---|
| zero | (no bound) | 0.99 | 1.2e-2 | 1.4e-5 | 1.5e-8 | 3 (12/12) | 5 (5 - 5) | 0.90 s |
| operator, nodal loss | 2.3e3 | 5.0e-2 | 6.6e-6 | 2.9e-8 | 1.5e-8 | 2 (12/12) | 3 (3 in 7, 5 in 5) | 0.57 s |
| operator, energy loss | 1.4e2 | 0.25 | 1.4e-3 | 7.7e-6 | 1.6e-8 | 2 (12/12) | 5 (5 - 5) | 0.89 s |
| reduced-order surrogate | 6.4e-6 | 1.6e-8 | 1.5e-8 | 1.5e-8 | 1.5e-8 | 0 (12/12) | 1 (1 - 1) | 0.18 s |

Out of range (8 members) the nodal-loss operator reaches 1% after 2 iterations
(zero start: 3, in two members 2) and the solver width after 5, the same as the
zero start; the reduced-order surrogate needs 2 - 3.

Line Gauss-Seidel alone, median certified width:

| Start | k = 0 | 1 | 2 | 5 | 20 | 50 | < 1% reached |
|---|---|---|---|---|---|---|---|
| zero, in range | (no bound) | 3.2e6 | 9.2e5 | 1.5e5 | 9.6e3 | 1.6e3 | 0 of 12 |
| operator, nodal loss, in range | 2.3e3 | 3.7 | 7.7e-2 | 1.5e-3 | 2.9e-4 | 8.5e-5 | 12 of 12, at k = 5 (0.40 s) |
| operator, energy loss, in range | 1.4e2 | 3.5 | 2.4 | 1.5 | 0.89 | 0.65 | 0 of 12 |
| reduced-order surrogate, in range | 6.4e-6 | 5.5e-6 | 5.3e-6 | 5.1e-6 | 4.3e-6 | 3.5e-6 | 12 of 12 |
| operator, nodal loss, out of range | 3.9e4 | 77 | 3.8 | 0.60 | 0.29 | 0.17 | 2 of 8 |

With 200 sweeps (first three members) the nodal-loss operator reaches 5e-6 -
2.4e-5, still 300 times the solver width.

`fig_correction.pdf`: median certified width against iterations for each start
(band: range over the in-range members), with 1% and the solver width.

## Interpretation

The operator's failure in E3c is local. Five sweeps of line Gauss-Seidel
(0.4 s), which only relax nodes across the thin cells, take the nodal-loss
operator from widths of 10^3 to 0.15% on every in-range member, and the
certificate then holds for the corrected fields. The smoother does not move
smooth, global error, so the width then falls slowly (8.5e-5 after 50 sweeps) and
does not help where the operator's error is global: out of range, and after
energy-loss fine-tuning. Five sweeps lower the relative energy error of the
nodal-loss operator's potential from 4e-3 to 1e-5, but that of the energy-loss
operator only from 3e-3 to 8e-4: fine-tuning removed the cell-to-cell part of
the error, which the smoother would have removed anyway, and left the smooth
part. From zero the smoother alone gets
nowhere, because the stream function is set by its shaft value.

A solver with a coarse space makes the comparison plain. CG with the two-level
preconditioner reaches 1% in 3 iterations from zero and the direct solver's own
width in 5, in 0.9 s plus 0.65 s setup, against 8.1 s for the direct solve. The
nodal-loss operator as a starting point saves one iteration to 1% (0.18 s) and,
to the solver width, two iterations on 7 of the 12 members and none on 5 (0.33 s
at the median); its inference
alone takes 0.28 s (median per member on the GPU, E3c), so the net saving is
about nil. The energy-loss operator saves one iteration to 1% and none to the
solver width. Out of range the operators save at most one iteration to 1% and
none to the solver width. The reduced-order surrogate is the useful warm start: already
at 6.4e-6, one iteration (0.18 s) takes it to the solver width in range, two or
three out of range.

So a corrected operator is informative, but what is then certified is a solver's
output started from the operator; the iterations, not the network, carry the
accuracy, and from zero they need only a few more. Caveats: the direct timing is
scipy's SuperLU, and a faster sparse Cholesky would narrow the gap to the
iterative solver, but not the comparison between starting points; the two-level
preconditioner was written for this tensor grid (its coarse level is the degree-1
space on the same lines, solved directly), not a black-box AMG; the stream
function is iterated with the right-hand side of each corrected potential, so an
iteration count means k iterations on each system.

## Note: an operator that outputs POD coefficients

With two scalar inputs, an operator whose head outputs the 24 POD coefficients is
a map from (log rho, L) to 24 numbers: the reduced-order surrogate with a larger
network, whose Fourier layers act on constant input fields and coordinates that
carry no information beyond the two scalars. Its fields would be consistent
across the thin cells by construction, and its widths would be bounded below by
the projection of the reference fields onto 12 modes (3.2e-7 - 2.8e-6, E3c); the
small network already reaches 6.4e-7 - 1.9e-5. The only open question is how well
a larger network fits 64 samples of a smooth function of two variables, and one
corrective iteration already takes the reduced-order surrogate to the solver
width. Not worth running.
