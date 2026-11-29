# E3f: a fixed smoothing layer after the operator, trained through

Can a fast forward pass emit fields that get informative certified bounds on
their own? E3e showed that five symmetric line Gauss-Seidel sweeps after the
nodal-loss operator of E3c give certified widths below 1% in range. Here the
sweeps become a fixed, non-trainable layer at the end of the network, and the
operator is fine-tuned through it. Same family, grid (degree 3, 997 x 508
nodes, graded to 1 nm), 64 training members, 12 in-range and 8 out-of-range
test members, admissibility step (`certify_operator.admissible`) and checker
(`fast_check`) as E3c and E3e.

## What was run

- `cache.py`: assembles both systems for every member exactly as
  `../e3e_correction/systems.Member`, solves them directly in float64 (x*, s*,
  E* = v*^T K v*), and caches the matrix values of the 64 training members
  (`results/scratch/cache/`, 18 GB, git-ignored; the sparsity of Kff and A is
  the same for every member and is checked). The float64 solutions agree with
  E3c's float32 references to 3e-8 V (potential) and 1e-7 relative (stream
  function).
- `layer.py`: the layer. From the network's potential on the free nodes and
  stream function (own nodes plus the shaft value, the mean of the predicted
  shaft values, as `admissible`), k sweeps of `systems.LineGS` on the potential,
  then k on the stream function with right-hand side P^T C v of the smoothed
  potential. One sweep is x + B(b - Ax) with B symmetric (symmetric
  multiplicative Schwarz over the line colours), so backward applies
  g -> g - A(Bg) k times on the stream function, accumulates the gradient of
  its right-hand side and passes it to the potential through (P^T C)^T, then
  applies g -> g - Kff(Bg) k times. The layer and the loss are
  `torch.autograd.Function`s running scipy on the CPU in float64; the FNO runs
  on MPS in float32.
- Loss: the exact discrete energy of the error in the solver's own norms,
  [(x - x*)^T Kff (x - x*) + (s - s*)^T A (s - s*)] / E*: the Dirichlet energy
  of the potential's error plus the complementary energy of the current's
  error. By Prager-Synge, for an admissible pair this is what the checker's
  eta^2 measures, up to the discretization error of the solver (eta 1e-5). It
  replaces E3c's lumped five-point energy. Checked on the data below: over all
  160 certified pairs, log10(certified relative width) against log10(loss) has
  slope 1.006 and intercept 0.002 (Spearman 0.998): the certified width equals
  the loss to within a few per cent over eight decades.
- `gradcheck.py` (before training, `gradcheck.json`): adjoint test
  <J d, w> = <d, J^T w> for k = 1, 2, 5 (3 random pairs each): relative
  discrepancy at most 1e-12. Central finite differences of the full training
  path (full fields -> boundary values -> layer -> loss) along random
  directions, k = 1, 2, 5: agreement to 1e-10 - 1e-6 at step 0.1, to at most
  2e-4 at step 1e-3 (the loss is quadratic, so the discrepancy is rounding; it
  grows as the step shrinks). The conversion to dofs equals E3e's
  `admissible` + `v_dofs` / `s_dofs` exactly, and `admissible` leaves the
  layer's output unchanged (difference at most 4e-19).
- `train_layer.py`: starts from E3c's `operator.pt` (nodal loss), Adam,
  cosine schedule, batch 2, no data other than the 64 training members.
  Learning rate from a 24-step pilot on the training loss (k = 2): 1e-4 made
  the loss jump from 0.035 to 1.1 after one step; 1e-5 was stable and was used.
  Epochs: 8 for k = 1 and 2, 4 for k = 5 (planned 15; cut for the time budget,
  see caveats). The three runs shared the GPU and CPU: 33 - 38 min each.
- `evaluate.py`: for each test member, assembly (timed, excluded as in E3e), the
  line factorizations of both systems (the layer's one-time setup, timed),
  the network on the GPU (timed after a warm-up, including the copy to the
  CPU), the layer (timed), `admissible`, `fast_check`; contains-truth against
  the reference impedance of the E3c data, as E3e. Diagnostics of the remaining
  error against the float64 solution (below). The fresh predictions of the
  nodal-loss operator equal E3c's `predictions.npz` exactly, and its post-hoc
  widths reproduce E3e's `lgs/nodal` rows to 3e-11 relative.
- `aggregate.py`: `results.json`, `fig_layer.pdf` (certified width per member and
  variant, 1% line).

```
uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python cache.py 5
uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python gradcheck.py
uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python train_layer.py 1 8 1e-5    # also 2 8, 5 4
uv run --project ../e3b_fno --with pyamg --with-editable ../../../.. python evaluate.py test_in:0 ... test_out:7
uv run --project ../../../.. python aggregate.py
```

## Results

All 160 certified intervals contain the reference impedance and overlap the
reference interval.

In range (12 members). Times are medians; "total" = network + layer + line
factorizations (0.30 s), assembly (1.25 s) and checking (about 1 s) excluded,
as in E3e.

| Variant | width < 1% | Certified width min / median / max | eta, median | network | layer | total |
|---|---|---|---|---|---|---|
| nodal FNO, raw | 0 of 12 | 1.0e3 / 2.3e3 / 3.5e3 | 4.9 | 0.27 s | - | 0.28 s |
| energy FNO, raw | 0 of 12 | 1.1e2 / 1.4e2 / 2.2e2 | 0.88 | 0.27 s | - | 0.28 s |
| nodal FNO + 1 sweep (post hoc) | 0 of 12 | 1.7 / 3.7 / 6.5 | 0.19 | 0.27 s | 0.09 s | 0.66 s |
| nodal FNO + 2 sweeps (post hoc) | 0 of 12 | 3.2e-2 / 7.7e-2 / 0.15 | 2.7e-2 | 0.27 s | 0.17 s | 0.74 s |
| nodal FNO + 5 sweeps (post hoc) | **12 of 12** | 1.2e-3 / 1.5e-3 / 3.1e-3 | 3.8e-3 | 0.27 s | 0.41 s | 0.98 s |
| fine-tuned through 1 sweep | 0 of 12 | 1.1 / 1.7 / 3.0 | 0.13 | 0.27 s | 0.09 s | 0.66 s |
| fine-tuned through 2 sweeps | 0 of 12 | 2.2e-2 / 3.6e-2 / 6.5e-2 | 1.8e-2 | 0.27 s | 0.17 s | 0.74 s |
| fine-tuned through 5 sweeps | **12 of 12** | 9.4e-4 / 1.2e-3 / 2.1e-3 | 3.4e-3 | 0.27 s | 0.41 s | 0.98 s |
| CG + p-multigrid from zero (E3e), 3 iterations | 12 of 12 | 1.3e-5 / 1.4e-5 / 1.7e-5 | | | 0.55 s | 1.20 s (1.16 - 1.29) |

Out of range (8 members):

| Variant | width < 1% | Certified width min / median / max |
|---|---|---|
| nodal FNO, raw | 0 of 8 | 2.4e3 / 3.9e4 / 1.4e6 |
| energy FNO, raw | 0 of 8 | 3.2e2 / 1.2e4 / 4.2e5 |
| nodal + 1 / 2 / 5 sweeps (post hoc) | 0 / 0 / 0 of 8 | median 77 / 3.8 / 0.60 |
| fine-tuned through 1 / 2 / 5 sweeps | 0 / 0 / 0 of 8 | median 57 / 3.3 / 0.57 |
| CG + p-multigrid from zero (E3e) | 8 of 8 (2 - 3 iterations) | 1.2e-5 / 1.6e-5 / 9.8e-3, 1.23 s |

With 5 sweeps, the out-of-range widths are 1.5e-2 and 1.7e-2 for L = 2 and
4 mm, 7e-2 for rho = 5, and 0.25 - 4.2 for rho = 0.7, 1 and 10 (both with and
without fine-tuning).

Training loss (mean over the 64 members, at the initial weights -> last
epoch): k = 1: 3.3 -> 1.7; k = 2: 0.072 -> 0.035; k = 5: 1.7e-3 -> 1.3e-3. It
was still falling in the last epoch of every run. On the in-range tests,
fine-tuning narrows the widths by a factor of 1.3 - 2.5 at k = 2 and 1.07 -
1.6 at k = 5; out of range by a factor of 0.87 - 1.9 at k = 2 (wider in two
members) and 1.0 - 1.15 at k = 5.

### Against the pre-registered criterion

Useful iff (a) all 12 in-range widths < 1% and (b) network + layer + setup
< the CG + p-multigrid time to 1% from zero (1.20 s median).

- Fine-tuned through 5 sweeps: (a) yes, 12 of 12, at most 0.21%; (b) yes,
  0.98 s (0.97 - 0.99) against 1.20 s (1.16 - 1.29), the slowest member
  faster than the fastest CG run. **Useful by the criterion.**
- Fine-tuned through 1 or 2 sweeps: (b) yes (0.66 s, 0.74 s), (a) no: 0 of 12,
  the best member at 2.2%.
- The criterion does not separate fine-tuning from its control: the nodal
  operator with 5 post-hoc sweeps, no retraining, also meets both parts (all
  12 below 0.31%, 0.98 s). Fine-tuning narrows those widths by a median factor
  of 1.25 and does not let fewer sweeps reach 1%.

## Is the out-of-range failure a global error that a local layer cannot fix?

For the error left after the layer, e = (x - x*, s - s*), each in its own
system's energy norm (`evaluate.py`; medians over members, potential /
stream function):

- **C1**: fraction of the error energy in the degree-1 space on the same grid
  (the coarse space of E3e's two-level preconditioner, 45 k vertices), by
  A-orthogonal projection;
- **C8**: the same for piecewise-linear functions on every 8th grid line in each
  direction (about 900 unknowns, plus the shaft value);
- **p20**: fraction of the error energy left after 20 more homogeneous sweeps.

| | k | total error energy / E* (v + s) | C1 | C8 | p20 | energy outside C1 / E* |
|---|---|---|---|---|---|---|
| in range, post hoc | 5 | 1.2e-3 - 3.1e-3 | 0.94 / 0.95 | 0.18 / 0.41 | 0.09 / 0.16 | 6.8e-5 - 1.2e-4 |
| in range, fine-tuned | 5 | 0.9e-3 - 2.1e-3 | 0.93 / 0.95 | 0.17 / 0.30 | 0.10 / 0.12 | |
| out of range, post hoc | 5 | 1.6e-2 - 6.1 | 0.97 / 0.98 | 0.78 / 0.79 | 0.40 / 0.37 | 3.9e-4 - 0.12 |
| out of range, fine-tuned | 5 | 1.6e-2 - 5.9 | 0.97 / 0.98 | 0.78 / 0.79 | 0.41 / 0.37 | |
| out of range, raw nodal | 0 | 2.7e3 - 1.4e6 | 0.61 / 0.42 | 0.43 / 0.36 | 0.00 / 0.00 | |

Per member, out of range after 5 sweeps: C8 0.72 - 0.86, p20 0.24 - 0.51;
in range: C8 0.13 - 0.67, p20 0.06 - 0.27.

What the data say:

1. After five sweeps almost all of the remaining error is in the degree-1
   coarse space, in range (93 - 97%) as well as out of range (96 - 99%). That is
   what any smoother leaves; it does not by itself distinguish the two cases.
2. What distinguishes them is size and reach. Out of range the remaining error
   energy is 5 to 5 000 times the in-range level; 72 - 86% of it lies in the
   900-unknown space on every 8th line (13 - 67% in range), and 20 further
   sweeps remove only about 60% of it (about 85 - 90% in range). Consistent with
   E3e: 50 sweeps still leave a median width of 0.17 out of range.
3. So the out-of-range failure is mostly an error that this local smoother
   removes only slowly, and fine-tuning in range does not touch it (widths
   change by at most 15% at k = 5). It is not entirely smooth, though: the
   part outside C1 alone is 3.9e-4 - 0.12 of E* out of range, 3 to 1 800 times
   its in-range level, and above 1e-2 for 4 of the 8 members (rho = 0.7 at both
   lengths, rho = 10 at both lengths). Since the certified width tracks this
   energy closely (slope 1.006 above), even an exact correction on the degree-1 space, without
   further smoothing, would leave those four above 1%; the members outside the
   range only in L (2 and 4 mm) are the mildest (1.5 - 1.7%).
4. The test supports "no fixed number of these line sweeps fixes it". It does
   not test every possible local layer.

## Interpretation

A network followed by a fixed five-sweep layer emits, in one forward pass,
fields that the checker certifies to 0.1 - 0.2% on every in-range test, in
0.98 s against 1.20 s for CG with the two-level preconditioner to reach 1%.
That meets the pre-registered criterion. The credit goes to the layer, not to
training through it: the same five sweeps after the unmodified operator already
meet it, fine-tuning gains a factor of about 1.25 in width, and with one or two
sweeps no in-range member gets below 1% (best 2.2%). The margin over the solver
is small and of a different kind: in its 1.2 s CG certifies 1.4e-5, a hundred
times narrower, and in five iterations (about 1.5 s with setup) reaches the
direct solver's width; it needs no training and works outside the range. Out
of range the layer helps by orders of magnitude but leaves widths of 1.5% to
4.2 times the impedance; the remaining error is mostly global and outside what
a few local sweeps can reach, and training on the range does not move it.

## Caveats

- Training was cut to 8 (k = 1, 2) and 4 (k = 5) epochs, and the training loss
  was still falling. Longer training might narrow the k = 2 widths further;
  the worst in-range member would need about 6.5 times less loss to reach 1%.
  One learning rate (1e-5) and no other hyperparameter was tried; 1e-4 was
  unstable in the pilot.
- Timing: the network runs on the GPU (MPS) and CG on the CPU, single process;
  the comparison is between wall times of this machine (Apple M5 Pro). The
  margin is 0.22 s (18%). Both sides exclude assembly (1.25 s here) and
  checking. The line factorizations (0.30 s) are counted once per member; in a
  setting where the same member is evaluated many times they would amortize,
  as would CG's 0.65 s setup.
- The CG + p-multigrid numbers are E3e's runs, not rerun here (same members,
  same machine, different session).
- C1 and C8 keep the grid's grading, so near the electrode corners they still
  resolve nanometre scales: "coarse" here means "representable on the grid
  vertices (on every 8th line)", not physically smooth. Near the shaft the C8
  functions are cut off at the shaft nodes (the shaft value is its own coarse
  function), so C8 is slightly less smooth there.
- E3e's `v_energy_err` divides by x*^T Kff x* (68 000 on train_000), not by the
  field's energy E* (0.012); relative to E*, the raw nodal operator's potential
  error is about 70, consistent with E3c's lumped estimate (78), not 4e-3.
- An early pilot converted the network output from MPS to float64 on the CPU in
  one call (`.to("cpu", float64)`) and got wrong values (losses of 1e31); the
  conversion is now done in two steps, and the loss and gradient on MPS were
  checked equal to those on the CPU (identical). No reported run used the
  faulty path.
- `fig_layer.pdf` was written by `aggregate.py` but not inspected visually.
