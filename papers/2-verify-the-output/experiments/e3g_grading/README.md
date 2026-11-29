# E3g: is the thin-cell problem a property of the network or of the grid?

Phase 1 (CPU only, no training). E3c's neural operator gets uninformative
certified bounds on the certificate grid, which is graded to 1 nm at the
electrode corners: graded lines cross the whole domain, so more than 9 000
active cells are thinner than 10 nm. Here only the grid's minimum spacing h_min
(the `h0` argument of `certsim.solver.default_grid`) changes; everything else is
as in E3c: `default_grid`'s grading law (spacing h0 + 0.25 x distance near the
electrode edge r = a and the electrode's ends z = 0 and z = L, capped by
0.25 mm in the lesion zone), degree 3, the L-mapping of `common.grid_for` (all
members of one grading share one index grid; checked monotone for L = 2 - 4 mm),
the same 12 in-range and 8 out-of-range test members, the same admissibility
step (`certify_operator.admissible`) and the same checker (`fast_check`).

For each grading (`run_tests.py`, one member per job):

1. **Grid statistics** (`gcommon.cell_stats`, at L = 3 mm): node array, active
   cells thinner than 10 nm / 100 nm / 1 um / 10 um, largest aspect ratio.
2. **Our solver** (degree 3) on that grid, certified: impedance interval, width
   relative to the reference impedance, eta, the median relative width of the
   lesion-tile RMS-field intervals, and the certified lesion depth at 1000 V and
   700 V/cm (as in E3c). The same fields rounded to float32 (E3c's storage
   format) are certified too.
3. **A proxy for a network on that grid** (no training): the solver's fields
   plus a perturbation with the nodal RMS of E3c's nodal-loss operator's error on
   the same member (in range: 6.9e-4 - 1.0e-3 V in v, median 7.7e-4 V, with an
   electrode at 1 V; 0.8e-6 - 2.1e-6 in psi), made admissible and certified:
   - `fno_index`: the operator's actual error field (its admissible prediction
     minus E3c's reference, on the 1 nm grid) resampled to the new grid by linear
     interpolation in normalized node-index coordinates, then rescaled to the same
     nodal RMS. This models an error that is a fixed function of index space, as
     an FNO's output is. Also at 0.1 and 0.01 times that RMS (`_x0.1`, `_x0.01`).
   - `fno_phys`: the same error field resampled in physical (r, z) coordinates,
     same RMS.
   - `white`: independent Gaussian noise at every free node, same RMS per field
     (and at 0.1, 0.01 times it).
   On the 1 nm grid `fno_index` and `fno_phys` reproduce E3c's nodal-loss
   certificates (widths 1e3 - 3.5e3 in range, as in E3c).

The reference for every member is E3c's certified interval on the 1 nm grid
(`fast_check`, width 1.3e-8 - 2.0e-8); widths are relative to its midpoint.

```
uv run --project ../../../.. python run_tests.py 4          # runs/<grading>_<set>_<k>.json, 394 s wall, 4 workers
uv run --project ../../../.. python make_data.py 100nm 4    # data_100nm/, layout_100nm.npz
uv run --project ../../../.. python make_data.py 1um 4      # data_1um/, layout_1um.npz
uv run --project ../../../.. python aggregate.py            # results.json
```

All scripts force single-threaded BLAS (`VECLIB_MAXIMUM_THREADS=1` etc.) and use
at most 4 processes; nothing runs on the GPU.

## Results

In range (12 members; ranges over members). Proxy widths are at the operator's
own nodal RMS unless marked.

| h_min | nodes | active cells < 10 nm / < 100 nm / < 1 um | max aspect | solver width | solver eta | tile width (median) | depth bracketed | proxy `fno_index` | `fno_index` x 0.1 RMS | `fno_index` x 0.01 RMS | proxy `fno_phys` | proxy `white` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 nm (E3c) | 997 x 508 | 9 157 / 17 295 / 24 042 | 3.3e6 | 1.4e-8 - 1.7e-8 | 1.1e-5 - 1.4e-5 | 0.016 - 0.020 | 12 / 12 | 1.0e3 - 3.5e3 | 11 - 35 | 0.11 - 0.35 | 1.0e3 - 3.5e3 | 2.5e4 - 1.1e5 |
| 100 nm | 766 x 400 | 0 / 0 / 6 822 | 3.3e4 | 1.2e-6 - 1.4e-6 | 9.7e-5 - 1.3e-4 | 0.14 - 0.18 | 12 / 12 | 1.8 - 7.4 | 0.020 - 0.077 | 2.0e-4 - 7.7e-4 | 21 - 41 | 2.4e2 - 1.0e3 |
| 1 um | 658 x 346 | 0 / 0 / 0 | 3.3e3 | 1.1e-5 - 1.3e-5 | 3.1e-4 - 4.0e-4 | 0.45 - 0.58 | 6 / 12 | 0.26 - 0.58 | 2.7e-3 - 6.0e-3 | 3.8e-5 - 7.2e-5 | 2.6 - 7.8 | 25 - 1.1e2 |
| 10 um | 550 x 292 | 0 / 0 / 0 | 3.2e2 | 1.2e-4 - 1.4e-4 | 9.7e-4 - 1.3e-3 | 1.4 - 1.8 | 0 / 12 | 0.10 - 0.16 | 1.2e-3 - 1.8e-3 | 1.3e-4 - 1.5e-4 | 0.35 - 0.94 | 3.8 - 14 |
| 30 um | 502 x 274 | 0 / 0 / 0 | 1.2e2 | 3.4e-4 - 3.9e-4 | 1.7e-3 - 2.2e-3 | 2 (none) | 0 / 12 | 0.094 - 0.14 | 1.3e-3 - 1.7e-3 | 3.5e-4 - 4.0e-4 | 0.15 - 0.43 | 2.3 - 7.6 |
| 100 um | 454 x 244 | 0 / 0 / 0 | 33 | 1.2e-3 - 1.4e-3 | 3.1e-3 - 4.0e-3 | 2 (none) | 0 / 12 | 0.081 - 0.14 | 2.0e-3 - 2.8e-3 | 1.2e-3 - 1.4e-3 | 0.062 - 0.15 | 1.5 - 4.0 |

Cells thinner than 10 um: 30 251 (1 nm), 13 452 (100 nm), 6 390 (1 um), 0 for
the coarser gradings. "Tile width" is the median over the 768 lesion tiles of
the relative width of the certified RMS-field interval; 2 means the lower bounds
are zero. "Depth bracketed" counts members whose certified lesion depth has a
nonzero inner bound and a finite outer bound.

Out of range (8 members): the solver's widths are the same as in range
(1.3e-8 - 2.0e-8, 1.0e-6 - 1.6e-6, 1.1e-5 - 1.6e-5, 1.1e-4 - 1.6e-4,
3.2e-4 - 4.6e-4, 1.1e-3 - 1.6e-3 from 1 nm to 100 um); depth is bracketed in
8, 8, 3, 0, 0, 0 of 8. The operator's own error is larger there, and the
`fno_index` proxy widths are 2.4e3 - 1.4e6 (1 nm), 23 - 3.5e4 (100 nm),
1.8 - 1.8e3 (1 um), 0.5 - 2.5e2 (10 um).

Checks: every certified interval (240 solver, 240 float32, 840 proxy) contains
the 1 nm reference impedance and overlaps its interval, and for every member all
intervals across gradings and proxies have a common point. Every solver depth
bracket overlaps the 1 nm one.

**Float32 storage.** On the 1 nm grid the stored float32 fields certify only to
2.2e-6 - 4.2e-6 (eta 1.5e-4 - 2.3e-4, against 1.1e-5 - 1.4e-5 for the float64
solve): the rounding error of v across nanometre cells is the same thin-cell
effect. On every coarser grading the float32 fields certify to the solver's own
width (eta equal to two digits); the 100 nm stored fields (1.2e-6 - 1.4e-6) are
better certified than the 1 nm ones.

**Solver width versus h_min.** From 100 nm to 100 um the solver's width is
proportional to h_min, about 1.2e-5 per micrometre (1.2e-6, 1.2e-5, 1.2e-4,
3.5e-4, 1.2e-3), and eta to its square root. This is the potential's
square-root singularity at the electrode-shaft junction: the energy error of the
first cell scales with its size (the reason for the 1 nm grading, see
`default_grid`). At 1 nm the width (1.5e-8) is slightly above the linear trend
(1.2e-8). The lesion tiles need small eta: depth is bracketed for every member
at 1 nm and 100 nm, for half at 1 um, for none from 10 um.

**Timing and data.** `run_tests.py` took 394 s wall for the 120 jobs (6
gradings x 20 members, each one solve and 13 checks) with 4 processes. Median
solve times (degree 3, SuperLU, single-threaded, 4 concurrent): 15 s at 1 nm,
7.2 s at 100 nm, 5.5 s at 1 um, 3.6 s at 10 um, 2.6 s at 30 um; one check takes
1.5 s at 1 nm and 0.4 - 0.9 s on the coarser grids. `make_data.py` wrote the 108
members (64 train, 24 calib, 12 + 8 test) in 291 s for 100 nm (253 MB, nodes
766 x 400) and 320 s for 1 um (188 MB, 658 x 346). All 216 stored certificates,
and the certificates of the stored float32 fields, contain E3c's 1 nm reference
impedance; widths 1.0e-6 - 1.6e-6 (100 nm) and 1.1e-5 - 1.6e-5 (1 um), float32
fields 1.2e-6 - 1.7e-6 and 1.1e-5 - 1.6e-5. Each file has E3c's keys plus
`eta_f32`, `Z_f32_lo`, `Z_f32_hi` and `h0_tag`; `layout_<tag>.npz` has the masks
and node coordinates in the format of E3c's layout.npz. The data and layouts are
git-ignored, like E3c's.

## Interpretation

**Both.** At the operator's nodal error, coarsening the corner spacing from
1 nm to 100 nm narrows the proxy's certified width by a factor of about 800
(medians 2.3e3 to 3.0), and to 1 um by about 7 000 (0.31). So the thin cells
account for three to four orders of magnitude, and with nodal errors of this
size the network cannot be certified on the 1 nm grid at all. But on no grading
does an error of the operator's nodal RMS (7.7e-4 V for 1 V on the electrode)
certify to better than about 0.1 of the impedance: from 10 um on, the proxy
width stops improving (0.13, 0.12, 0.10), so what remains is the energy of the
error itself, not the grid.

Once the perturbation dominates, the proxy's width scales with the square of its
RMS (x0.1 RMS gives 1/100 of the width). Fitting width = solver width + c a^2 per
member to the x0.01 point and solving for a width of 1e-4 (an extrapolation,
measured only at the three amplitudes shown), the nodal RMS error of the
potential would have to be about 1.7e-7 V on the 1 nm grid, 4.1e-6 V on the
100 nm grid and 1.2e-5 V on the 1 um grid (medians), i.e. about 4 800, 180 and 60
times below E3c's operator (at 0.01 times its RMS, 7.7e-6 V, the 1 um grid gives
3.8e-5 - 7.2e-5, measured). The 10 um grid's own width is already above 1e-4.

The error's shape matters as much as its size. With the same RMS, the operator's
error resampled in index space (`fno_index`) certifies 5 to 15 times narrower than
the same field resampled in physical coordinates (`fno_phys`) on the 100 nm and
1 um grids (per member), and 80 to 230 times narrower than white noise: what an FNO gains on
a coarser index grid depends on its error being smooth between neighbouring
nodes, in index space.

**Gradings prepared for phase 2** (`make_data.py`; the 108 members of E3c's
sample sets, same points and same file format as E3c's data/; the 1 nm data are
E3c's own):

- **100 nm**: solver width 1.2e-6 - 1.4e-6, lesion depth still bracketed for
  every test member, no cell thinner than 100 nm (largest aspect 3.3e4); the
  proxy narrows by about 800 against 1 nm. The conservative choice: it keeps the
  lesion map.
- **1 um**: no cell thinner than 1 um (largest aspect 3.3e3), solver width
  1.1e-5 - 1.3e-5, eight times below the 1e-4 threshold; proxy another factor of
  ten narrower than at 100 nm, and the needed nodal RMS (about 1.3e-5 V) is the
  least demanding of the informative gradings. The lesion depth is bracketed for
  only half the members.
- Not 10 um or coarser: the solver's own width (1.2e-4 - 1.4e-4) is already
  above 1e-4, no lesion tile is decided, and the proxy gains only a factor 2.4
  over 1 um.

## Caveats

- The proxy is not a trained network. It assumes that an operator trained on the
  new index grid reaches the same nodal RMS error with the same index-space shape.
  A retrained operator could do better (fewer, thicker cells; the nodal loss on
  the 1 nm grid weights the many graded nodes near the corners heavily) or worse
  (fewer nodes resolving the corners). Phase 2 has to measure it.
- The RMS is matched over free nodes, unweighted, as the operator's nodal loss
  sees it; the proxy for out-of-range members uses the operator's (larger) error
  on those members.
- Only h0 was varied. kappa (0.25), the 0.25 mm cap and the tensor-grid
  structure are E3c's. Grids that refine only near the corners (non-tensor, or a
  network that works on a mapped or coarser grid and is lifted) would avoid lines
  crossing the whole domain; not tried.
- Thin-cell counts and aspect ratios are for L = 3 mm. The L-mapping scales the
  cells above the tissue by L / 3 mm (0.67 - 1.33 over E3c's members), so other
  members' counts differ slightly near the thresholds.
- The reference is E3c's 1 nm certificate from the double-precision ball
  arithmetic of `fast_check` (rigorous under its assumptions A1 - A4); no
  256-bit computation was run here.
- Timings were measured with 4 concurrent processes while another experiment
  trained on the GPU; they are indicative.
