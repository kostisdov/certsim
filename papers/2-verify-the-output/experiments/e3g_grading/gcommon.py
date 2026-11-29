"""Shared definitions for E3g: E3c's family on certificate grids of different grading.

``default_grid`` grades the tensor grid towards the electrode edge r = a and the
electrode's two z-ends (tip z = 0 and top z = L): near each such point the
spacing is h0 + kappa * distance (kappa = 0.25), capped by h_fine = 0.25 mm in
the lesion zone. E3c uses h0 = 1 nm. Here h0 (the minimum spacing, "h_min") is
the only thing that changes; everything else is default_grid's. As in E3c, every
member of one grading shares one index grid: the reference grid (rho = 2.8,
L = 3 mm) with its z-lines above the tissue mapped piecewise linearly so that
the top of the electrode lies at L.
"""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E3C = HERE.parent / "e3c_operator"
sys.path.insert(0, str(E3C))

from certsim.solver import default_grid  # noqa: E402
from certsim.spec import element_masks, node_masks  # noqa: E402
from common import DEGREE, L0, sample_sets, spec_for  # noqa: E402

# tag -> h0 [m]
GRADINGS = {"1nm": 1e-9, "100nm": 1e-7, "1um": 1e-6, "10um": 1e-5, "30um": 3e-5, "100um": 1e-4}


@lru_cache(maxsize=None)
def reference_grid(tag):
    return default_grid(spec_for(2.8, L0), h0=GRADINGS[tag])


def grid_for(tag, L):
    """Same mapping as e3c common.grid_for, on the grid of grading ``tag``."""
    r, z0 = reference_grid(tag)
    ztop = z0[-1]
    z = z0.copy()
    lower = (z0 > 0) & (z0 < L0)
    upper = (z0 > L0) & (z0 < ztop)
    z[lower] = z0[lower] * (L / L0)
    z[upper] = L + (z0[upper] - L0) * (ztop - L) / (ztop - L0)
    z[z0 == L0] = L
    assert np.all(np.diff(z) > 0)
    return r.copy(), z


def masks_for(tag, L):
    r, z = grid_for(tag, L)
    return node_masks(spec_for(2.8, L), r, z, DEGREE)


def node_shape(r, z, p=DEGREE):
    return (p * (len(z) - 1) + 1, p * (len(r) - 1) + 1)


def cell_stats(tag, L=L0):
    """Thin-cell counts and aspect ratios of the active cells of one grid."""
    r, z = grid_for(tag, L)
    hr, hz = np.diff(r), np.diff(z)
    HZ, HR = np.meshgrid(hz, hr, indexing="ij")
    act, _ = element_masks(spec_for(2.8, L), r, z)
    hmin = np.minimum(HZ, HR)
    aspect = np.maximum(HZ, HR) / hmin
    out = dict(h0=GRADINGS[tag], lines_r=len(r), lines_z=len(z), nodes=list(node_shape(r, z)),
               n_nodes=int(np.prod(node_shape(r, z))), active_cells=int(act.sum()),
               min_spacing_r=float(hr.min()), min_spacing_z=float(hz.min()),
               max_aspect_active=float(aspect[act].max()))
    for lab, t in (("10nm", 1e-8), ("100nm", 1e-7), ("1um", 1e-6), ("10um", 1e-5)):
        out[f"thinner_than_{lab}"] = int(((hmin < t) & act).sum())
    for lim in (1e2, 1e3, 1e4, 1e5):
        out[f"aspect_above_{lim:.0e}"] = int(((aspect > lim) & act).sum())
    return out


__all__ = ["DEGREE", "L0", "GRADINGS", "sample_sets", "spec_for", "reference_grid", "grid_for",
           "masks_for", "node_shape", "cell_stats", "E3C", "HERE"]
