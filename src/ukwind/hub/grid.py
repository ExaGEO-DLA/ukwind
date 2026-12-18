"""The hub-height grid: ERA5's regular 0.25° box (`hub.area`), which every reference is averaged
onto.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse

from ukwind import paths


RES = 0.25
NORTH, WEST, SOUTH, EAST = paths.config("hub")["area"]


def latitudes() -> np.ndarray:
    """Box latitudes, south to north."""
    return np.round(np.arange(SOUTH, NORTH + RES / 2, RES), 6)


def longitudes() -> np.ndarray:
    """Box longitudes, west to east."""
    return np.round(np.arange(WEST, EAST + RES / 2, RES), 6)


def averaging_matrix(lat: np.ndarray, lon: np.ndarray) -> scipy.sparse.csr_matrix:
    """Sparse (box cells, source points) matrix that averages finer-grid points onto the box.

    Each source point (any shape, flattened) goes to the box cell whose centre is nearest,
    i.e. the 0.25° cell it lies in; points outside the box are dropped. Rows of cells with
    no source point are empty, so `matrix @ values` is 0 there: use `average_onto_box`,
    which sets them to NaN.
    """
    lat, lon = np.ravel(lat), np.ravel(lon)
    iy = np.rint((lat - SOUTH) / RES).astype(np.int64)
    ix = np.rint((lon - WEST) / RES).astype(np.int64)
    ny, nx = latitudes().size, longitudes().size
    inside = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
    rows = (iy * nx + ix)[inside]
    cols = np.flatnonzero(inside)
    counts = np.bincount(rows, minlength=ny * nx).astype(np.float64)
    weights = 1.0 / counts[rows]
    return scipy.sparse.csr_matrix((weights, (rows, cols)), shape=(ny * nx, lat.size))


def average_onto_box(matrix: scipy.sparse.csr_matrix, values: np.ndarray) -> np.ndarray:
    """(..., source points) -> (..., lat, lon) box means; NaN where a cell has no valid source.

    NaN source values are left out of the mean (so a cell half outside a domain averages
    the half inside it).
    """
    values = np.asarray(values, dtype=np.float64)
    flat = values.reshape(-1, values.shape[-1])
    valid = np.isfinite(flat)
    total = (matrix @ np.where(valid, flat, 0.0).T).T
    weight = (matrix @ valid.T.astype(np.float64)).T
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(weight > 0, total / weight, np.nan)
    return mean.reshape(*values.shape[:-1], latitudes().size, longitudes().size).astype(np.float32)
