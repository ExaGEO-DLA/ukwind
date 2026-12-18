"""The UK box on the regular 0.25° grid of ECMWF open data and ERA5.

Every forecast system is stored on this box so they can be compared point for point:
open data fields are cropped, and AIFS's N320 output is interpolated with the rows of
earthkit-regrid's N320 -> 0.25° matrix that fall inside the box.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np
import scipy.sparse

from ukwind import paths


RES = 0.25
NORTH, WEST, SOUTH, EAST = paths.config("forecast")["area"]
_FIND_LOCK = threading.Lock()


def find_matrix(source: dict, target: dict, method: str = "linear"):
    """earthkit-regrid's interpolation matrix and target shape, one thread at a time.

    Concurrent first calls of `earthkit.regrid.db.find` race on its download cache, and most
    of them return None ("cache file lost"); the input threads of `aifs_ens` hit this when
    their GRIB files come from a local cache all at once.

    This is the project's only call into earthkit-regrid, which Earthkit 1.0 deprecates in
    favour of `earthkit.geo.regrid` (earthkit-geo >= 1). It stays until anemoi-inference
    allows that: anemoi-transform (0.5.1) requires earthkit-regrid, earthkit-geo and
    earthkit-data < 1. earthkit-geo's "precomputed" backend keeps the same download cache.
    """
    from earthkit.regrid.db import find

    with _FIND_LOCK:
        matrix, shape = find(source, target, method)
    if matrix is None:
        raise RuntimeError(f"earthkit-regrid returned no {method} matrix from {source} to {target}")
    return matrix, shape


def latitudes() -> np.ndarray:
    """Box latitudes, south to north."""
    return np.arange(SOUTH, NORTH + RES / 2, RES)


def longitudes() -> np.ndarray:
    """Box longitudes in -180..180, west to east."""
    return np.arange(WEST, EAST + RES / 2, RES)


def _rows(global_lat: np.ndarray, global_lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the box in a global grid with the given (possibly 0..360) coordinates."""
    lon = np.where(global_lon >= 180, global_lon - 360, global_lon)
    iy = np.concatenate([np.flatnonzero(np.isclose(global_lat, la)) for la in latitudes()])
    ix = np.concatenate([np.flatnonzero(np.isclose(lon, lo)) for lo in longitudes()])
    assert iy.size == latitudes().size and ix.size == longitudes().size
    return iy, ix


def crop_open_data(values: np.ndarray) -> np.ndarray:
    """(..., 721, 1440) open data field (lat 90 -> -90, lon -180 -> 179.75) -> (..., lat, lon) box.
    """
    iy, ix = _rows(np.linspace(90, -90, 721), np.arange(-180, 180, RES))
    return values[..., iy[:, None], ix[None, :]].astype(np.float32)


@lru_cache(maxsize=1)
def n320_matrix() -> scipy.sparse.csr_matrix:
    """Sparse (box points, N320 points) linear interpolation, as ekr.interpolate does globally."""
    matrix, shape = find_matrix({"grid": "N320"}, {"grid": [RES, RES]})
    assert list(shape) == [721, 1440]
    iy, ix = _rows(np.linspace(90, -90, 721), np.arange(0, 360, RES))
    return matrix.tocsr()[(iy[:, None] * 1440 + ix[None, :]).ravel()]


def n320_to_box(values: np.ndarray, batch: int = 16) -> np.ndarray:
    """(..., N320 points) -> (..., lat, lon) box, `batch` fields at a time to bound memory."""
    values = np.asarray(values)
    flat = values.reshape(-1, values.shape[-1])
    matrix = n320_matrix()
    out = np.concatenate(
        [(matrix @ flat[i:i + batch].astype(np.float64).T).T for i in range(0, len(flat), batch)]
    )
    return out.reshape(*values.shape[:-1], latitudes().size, longitudes().size).astype(np.float32)
