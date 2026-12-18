"""Open downloaded UKV GRIB files as (step, y, x) arrays on the British National Grid.

The archive's GRIB files use a 2 km transverse Mercator grid (548 x 704) whose
parameters are those of the British National Grid (origin 49N 2W, false origin
400 km E, -100 km N). ecCodes gives no lat/lon for it, and the files set
`jScansPositively`, yet the first row is the northernmost one (Y1 = 1222 km,
Y2 = -184 km): checked against the orography in the constants file, where only
north-first puts Ben Nevis, Snowdon and the Cairngorms on high ground.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

from ukwind import paths
from ukwind.data.era5 import _grib  # noqa: F401  (ecCodes DLL setup, before cfgrib opens a file)

NX, NY = 548, 704
SPACING = 2000.0  # m
X = -238_000.0 + SPACING * np.arange(NX)
Y = 1_222_000.0 - SPACING * np.arange(NY)  # north to south, in file order
CRS = "EPSG:27700"


def coords() -> dict[str, tuple]:
    """x/y in BNG metres, plus 2-D latitude/longitude (WGS84)."""
    xx, yy = np.meshgrid(X, Y)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(xx, yy)
    return {
        "x": ("x", X, {"units": "m", "crs": CRS}),
        "y": ("y", Y, {"units": "m", "crs": CRS}),
        "latitude": (("y", "x"), lat.astype("float32")),
        "longitude": (("y", "x"), lon.astype("float32")),
    }


def cells(latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row and column of the UKV cell nearest each point, and whether it is inside the grid."""
    to_grid = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    x, y = to_grid.transform(np.asarray(longitude), np.asarray(latitude))
    row = np.rint((Y[0] - y) / SPACING).astype(int)
    col = np.rint((x - X[0]) / SPACING).astype(int)
    inside = (row >= 0) & (row < NY) & (col >= 0) & (col < NX)
    return row, col, inside


def load_constants(path: str | Path | None = None) -> xr.Dataset:
    """Model orography (m) and land fraction (0-1) on the UKV grid.

    `path` defaults to `ukv.constants_path`; fetch it with
    `python -m ukwind.data.ukv.download --constants`.
    """
    import eccodes

    path = paths.resolve(path or paths.config("ukv")["constants_path"])
    fields = {}
    with Path(path).open("rb") as handle:
        while (message := eccodes.codes_grib_new_from_file(handle)) is not None:
            try:
                discipline = eccodes.codes_get(message, "discipline")
                values = eccodes.codes_get_values(message).reshape(NY, NX).astype("float32")
            finally:
                eccodes.codes_release(message)
            # Discipline 2 (land surface) parameter 0 is the land cover fraction.
            fields["land_fraction" if discipline == 2 else "orography"] = (("y", "x"), values)
    return xr.Dataset(fields, coords=coords())


def open_field(path: str | Path) -> xr.Dataset:
    """Load one downloaded `<run>_<field>.grib` with gridded x/y coordinates."""
    with xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""}) as raw:
        if raw.sizes.get("values") != NX * NY:
            raise ValueError(
                f"{path}: expected {NX * NY} grid points, got {raw.sizes.get('values')}"
            )
        data_vars = {
            name: (
                var.dims[:-1] + ("y", "x"),
                var.values.reshape(var.shape[:-1] + (NY, NX)),
                var.attrs,
            )
            for name, var in raw.data_vars.items()
        }
        ds = xr.Dataset(
            data_vars,
            coords={k: v for k, v in raw.coords.items() if "values" not in v.dims},
            attrs=raw.attrs,
        )
    return ds.assign_coords(coords())
