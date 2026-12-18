# ERA5 10 m wind

Source: CDS `reanalysis-era5-single-levels`, hourly `10m_u/v_component_of_wind`, GRIB.
Requested box is 62N, 11W to 49.5N, 2.5E (`era5.area` in `config.yaml`).

## Processed stores

| Store | Layout | Used by |
| --- | --- | --- |
| `era5_wind.zarr` | chunks of 24 h × 50 × 50 cells | EDA notebook, `land_sea` (reference grid) |
| `era5_wind_ts.zarr` | Zarr v3, ~5-year shards, one chunk per cell | `validation.match` |

- Variables: `u10` (eastward) and `v10` (northward) only, in m/s.
- Grid: 0.25°, 43 lat × 55 lon, **49.5–60.0N**, 11W–2.5E. This is narrower than the request because convert keeps only the lat/lon points that every GRIB file shares.
- Time: hourly, 1984-01-01 00:00 to 2025-12-31 23:00 UTC (315,600 steps).

## Derived (in `matched.parquet`, not stored in Zarr)

- `era5_wind_speed_m_s` = sqrt(u10² + v10²).
- `era5_wind_direction`: degrees clockwise from north, the direction the wind blows **from** (`ukwind.wind`).

## Power-model inputs (`data/raw/power/`, `ukwind.energy.download`)

Hourly GRIB over the same box, for `power.year` (2025), read straight from GRIB by the power modules.

| File | Source | Variables |
| --- | --- | --- |
| `era5_<year>.grib` | single levels | 10 and 100 m u/v wind (m/s), 2 m temperature and dew point (K), surface pressure (Pa) |
| `era5_orography.grib` | single levels, one hour | surface geopotential (m²/s²) |
| `era5_inputs_<year>.grib` (`--inputs`) | single levels | skin temperature (K) |
| `era5_levels_<year><month>.grib` (`--inputs`) | pressure levels 1000, 925, 850 hPa (`power.input_levels`) | u/v wind (m/s), temperature (K), specific humidity (kg/kg), geopotential (m²/s²) |

- The `--inputs` fields are for comparing the inputs of the weather-to-power models (`energy.quantile_models`); every one of them is also an AIFS output.
- A pressure level can lie below the ground (1000 hPa on high ground or in a deep low), where ERA5 extrapolates it. Compare its geopotential with the orography and the surface pressure before using it.
- `data/raw/power/ukv/` holds the UKV wind at each unit for the same year, which `energy.ukv_power` sets against ERA5's (`energy.ukv_download`; see `UKV_DATASET_METADATA.md`).

## Caveats

- Stations north of 60N (Shetland) lie outside the grid. `nearest` matching gives them an edge cell, and `land_sea` sets their sea fraction to NaN.
- Coastal cells mix land and sea. Use the land-sea mask (`data/raw/era5_lsm/`) to check how much sea is in a station's cell.
- ERA5's orography is smoothed, so it underestimates winds at high-elevation stations.
