# MIDAS Open UK hourly wind

Source: CEDA `ukmo-midas-open`, `uk-hourly-weather-obs`, dataset version 202607 (BADC-CSV).
Station metadata comes from `midas-open_uk-hourly-weather-obs_dv-202607_station-metadata.csv`.
Source column names are mapped in `config.yaml` under `midas.columns`.

## `midas_wind.parquet` (from `data.midas.convert`)

1,544 stations and 93.6M rows. Times run from 1875 to 2025 and are naive UTC.

| Column | Source | Notes |
| --- | --- | --- |
| `timestamp` | `ob_time` | hourly |
| `src_id` | `src_id` | 5-digit zero-padded string |
| `wind_speed_raw` | `wind_speed` | as reported |
| `wind_speed_m_s` | derived | knots × 0.514444 unless the unit code is m/s |
| `wind_speed_unit_id` | `wind_speed_unit_id` | 4 or missing = knots (nearly all rows); 0/1 = m/s; any other code = NaN speed |
| `wind_direction` | `wind_direction` | degrees, "from" convention; set to NaN when speed is 0 (calm) |
| `quality` | `rec_st_ind` | record status, mostly 1011/1001. **Not filtered.** |
| `version` | `version_num` | QC version; duplicates keep version 1 over 0 |
| `station_name`, `latitude`, `longitude`, `height`, `start_date`, `end_date` | metadata | `height` = station elevation (m) |

Duplicate (station, hour) rows are dropped, keeping the last one.

## `matched.parquet` (from `validation.match`)

1,239 stations, 67.3M station-hours, 1984–2025: the MIDAS hours that have an ERA5 value.
51.1M of them, at 1,165 stations, have an observed speed; the rest are rows with no usable wind speed, which the scores skip.
MIDAS columns are renamed to `obs_wind_speed_m_s` and `obs_wind_direction`. The file adds `era5_u10`, `era5_v10`,
`era5_wind_speed_m_s`, `era5_wind_direction`, `elevation_class` (<100, 100–300, >300 m) and `distance_to_coast` (km).
Bias = ERA5 − MIDAS. Load it with `match.load()`, never `pd.read_parquet`, because the full file needs more than 15 GB of RAM.

## Caveats

- These are point observations: exposure, sheltering and instrument changes all affect them, and ERA5 can't resolve any of that.
- The quality flags are kept but not used yet, so suspect values are still in the data.
