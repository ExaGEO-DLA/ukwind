# UKV 10 m wind

Source: CEDA `ukmo-nwp`, `ukv-grib`: the Met Office UKV operational forecasts, GRIB2, from 2016-03-22 to about two days before today.
Files are at `https://dap.ceda.ac.uk/badc/ukmo-nwp/data/ukv-grib/YYYY/MM/DD/`. Reading them needs a CEDA token (`CEDA_TOKEN=` in `.env`).
The fields the downloader knows are in `FIELDS` in `ukwind.data.ukv.download` (`--list-fields`). The selection defaults are under `ukv` in `config.yaml`.

## Archive

8 runs a day (00, 03, …, 21 UTC), ~21 GB a day, ~69 TB in all. Each run is split into `Wholesale` groups, and each group by lead time:
the plain file holds 0–36 h, `T54` 37–54 h, and `T120` 55–120 h (03 and 15 UTC runs only). Lead times are counted in minutes.

| Group | Holds | Fields used here |
| --- | --- | --- |
| `Wholesale1` | screen and 10 m fields, mean sea level pressure | `ws10`, `wdir10`, `t_screen`, `rh_screen`, `prmsl` |
| `Wholesale2` | radiation and cloud | `sdswrf`, `sdlwrf`, `tcc` |
| `Wholesale3` | fifteen pressure levels (~65% of the volume) | `ws_pl`, `wdir_pl`, `t_pl`, `gh_pl` |
| `Wholesale4` | gusts | `gust10`, `gust10_max` |

`constants/constant_u1096_ng_umqv_Wholesale.grib` holds the orography (m) and land fraction (0–1).

## Downloaded files (`data/raw/ukv/`, from `data.ukv.download`)

`YYYY/MM/DD/YYYYMMDDHHMM_<field>.grib`: only the selected messages of one run, one per lead time.
So far: `ws10` and `wdir10` at lead times 0–2 h of every run, 2016-03-22 to 2026-10-21: 60,146 files, 79 GB.

- Grid: transverse Mercator with the British National Grid's parameters (EPSG:27700), 548 × 704 cells at 2 km.
  It covers x −238 to 856 km and y −184 to 1,222 km, about 48–60.6N and 13.6W–6.3E, so Shetland is inside. The archive is regridded from UKV's native 1.5 km grid.
- `grid.open_field(path)` returns `si10` as (step, y, x) with x/y in metres and 2-D latitude/longitude. `grid.load_constants()` reads the constants file.
- `ws10` (m/s) and `wdir10` (degrees, the direction the wind blows **from**, relative to true north). UKV gives speed and direction, not u/v.

## `ukv_stations.parquet` (from `validation.ukv_match`)

UKV at the nearest 2 km cell of every MIDAS station in `matched.parquet`, one row per station, run and lead time.
112.3M rows from 30,088 runs, 2016-03-22 to 2026-10-21.

| Column | Notes |
| --- | --- |
| `run` | run start, naive UTC |
| `lead_h` | lead time in hours |
| `timestamp` | `run` + `lead_h` |
| `src_id` | MIDAS station |
| `ukv_wind_speed_m_s`, `ukv_wind_direction` | from `ws10` and `wdir10` |

## `ukv_matched.parquet` (from `validation.ukv_match`)

474 stations, 22.0M station-hours, 2016-03-22 to 2025-12-31 (`matched.parquet` ends with MIDAS in 2025).
13.6M of them, at 347 stations, have an observed speed; the other 127 stations report none in these years.
`matched.parquet` (MIDAS + ERA5) inner-joined with UKV on station and hour, so all three cover the same station-hours.
Each hour takes the run with the shortest lead, up to `ukv.max_lead` (2 h), which makes the 3-hourly runs one continuous hourly series.
It adds `run`, `lead_h`, `ukv_wind_speed_m_s`, `ukv_wind_direction`, `ukv_orography` (m) and `ukv_land_fraction` of the station's cell.
Bias = UKV − MIDAS. Load it with `ukv_match.load()`. Both files are rebuilt from scratch on each run (~1 h).

Pooled scores on these station-hours (`summary.model_scores`; direction error is the median absolute difference at observed speeds above 3 m/s):

| Model | Bias (m/s) | RMSE (m/s) | Correlation | Direction error (°) |
| --- | --- | --- | --- | --- |
| ERA5 | +0.16 | 2.35 | 0.72 | 11.2 |
| UKV | −0.10 | 1.81 | 0.84 | 10.0 |

## UKV height levels at the wind units (`data/raw/power/ukv/`, from `energy.ukv_download`)

Source: Microsoft Planetary Computer, collection `met-office-uk-deterministic-height` (no key; a SAS token is fetched for each session). This is the operational UKV as the Met Office publishes it, not the CEDA archive above: hourly runs, and for each run and lead time one netCDF file per field with 33 heights above the ground (5 m to 6 km) on a 2 km Lambert azimuthal equal-area grid (1042 × 970 cells, centred at 54.9N 2.5W). The archive held every hour of 2025 when it was downloaded in December 2026. `hub.download` reads the same files for the hub-height comparison.

`<YYYYMMDD>.parquet`: one row per located wind unit (`sites.read()`) and hour of the day.

| Column | Notes |
| --- | --- |
| `unit` | Elexon BM unit |
| `time` | valid time, naive UTC, on the hour |
| `lead_h` | 0: the T+0 files of the run at `time`; 1: the T+1 files of the run before, where T+0 is missing |
| `u_<h>`, `v_<h>` | wind components (m/s, eastward and northward) at `h` m above the ground, for every height of `power.ukv_heights` (10–300 m) |

- The files give the speed (`wind_speed`) and the direction the wind blows from (`wind_from_direction`, CF: relative to true north) on separate files, about 40 and 52 MB an hour. The components are made at the four grid cells around the unit and interpolated bilinearly in x and y, as ERA5's components are.
- Both files of 2025 are about 0.8 TB to fetch; the samples kept are about 0.3 GB. On the cluster a month takes about 20 min with 8 hours fetched at once, and twelve months run as separate jobs.
- The 10 m wind here is interpolated from the model levels; CEDA's `ws10` is the 10 m diagnostic. At the wind farms on 2025-01-01 the two correlate at 0.97, with this one about 6 % slower.

## Caveats

- 840 runs (2.7%) are missing from the archive, including 67 whole days, mostly in 2022 (347 runs) and 2023 (157). The series has gaps there.
- The files set `jScansPositively`, but the first row is the northernmost. `grid.py` handles this.
- Lead times are in minutes. Set `stepUnits` to `h` before reading `endStep` with ecCodes.
- UKV is an operational model, upgraded several times since 2016, so unlike ERA5 its series is not homogeneous.
- Lead times 0–2 h stay close to the analysis. Longer leads add forecast error, so scores here are not forecast skill.
- 2 km orography still smooths summits, so UKV underestimates wind at high stations, though far less than ERA5: at the 7 stations above 500 m the bias is −2.5 m/s for UKV and −6.7 m/s for ERA5.
- 4 matched stations lie north of 60N (Shetland): inside the UKV grid, but given an edge cell of ERA5's.
- 177 stations report every hour and 170 only at 09 UTC. The once-a-day stations are calm, low-lying sites where both models are too fast, so scores by hour of day jump at 09 UTC unless they are left out (`summary.reporting_hours`).
