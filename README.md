# ukwind

How well can AI weather models forecast the power of Britain's wind farms? ukwind starts from
the 10 m wind, checked against Met Office weather stations, moves up to turbine hub height
(10–300 m), and ends with the output of each wind farm, scored against what Elexon metered. The
main model is ECMWF's AIFS ensemble, compared with ECMWF's physics-based IFS ensemble, the
ERA5 reanalysis and the Met Office UKV model.

This is the first teaser project of a PhD in the ExaGEO Doctoral Landscape Award at the
University of Glasgow. Solar power will be a separate repository.

| Part | What it covers | State |
| --- | --- | --- |
| ERA5 vs stations | ERA5 10 m wind against 1,165 MIDAS stations, 1984–2025 (51M hours) | working |
| UKV vs stations | Met Office UKV (2 km) against MIDAS and ERA5 on the same hours, 2016–2025 (347 stations, 13.6M hours) | working |
| Ensemble forecasts | IFS ENS, operational AIFS ENS and AIFS ENS v2 run locally, against MIDAS, July–December 2025 | working |
| AIFS case study | AIFS ENS v2 over the UK for one date, 100 m and hub-height wind | exploratory, GPU |
| Hub-height wind | every way of getting 150 m wind, against ERA5 model levels, CERRA and UKV, July and December 2025 | exploratory |
| Wind farms | Elexon metered output of GB wind farms since 2019, 236 of 239 units located, with curtailment | exploratory |
| Power models | from ERA5 or UKV wind to each unit's output, as a power curve or as quantiles, 2025 (179 units) | working |
| Power forecasts | ensemble members turned into wind-farm power, then scored against Elexon | working |

## Setup

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e . -c constraints.txt              # core
pip install -e ".[aifs]" -c constraints.txt      # GPU only; then flash-attn, see pyproject.toml
pip install --no-deps anemoi-transform==0.5.1    # GPU only; see constraints.txt
pip install healpy -c constraints.txt            # GPU only; anemoi-transform needs it
```

On Linux, use `python3.12 -m venv .venv` and `.venv/bin/pip`. Python 3.12 is the version the
`aifs` extra is known to work with. The Linux `eccodes` wheel ships its own ecCodes, so
`ecmwflibs` is only installed on Windows. `data/` can be a symlink to a bigger disk.

Always install with `constraints.txt`. It pins the versions that made the processed files and
notebooks. An unpinned upgrade has broken things before: pandas 3.1 changed `Series.map` on
strings and broke the wind-farm name matching.

Most sources need no key. The ones that do:

- ERA5 and CERRA (Copernicus Climate Data Store): a key in `~/.cdsapirc`.
- MIDAS (CEDA): a token in `TOKEN_CEDA`.
- UKV (CEDA): `CEDA_TOKEN=` in the git-ignored `.env`, else the environment.

CEDA tokens expire after 3 days, so a failed CEDA download is often an expired token. Never
commit any of these.

## How the code is organised

```text
config.yaml        every data path (relative to the repo root), area, date range and option
src/ukwind/        the package: data/ (one module per source), validation, forecast, hub, energy,
                   and the shared paths, files, wind and style modules
notebooks/         exploration/, validation/, forecast/, hub_height/
docs/              variables, units and caveats of each dataset
scripts/           publish.sh, for public releases
data/, outputs/    not tracked
```

- Every runnable module is a command, `python -m ukwind.<module>`, and `--help` prints its
  docstring: what it reads, what it writes and the method in full.
- `download` steps write `data/raw/`. `convert`, `rechunk`, `build` and `match` write
  `data/processed/`. Each step skips work that is already done, so a stopped run resumes. To redo
  a step, delete its output, or pass `--overwrite` or `--rebuild` where the module has one.
- The module that writes a processed file also has the `load()` that reads it back, and the
  notebooks use that.
- Notebooks only read. A notebook gets its tables from a `summary` module and its figures from a
  `plots` module, next to the code that makes its data (for example `ukwind.data.ukv.summary`
  and `ukwind.data.ukv.plots` for `ukv_eda`).
- Shared code: `ukwind.style` has the figure style, UK maps and data credits, `ukwind.files` the
  safe writers and a memory-saving parquet reader, and `ukwind.wind` speed and direction from u
  and v.

## Pipeline

One row per command. Paths are under `data/`.

| Command (`python -m ukwind.…`) | Reads | Writes | Notebook |
| --- | --- | --- | --- |
| `data.era5.download`, `data.era5.download_lsm` | Copernicus CDS | `raw/era5/`, `raw/era5_lsm/` | |
| `data.era5.convert` | `raw/era5/` | `processed/era5_wind.zarr` | `exploration/era5_eda` |
| `data.era5.rechunk` | `processed/era5_wind.zarr` | `processed/era5_wind_ts.zarr` | |
| `data.midas.download` | CEDA | `raw/midas/` | |
| `data.midas.convert` | `raw/midas/` | `processed/midas_wind.parquet` | `exploration/midas_eda` |
| `validation.match` | `era5_wind_ts.zarr`, `midas_wind.parquet` | `processed/matched.parquet` | `validation/era5_vs_midas` |
| `data.ukv.download` | CEDA | `raw/ukv/` | `exploration/ukv_eda` |
| `validation.ukv_match` | `raw/ukv/`, `matched.parquet` | `processed/ukv_stations.parquet`, `processed/ukv_matched.parquet` | `validation/ukv_vs_midas`, `exploration/ukv_eda` |
| `forecast.opendata` | ECMWF open data | `processed/forecasts/{ifs-ens,aifs-ens}/` | |
| `forecast.aifs_ens` (GPU) | ECMWF open data, `raw/aifs/` | `processed/forecasts/aifs-ens-v2/` | |
| `validation.ensemble` | `processed/forecasts/`, `midas_wind.parquet`, `era5_wind.zarr`, `ukv_stations.parquet` | `processed/ens_midas.parquet` | `forecast/aifs_vs_ifs` |
| `forecast.case` (GPU) | ECMWF open data, `raw/aifs/` | `processed/aifs_case/<start>/`, `raw/aifs_case/<start>/` | `forecast/aifs_ens_uk_wind` |
| `hub.download` | Copernicus CDS, Planetary Computer | `raw/hub/` | |
| `hub.build` | `raw/hub/` | `processed/hub/<YYYYMM>.zarr` | `hub_height/hub_height_methods`, `hub_height/hub_height_validation` |
| `data.elexon.download` | Elexon Insights API | `raw/elexon/` | `exploration/elexon_eda` |
| `data.neso.download`, `data.repd.download`, `data.emodnet` | NESO, gov.uk, EMODnet | `raw/neso/`, `raw/repd/`, `raw/emodnet/` | |
| `data.sites` | `raw/elexon/`, `raw/neso/`, `raw/repd/`, `raw/emodnet/` | `processed/wind_sites.parquet` | `exploration/elexon_eda` |
| `validation.farm_match` | `raw/ukv/`, `era5_wind_ts.zarr`, `wind_sites.parquet` | `processed/farm_wind.parquet` | `exploration/elexon_eda` |
| `data.twp.build` | `processed/wind_sites.parquet`, `raw/twp/`, `raw/repd/` | `processed/wind_turbines.parquet` | `exploration/twp_eda` |
| `energy.download` | Copernicus CDS | `raw/power/` | |
| `energy.build` | `raw/power/`, `processed/wind_turbines.parquet`, `raw/elexon/`, `raw/neso/` | `processed/power_baseline.parquet` | `validation/power_vs_elexon` |
| `energy.forecast` | `processed/forecasts/`, `raw/power/era5_orography.grib`, `processed/power_baseline.parquet`, `processed/wind_turbines.parquet` | `processed/power_forecast.parquet` | `validation/power_forecast` |
| `energy.quantile_models` | `raw/power/`, `processed/power_baseline.parquet`, `processed/wind_turbines.parquet` | `processed/power_quantiles.parquet`, `processed/power_quantiles_folds.parquet` | `validation/power_quantiles` |
| `energy.input_sets` | `raw/power/` (with `--inputs`), `processed/power_baseline.parquet`, `processed/wind_turbines.parquet` | `processed/power_input_sets.parquet`, `processed/power_input_sets_folds.parquet` | `validation/power_input_sets` |
| `energy.ukv_download` | Planetary Computer, `processed/wind_sites.parquet` | `raw/power/ukv/` | |
| `energy.ukv_power` | `raw/power/ukv/`, `raw/power/`, `processed/power_baseline.parquet`, `processed/wind_turbines.parquet` | `processed/power_ukv.parquet`, `processed/power_ukv_folds.parquet` | `validation/power_ukv` |
| `energy.forecast_quantiles` | `processed/forecasts/{aifs-ens,aifs-ens-v2}/`, `processed/power_forecast.parquet`, `raw/power/`, `processed/power_baseline.parquet`, `processed/wind_turbines.parquet` | `processed/power_forecast_quantiles.parquet` | `validation/power_forecast_quantiles` |

## ERA5 against weather stations

```powershell
python -m ukwind.data.era5.download --start-year 2020 --end-year 2025   # repeat per block of years
python -m ukwind.data.era5.download_lsm
python -m ukwind.data.midas.download

python -m ukwind.data.era5.convert      # GRIB -> data/processed/era5_wind.zarr
python -m ukwind.data.era5.rechunk      # -> era5_wind_ts.zarr, chunked per cell for fast station reads
python -m ukwind.data.midas.convert     # CSV -> midas_wind.parquet; rereads a station whose CSVs are newer
python -m ukwind.validation.match       # -> matched.parquet (--method nearest|linear)
```

Then open `notebooks/validation/era5_vs_midas.ipynb`. It needs about 3 GB of RAM.

## UKV

The CEDA UKV archive is about 21 GB a day, 69 TB since 2016. The downloader fetches only the
GRIB messages it needs, with HTTP range requests, and skips files it already has, so a run
stopped by an expired token resumes with the same command.

```powershell
python -m ukwind.data.ukv.download --list-fields                     # fields it knows
python -m ukwind.data.ukv.download --constants                       # orography, land fraction
python -m ukwind.data.ukv.download --start 2016-03-22 --end 2026-10-21 --steps 0 2   # 10 m speed and direction, ~79 GB
python -m ukwind.validation.ukv_match   # -> ukv_stations.parquet, ukv_matched.parquet (~1 h, rebuilt each run)
```

Then open `notebooks/validation/ukv_vs_midas.ipynb`. The archive, grid and caveats are in
`docs/UKV_DATASET_METADATA.md`.

## Ensemble forecasts

IFS ENS, the operational AIFS ENS and AIFS ENS v2 run locally are checked against MIDAS on the
same start dates, members (1–10), lead times (+6 to +120 h) and stations. ECMWF open data goes
back to mid-2025 and MIDAS Open ends in 2025, so the start dates are July to December 2025
(`forecast` in `config.yaml`).

```powershell
python -m ukwind.forecast.opendata      # IFS ENS and operational AIFS ENS -> data/processed/forecasts/ (~4 min per run)
python -m ukwind.forecast.aifs_ens      # local AIFS ENS v2, GPU (~5 min per start date)
python -m ukwind.validation.ensemble    # adds the ERA5 and UKV references -> ens_midas.parquet (cached per run; --rebuild)
```

Then open `notebooks/forecast/aifs_vs_ifs.ipynb`. Its extra tables come from
`ukwind.validation.ensemble_summary`. The distance to the nearest onshore farm needs the
thewindpower.net extract (see below).

- The local AIFS ENS v2 runs keep every output field over the UK, about 330 MB per start date,
  so a new variable means reading the store, not running the model again. Open data stores grow
  one variable at a time: add it to `forecast.params` and rerun `opendata`.
- Open data before about May 2026 lacks some AIFS ENS v2 inputs (10 hPa, snow depth, waves).
  `aifs_ens` fills them from ERA5 and a wave estimate. `--date 2026-10-12T00 --fill always`
  measures what that changes on a date that has every input.
- For the power forecasts, `forecast.hub_params` also downloads the 1000 and 925 hPa wind and
  geopotential, surface pressure and, for the operational AIFS ENS, the 100 m wind. IFS ENS open
  data has no 100 m wind for 2025.

## Hub-height wind

`notebooks/hub_height/hub_height_methods.ipynb` tries every way of getting wind at about 150 m:
log and power laws, Monin-Obukhov similarity, Gryning, interpolation between pressure or model
levels, and machine learning. It checks them over the UK for one month against three references:
ERA5 model levels, CERRA's 150 m level and UKV's 150 m level.
`notebooks/hub_height/hub_height_validation.ipynb` asks whether the random forest still works
outside its training data: at other times and places, trained on UKV instead of ERA5, in strong
wind, on very stable nights, on high ground and in the other month's winds. The months are
`hub.months` in `config.yaml` (July and December 2025).

```powershell
python -m ukwind.hub.download   # every month of hub.months: ERA5 and CERRA from the CDS, UKV height levels from the Planetary Computer
python -m ukwind.hub.build      # -> data/processed/hub/<YYYYMM>.zarr on the 0.25° ERA5 grid, one per month
```

- Both take `--month YYYY-MM`, and `download` takes `--step` for a single source.
- The ERA5 model levels come from MARS tape through the CDS, so expect hours in the queue.
- `build` leaves out sources that are not downloaded yet. Once they are, rerun it with
  `--overwrite`. It peaks at about 5 GB, so don't run it beside an AIFS run on a 16 GB machine.
- The notebooks cache their random-forest predictions next to the stores. Delete a cache file to
  retrain. The first run of the validation notebook trains eight forests and takes a while.
- Section 11 of the validation notebook applies the methods to AIFS ENS v2 forecasts from the
  same month, so it needs those stores.

## Wind farms and their output

Elexon's Insights API (public, no key) has the metered output of every GB wind BM unit for every
half hour since 2019. A large farm has several BM units.

```powershell
python -m ukwind.data.elexon.download                                              # metered output (B1610) and GB wind (FUELHH), 2019 to now, ~10 min
python -m ukwind.data.elexon.download --datasets PN BOALF MELS --start 2025-01 --end 2025-12   # planned output, instructions, export limits
```

Elexon doesn't say where the units are. NESO's wind forecast list names each unit, and the
Renewable Energy Planning Database (REPD) gives each site's position, turbines and start date, so
the code joins the three: Elexon unit, NESO name, REPD site. REPD often puts offshore farms tens
of km out, so offshore positions come from EMODnet's wind farm outlines. Farms whose names don't
match are fixed by hand in `src/ukwind/data/site_overrides.yaml`.

```powershell
python -m ukwind.data.neso.download   # NESO per-unit day-ahead forecasts (2018 on, ~30 min) and curtailment -> data/raw/neso/
python -m ukwind.data.repd.download   # latest REPD extract -> data/raw/repd/
python -m ukwind.data.emodnet         # outlines of the UK's offshore wind farms -> data/raw/emodnet/
python -m ukwind.data.sites           # -> data/processed/wind_sites.parquet: position, onshore or offshore, turbines per unit
python -m ukwind.validation.farm_match   # UKV and ERA5 10 m wind at each farm, hourly, 2025 -> data/processed/farm_wind.parquet (~3 min)
```

Then open `notebooks/exploration/elexon_eda.ipynb`. Metered output is not what the wind could
have produced: the system operator curtailed about 13 % of potential output in 2025, and more
than half at some Scottish farms. Fields and caveats are in `docs/ELEXON_DATASET_METADATA.md` and
`docs/WIND_SITES_METADATA.md`.

## Turbines and hub heights

No public source gives each farm's turbine model and hub height, so the group licensed an
extract of thewindpower.net (September 2024): every UK farm with its turbine and hub height, a
power curve for each turbine model, and the farm of each Elexon unit. The extract is not in this
repository and has no download step: unzip its three files into `data/raw/twp/`. Some of its
links and hub heights are wrong. `twp.build` fixes them from hand-checked entries in
`site_overrides.yaml`, each hub height with a cited source, and never guesses a missing one.

```powershell
python -m ukwind.data.twp.build      # after data.sites -> data/processed/wind_turbines.parquet
```

Then open `notebooks/exploration/twp_eda.ipynb`. Fields and caveats are in
`docs/TWP_DATASET_METADATA.md`.

## Power models

These models turn the wind at each unit into its output for 2025 (`power.year`). They are scored
against Elexon's metered output only in half hours with no curtailment, no balancing instruction
and the unit at its usual export limit, so curtailment and outages don't count as model error.
Each module's `--help` has the full method.

- `energy.build` is the baseline. It takes ERA5's 10 and 100 m wind to hub height with a power
  law and puts it through each unit's power curve. It also fits a curve for each farm to Elexon's
  own data, always with the scored month held out.
- `energy.quantile_models` predicts 20 quantiles of each unit's output from ERA5 at the unit,
  with binned curves, isotonic distributional regression, quantile regression forests and
  CatBoost. Each month from March is predicted by models trained on the months before it.
- `energy.input_sets` runs the forest on growing sets of ERA5 inputs that AIFS also gives, from
  the hub wind alone to the whole wind profile and the stability of the air, to find which inputs
  a power model needs.
- `energy.ukv_power` runs the same forest on Met Office UKV (2 km) wind instead of ERA5 (about
  31 km), to see when the finer wind helps. The UKV wind comes from the height-level files on the
  Microsoft Planetary Computer: no key, about 0.8 TB read for a year, 0.3 GB kept.

```powershell
python -m ukwind.energy.download                   # ERA5 wind, temperature, dew point, pressure and orography -> data/raw/power/ (~0.3 GB)
python -m ukwind.energy.build                      # after data.twp.build -> data/processed/power_baseline.parquet
python -m ukwind.energy.download --inputs          # pressure-level and skin-temperature fields for the input sets (~0.8 GB)
python -m ukwind.energy.quantile_models            # -> data/processed/power_quantiles.parquet; CatBoost takes hours
python -m ukwind.energy.input_sets                 # -> data/processed/power_input_sets.parquet; 15-45 min a set
python -m ukwind.energy.ukv_download --month 2025-01   # UKV 10-300 m wind at every unit, ~20 min a month
python -m ukwind.energy.ukv_power                  # -> data/processed/power_ukv.parquet; 15-45 min a set
```

Then open `power_vs_elexon`, `power_quantiles`, `power_input_sets` and `power_ukv` in
`notebooks/validation/`.

Long runs can be split into jobs: `quantile_models --models catboost_global` runs one model,
`input_sets` and `ukv_power` take `--sets`, and `ukv_download` takes one month at a time. The
table is written once every model or set has run. A model or set that has already run is
skipped, unless `energy.build` has rewritten the baseline since or you pass `--overwrite`.

## Power forecasts

`energy.forecast` puts each ensemble member's wind through the same curves, for the same units
and half hours as the baseline: every system and start date of the 10 m verification, members
1–10, +6 to +120 h. The hub wind comes from the 10 m and 1000/925 hPa winds, which all three
systems have. The fleet is scored with the fair CRPS and a paired bootstrap, with ERA5 power as a
reference, and `energy.calibration` calibrates each ensemble member by member.

`energy.forecast_quantiles` goes end to end. It drives the quantile forest with each AIFS ENS
member's 10 and 100 m wind, so the forecast is a mix of the members' distributions: the ensemble
covers the weather, the forest the step from weather to power. IFS ENS is left out because its
2025 open data has no 100 m wind.

```powershell
python -m ukwind.forecast.opendata             # with forecast.hub_params, ~4 min per run
python -m ukwind.energy.forecast               # after energy.build -> data/processed/power_forecast.parquet (cached per run; --rebuild)
python -m ukwind.energy.forecast_quantiles     # after energy.forecast -> data/processed/power_forecast_quantiles.parquet (cached per month; --rebuild)
```

Then open `notebooks/validation/power_forecast.ipynb` and `power_forecast_quantiles.ipynb`.

## AIFS case study

```powershell
python -m ukwind.forecast.case          # GPU: deterministic run, ensemble, IFS ENS and analyses -> data/processed/aifs_case/<init>/
```

Then open `notebooks/forecast/aifs_ens_uk_wind.ipynb`. The notebook only reads what the run
wrote, so plots can change without a GPU. The run keeps every AIFS output field and every GRIB
file it downloads (about 2 GB in `data/raw/aifs_case/<init>/`), so a rerun never downloads again,
even with `--overwrite`. It reads the checkpoint and `lsm.grib` from `data/raw/aifs/` and starts
from ECMWF open data. The date is `forecast.case_date`, or `--date`. The IFS analyses are stored
once the start date is 5 days old.

## Moving data between machines

`data/` holds many small files, which copy slowly on Windows. `ukwind.data.backup` packs each
item under `data/raw/` and `data/processed/` into one `.tar.zst` archive in a backup folder, such
as OneDrive or a USB drive, and unpacks them on the other machine.

```powershell
python -m ukwind.data.backup save      # repack only items that changed
python -m ukwind.data.backup status    # up to date, changed or not backed up
python -m ukwind.data.backup restore   # skips items that already exist; --force replaces them
python -m ukwind.data.backup restore raw/midas processed/matched.parquet   # just some items
```

The folder is `--dir`, else `UKWIND_BACKUP_DIR`, else `%OneDrive%\ukwind-backup`. Under WSL both
are also read from the Windows registry, so the same OneDrive folder works without setup.
`backup.exclude` in `config.yaml` lists what is left out. `backup.split` lists folders packed one
archive per entry: `raw/ukv` is packed per year, so new downloads only rewrite their year, and
`restore raw/ukv/2024` unpacks just that year.


## Licence

The code is under the MIT licence (`LICENSE`). No data are stored in this repository. Each data
source keeps its own licence, and so do the notebook figures and tables made from it. Figures
made from UKV are under CC BY-NC-SA 4.0 (CEDA) or CC BY-SA 4.0 (Planetary Computer), so they can
only be reused under the same licence, and the CEDA ones only for non-commercial use. None of the
data providers endorses this work.

## Data credits

`ukwind.style` puts a short credit under every figure, and each notebook ends with the full
lines.

- ECMWF open data (IFS ENS, AIFS ENS, and the initial conditions of the local AIFS ENS v2 runs):
  © 2025–2026 ECMWF, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Based on data and
  products of the European Centre for Medium-Range Weather Forecasts, cropped to the UK.
- AIFS ENS v2 model weights: ECMWF, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
  from [huggingface.co/ecmwf/aifs-ens-2.0](https://huggingface.co/ecmwf/aifs-ens-2.0), run
  locally.
- ERA5 and CERRA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Generated using
  Copernicus Climate Change Service information 2026; contains modified Copernicus Climate Change
  Service information. Neither the European Commission nor ECMWF is responsible for any use that
  may be made of the Copernicus information or data it contains. ERA5 on single levels
  doi:10.24381/cds.adbb2d47, on pressure levels doi:10.24381/cds.bd0915c6, complete (model
  levels) doi:10.24381/cds.143582cf; CERRA on height levels doi:10.24381/cds.38b394e6.
- MIDAS Open: Met Office (2019): Met Office MIDAS Open: UK Land Surface Stations Data
  (1853-current), [CEDA Archive](https://catalogue.ceda.ac.uk/uuid/dbd451271eb04662beade68da43546e1),
  Open Government Licence v3.0.
- UKV: Met Office (2016): NWP-UKV: Met Office UK Atmospheric High Resolution Model data,
  [CEDA Archive](https://catalogue.ceda.ac.uk/uuid/f47bc62786394626b665e23b658d385f),
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- UKV height levels: British Crown copyright 2023–2025, the Met Office,
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), from the Microsoft Planetary
  Computer.
- Elexon: Contains BMRS data © Elexon Limited copyright and database right 2026
  ([licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/)).
- NESO: Supported by National Energy SO Open Data.
- REPD: Department for Energy Security and Net Zero. Contains public sector information licensed
  under the Open Government Licence v3.0.
- EMODnet Human Activities, wind farm outlines: This data was downloaded from the
  [EMODnet Portal](https://emodnet.ec.europa.eu/en/). The data originator is CETMAR.
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The Wind Power (thewindpower.net): extract of 9 September 2024, used under the group's
  commercial licence.
- Coastlines: Natural Earth, public domain.

## Acknowledgements

This work is funded by UKRI's Natural Environment Research Council (NERC) through the ExaGEO
Doctoral Landscape Award at the University of Glasgow.
