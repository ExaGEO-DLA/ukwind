# Elexon wind generation

Source: Elexon Insights API, `https://data.elexon.co.uk/bmrs/api/v1` (public, no key; OpenAPI spec at `https://data.elexon.co.uk/swagger/v1/swagger.json`).
Elexon settles the GB electricity market. Northern Ireland is not part of it.

The unit of the data is the **BM unit** (Balancing Mechanism unit), not the wind farm. A large farm is several BM units, each metered separately.
A unit has two ids: the Elexon id (`T_HOWAO-1`, field `bmUnit` or `elexonBmUnit`) and the system operator's id (`HOWAO-1`, `nationalGridBmUnit`). The files are keyed on the Elexon id.

Time is in **settlement periods**: half hours, numbered from 1 at midnight local time, so a day has 46 periods when the clocks go forward and 50 when they go back. The API also gives each period's time in UTC, and the files use that: all times are naive UTC.

## Downloaded files (`data/raw/elexon/`, from `data.elexon.download`)

One file per dataset and month, `<DATASET>/<YYYY-MM>.parquet`, for the units whose `fuelType` is `WIND` (`elexon.fuel_type`). Fields keep the API's names. `startTime` is added: the start of the half hour or segment the row covers. A month holds the rows whose `startTime` falls in it.

| Dataset | One row per | Value | On disk |
| --- | --- | --- | --- |
| `B1610` | unit and half hour | `quantity`: metered energy [MWh per half hour] | 2019-02 on |
| `PN` | unit and segment | `levelFrom`, `levelTo` [MW]: Physical Notification, the output the unit told the operator to expect | 2025 |
| `MELS` | unit, segment and notification | `levelFrom`, `levelTo` [MW]: Maximum Export Limit, what the unit said it could export | 2025 |
| `BOALF` | unit, acceptance and segment | `levelFrom`, `levelTo` [MW]: Bid-Offer Acceptance, the level the operator instructed | 2025 |
| `FUELHH` | half hour | `generation` [MW]: GB wind generation as a whole | 2019-02 on |

### `bm_units.parquet`

The reference list of every BM unit (all fuel types), refreshed on each download. It describes the units as they are registered today, with no history.

| Field | Meaning |
| --- | --- |
| `elexonBmUnit`, `nationalGridBmUnit`, `eic` | Ids. Units registered only with the system operator have no Elexon id and no data in the API |
| `bmUnitName`, `leadPartyName`, `leadPartyId` | Name of the unit, and the company responsible for it (often a trader, not the owner) |
| `fuelType` | `WIND` for wind units; missing for most units (supplier and demand units) |
| `bmUnitType` | `T` transmission-connected, `E` embedded in a distribution network, `S` supplier unit |
| `generationCapacity`, `demandCapacity` | The unit's registered maximum export and import [MW] |
| `gspGroupName` | Distribution region, for embedded units only |

`read.units()` adds `farm`, the system operator's id without its unit number (`HOWAO-1` -> `HOWAO`). Units of one farm usually share it, but not always. It is taken from the system operator's id because that names the farm even for supplier units (`2__PEDGE003` is `CMSTW-1`, Camster).

### B1610: metered output

- `quantity` is energy over the half hour in MWh, so mean power in MW is twice that. `read.generation()` returns `mw`.
- `halfHourEndTime` is the **end** of the half hour in UTC; `startTime` is 30 minutes earlier.
- `settlementRunType` says which settlement run the value comes from. Metering is reconciled in runs: `II`, `SF`, `R1`, `R2`, `R3`, `RF`, then `DF` for disputes. The API returns only the latest run of each half hour, so recent months change when they are downloaded again (`--overwrite`).
- Negative values are net import: a farm that is not generating still draws power.
- The archive starts on 2019-02-01 and ends about 7 days before today. One day, 2020-03-04, is missing for every unit; there are no other gaps.
- About 12 % of rows are negative and 7 % are exactly zero. Metering errors are rare but large: 51 rows above 1.1 times the unit's capacity (up to 1,380 MW at a 288 MW unit) and about 1,100 below -20 MW, mostly in the latest, unreconciled weeks.

### PN, MELS and BOALF: levels in segments

Each row is a straight line from (`timeFrom`, `levelFrom`) to (`timeTo`, `levelTo`). A half hour can have several rows. `read.half_hourly()` gives the time-weighted mean per unit and half hour.

- **PN** is the unit's own plan, fixed an hour before the half hour starts. For a wind farm it is its forecast of its own output.
- **MELS** can be notified again for the same half hour (`notificationTime`, `notificationSequence`); the last one counts.
- **BOALF**: an acceptance (`acceptanceNumber`) is an instruction to move away from the PN. For wind it is nearly always a reduction: curtailment. `soFlag` marks acceptances made for a system reason (a network constraint) rather than to balance energy.

### FUELHH: GB wind

`generation` is the half-hourly mean in MW of the wind the system operator meters in real time. It is the figure usually quoted as "GB wind generation". The wind units of B1610 add up to 94-97 % of it each year. It has 68 missing half hours and 47 false zeros.

## API behaviour

- `/datasets/<NAME>/stream` endpoints take `from` and `to` (UTC) and return a plain JSON list with no size limit. `from` and `to` are compared with the start of the row, both ends included.
- `bmUnit` can be repeated. Without it, a request returns every unit in GB (about 7,500 per half hour in B1610), which is slow.
- Requests stall now and then, and the same request answers in seconds when sent again. `download.get` has a 20 s read timeout and retries.
- The API has **no coordinates** for the units, and does not say whether a unit is onshore or offshore. `data/processed/wind_sites.parquet` adds both from NESO and REPD (`docs/WIND_SITES_METADATA.md`).

## Caveats

- **Metered output is not the output the wind allowed.** Units are curtailed by the system operator (mostly in Scotland, for network constraints), and are also limited by outages. In 2025 about 13 % of the units' potential output was curtailed (10.2 TWh), and more than half at Seagreen, Moray East, Moray West and Viking (`elexon_eda.ipynb`). NESO publishes the curtailed volume per unit and half hour from 2018 (`ukwind.data.neso.read.curtailment`); planned minus metered output in the half hours under an acceptance gives the same figure from Elexon alone. Remove or correct these half hours before using the output as the truth for a weather-to-power model. The wind at the farm tells the causes apart (`elexon_eda.ipynb` section 9, with `ukwind.validation.farm_match`): most curtailed energy falls while the wind would have given full power (a grid constraint), and output short of plan without an instruction is a storm cut-out, a calm, a declared outage (MELS lowered) or a plan that was too high.
- `generationCapacity` is today's registered value. It is close to the peak output of most units (median ratio 0.97), but it is not the installed turbine capacity, it is too high for some units, and it has no history: units report from the start of construction, and 15 took more than a year to reach half their capacity.
- The download covers only the units the reference list labels `WIND`. About 7,500 units report in B1610 each half hour and some 5,000 of them (mostly supplier units, `2__...`) are not in the reference list at all, so a wind unit that is unlisted or unlabelled is missed.
- Small wind farms are not BM units. They are metered inside supplier units and appear to the grid as lower demand, so the wind units here are not all of GB wind.
