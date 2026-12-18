# Wind unit locations: NESO, REPD and EMODnet

Elexon has the output of each wind BM unit but not where it is (`docs/ELEXON_DATASET_METADATA.md`). Three more public sources fill that in, and `python -m ukwind.data.sites` joins them into `data/processed/wind_sites.parquet`.

## NESO data portal (`data/raw/neso/`, from `data.neso.download`)

Source: `https://api.neso.energy/api/3/action` (CKAN, public, no key), NESO Open Data Licence. NESO is the GB system operator. Its unit id, `Generator_Name` (`HOWAO-1`), is Elexon's `nationalGridBmUnit`.

| File | One row per | Fields |
| --- | --- | --- |
| `wind_forecast/<year>.parquet`, 2018 on | unit and half hour | `Wind_Forecast` [MW]: NESO's day-ahead forecast; `Capacity` [MW] on that day; `Generator_Full_Name`, `Region`; `Datetime`: start of the half hour, UTC; `Timestamp`: when the forecast was made |
| `wind_forecast/latest.parquet` | unit and half hour | The latest run only (tomorrow), same fields without `Timestamp` |
| `wind_boa/<financial year>.parquet`, 2018/19 on | unit and half hour with an instruction | `BOA_Volume` [MW, negative]: how far the unit was instructed down |
| `wind_units.parquet` | unit | Built from the forecasts: latest `name`, `region`, `capacity`, and the `first` and `last` half hour forecast |

- `Capacity` is the only capacity with a history. It agrees with REPD far better than Elexon's `generationCapacity`.
- `BOA_Volume` is the mean over the half hour in MW, so the energy is half of it in MWh. The portal does not state the unit. A unit that is switched off shows a volume equal to its planned output (PN) in MW.
- The BOA files date rows by settlement `Date` and `Settlement_Period` (local time). `read.curtailment()` converts them to UTC; every half hour then falls inside an Elexon acceptance for that unit.
- `Timestamp` has no stated time zone.
- The portal stalls on whole-file downloads of the large resources, so `download.fetch` reads pages of rows ordered by row id.
- NESO's forecast is a ready benchmark for any per-unit power forecast.

## REPD (`data/raw/repd/`, from `data.repd.download`)

Source: the Renewable Energy Planning Database, published every quarter by DESNZ on gov.uk as one CSV (`repd.publication`). It lists every UK renewable project of 150 kW or more (1 MW before 2021) at every planning stage. `read.sites()` returns the wind records:

| Column | Meaning |
| --- | --- |
| `ref` (index) | REPD `Ref ID` |
| `name`, `operator` | Site name and operator or applicant |
| `technology`, `offshore` | `Wind Onshore` or `Wind Offshore` |
| `status` | `Operational`, `Under Construction`, `Awaiting Construction`, and the stages before and after |
| `mw`, `turbines`, `turbine_mw` | Installed capacity, number of turbines, capacity of one turbine |
| `tip_height_m` | Height to the blade tip. Filled for 14 % of operational wind sites |
| `x`, `y`, `lat`, `lon` | British National Grid metres, and WGS84. Missing `lat`, `lon` for Northern Ireland (Irish Grid) |
| `operational` | Date the site started generating |
| `country`, `region` | `region` is `Offshore` for offshore sites |

- One record is one planning application, so an extension or a later phase is a record of its own, and two farms can also share a record (Dogger Bank A and B).
- A site is one point, and **offshore the point is unreliable**. Against the farm outlines of EMODnet it is more than 20 km off for 12 of the 39 offshore farm codes (7.3 of 18.5 GW): Dogger Bank A 134 km, Westermost Rough 83 km, Dudgeon 54 km, Hornsea 1 40 km. Neighbouring projects often carry the same point (Hornsea 1, 3 and 4; East Anglia 1 and 3). Onshore points have no such check; every one lies on a land cell of the ERA5 mask.
- There is **no hub height** and no turbine model. `tip_height_m` is hub height plus half the rotor diameter. The turbine model, power curve and hub height of each unit come from thewindpower.net instead: `python -m ukwind.data.twp.build` (`docs/TWP_DATASET_METADATA.md`).
- The file is cp1252 and its names contain non-breaking spaces.

## EMODnet (`data/raw/emodnet/`, from `data.emodnet`)

Source: EMODnet Human Activities, the European Commission's marine data network, layer `emodnet:windfarmspoly` of its public WFS (no key). `emodnet.farms()` returns the 213 UK outlines:

| Column | Meaning |
| --- | --- |
| `name` | Farm or phase. Not unique, and a farm can be several outlines (Hornsea 1 is `Hornsea 1 (West)`, `(Centre)`, `(East)`) |
| `power_mw`, `n_turbines`, `year` | Capacity, turbines, first year of production |
| `status` | `Production`, `Construction`, `Approved`, `Planned`, `Dismantled` |
| `geometry` | Outline, WGS84 longitude and latitude |

- The layer also holds export-cable corridors (`... OFTO`) and met masts, and some farms appear twice under different names. `site_overrides.yaml` names the outlines to use for each offshore farm code.
- Offshore only. Onshore positions come from REPD.

## `wind_sites.parquet` (from `data.sites`)

One row per Elexon wind unit, read with `ukwind.data.sites.read()` (index: Elexon id).

| Column | Source | Meaning |
| --- | --- | --- |
| `neso_unit`, `farm` | Elexon | The system operator's id, and that id without its number (the farm code) |
| `name`, `region` | NESO | Unit name and region; the Elexon name where NESO has none |
| `capacity` | NESO | Latest capacity [MW]; Elexon's `generationCapacity` where NESO has none |
| `lat`, `lon` | REPD, EMODnet | WGS84. Onshore: capacity-weighted centre of the farm's REPD sites. Offshore: centre of its EMODnet outlines |
| `west`, `south`, `east`, `north` | EMODnet | Bounding box of the outlines, offshore only. Offshore farms are 4 to 44 km across |
| `position` | | Source of `lat`, `lon`: `repd` or `emodnet` |
| `offshore`, `country`, `status` | REPD | |
| `turbines`, `turbine_mw`, `operational` | REPD | Turbines in total, their capacity-weighted size, and the first site's start date |
| `repd_refs`, `repd_name`, `repd_mw` | REPD | The records the farm was matched to and their capacity |
| `match` | | How the farm was linked to REPD. `name`: REPD site name starts with the farm's name or the reverse; `spelling`: closest spelling; `override`: `src/ukwind/data/site_overrides.yaml`; `none`: not linked |
| `capacity_ratio` | | `repd_mw` over the capacity of the farm codes on those sites. Far from 1: a weak link, or a farm still being built |

- The units of one farm code get the same point. A farm with several REPD records or EMODnet outlines (phases, extensions) gets their centre.
- Farms with similar names are solved together by capacity (Hornsea 1 and 2, Walney, Whitelee and its extensions). Where that cannot work, `site_overrides.yaml` (`repd`) fixes the REPD records by hand. Its `offshore` section lists the EMODnet outlines of all 39 offshore farm codes, also by hand.
- 236 of 239 units are located (99.6 % of capacity). The three others are supplier units that name no site.
- Checks that pass: every offshore farm lies on a sea cell of the ERA5 land-sea mask and no onshore farm on an all-sea cell; NESO's region agrees with REPD's country.
- REPD capacity differs from NESO's by more than a third for 7 farm codes: Sofia and Dogger Bank A and B (still being built), and Clachan Flats, Craig II, Greengairs East and Brockloch Rig, where the name matches but the capacities do not. Craig II is the least certain: REPD has two Craig sites 130 km apart.
