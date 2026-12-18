# thewindpower.net: UK wind farms, turbine power curves, BM unit links

Source: The Wind Power (`https://www.thewindpower.net`), a commercial database of wind farms and turbines. The group licensed an extract, snapshot of 9 September 2024. It arrived on 23 November 2026 as a zip of three files, unpacked as they are into `data/raw/twp/` (`twp.raw_dir`).

**Licence:** the group's commercial licence from The Wind Power, which covers publishing the data. The extract itself is not shared: keep the files in `data/raw/twp/`, which git ignores. Figures carry the credit `twp` from `ukwind.style.CREDITS`.

`ukwind.data.twp.read` reads the files as they are, the newest of each kind: there is no download or convert step. `python -m ukwind.data.twp.build` gives each `wind_sites` unit its turbine, curve and hub height, with hand-checked fixes (see [the per-unit table](#the-per-unit-table-wind_turbinesparquet-buildload)). `notebooks/exploration/twp_eda.ipynb` explores both.

## Farms (`Windfarms_United-Kingdom_20240909_correct.csv`, `read.farms()`)

UTF-8, comma-separated, `#ND` for no data. One row per **farm record**: a farm, or one phase or extension of it (`phase`, the file's `2nd name`). 1,379 records, of which 6 are in overseas territories (Falklands, British Virgin Islands); `farms()` leaves those out unless `overseas=True`.

| Column | Meaning |
| --- | --- |
| `twp_id` (index) | The farm's id; its page is `https://www.thewindpower.net/windfarm_en_<twp_id>.php` |
| `name`, `phase` | Farm name, and the phase or extension |
| `area`, `city`, `country` | Council area with the nation in brackets (`South Lanarkshire (Scotland)`), or `Offshore`; `country` is the nation, or `Offshore` |
| `lat`, `lon` | WGS84. `location_accurate` is False where the site places the farm only roughly |
| `altitude_m` | Mostly missing (6 % of records) |
| `offshore`, `shore_km` | Offshore flag, and the distance to shore where given |
| `manufacturer`, `model` | The turbine, named as in the power curve file |
| `hub_height_m` | Hub height [m] |
| `turbines`, `total_kw`, `turbine_kw` | Number of turbines, the farm's capacity [kW], and their ratio |
| `commissioned`, `decommissioned` | Years (the file gives `yyyy` or `yyyy/mm`) |
| `status` | `Production`, `Construction`, `Approved`, `Planned` or `Dismantled` |
| `developer`, `operator`, `owner` | Often missing |
| `updated` | When the record last changed (2018 to August 2024) |

- Hub height is known for 47 % of records but 83 % of the capacity in production; the turbine model for 59 % and 91 %. The gaps are mostly small onshore farms.
- A farm built in phases is several records, and so is a farm whose phases have different turbines (Hornsea One is `Njord` and `Heron Wind`).
- `total_kw` of planned offshore farms is the consented capacity, so the `Planned` row is large (60 GW).

## Power curves (`Power_curves_20240909_correct.csv`, `read.turbine_models()`, `read.power_curves()`)

**Latin-1**, unlike the farm file. One row per turbine model: manufacturer and model name, and the output [kW] every 0.5 m/s from 0 to 35 m/s. `Conditions` gives the air density or the method behind the curve and is missing for three quarters of the models.

- 886 rows, 885 models: `Sany SE9320III-S3` (id 903) appears twice with slightly different curves, and `read` keeps the first.
- A farm's turbine has a curve when manufacturer and model match exactly. 82 % of the capacity in production matches. Few misses are spelling differences: `Vestas V90/3000 Offshore` is the curve file's `V90/3000`. Most are models the curve file does not have: `GE Energy Haliade-X 12 MW`, `Siemens-Gamesa SG 14-222 DD`, `Vestas V164/10MW` (only the V164 at 8.0 and 9.5 MW have curves), `Nordex N133/4800`, `Vestas V117/4000-4200`.
- **Wrong model:** Hornsea One, East Anglia One, Beatrice and Walney 3 (Walney Extension, 16598) have 7 MW turbines (`turbine_kw`) but are filed as the `SWT-6.0-154`, whose curve is rated 6 MW; there is no `SWT-7.0-154` curve. Kincardine (17376, 48 MW) is filed as the `V80/2000`, its 2 MW demonstrator turbine.
- The power baseline models the units without a curve, or with a wrong-size one, on a power curve fitted to their Elexon output (`ukwind.energy.fitted`, labelled as fitted wherever it appears); nothing fitted is written into the turbine table, which keeps thewindpower.net's curves only.
- `rated_kw` is the curve's highest output. `summary.curve_speeds()` derives cut-in, rated and cut-out speed.

## BM unit links (`BMRA_TWP_equivalence.xlsx`, `read.bm_units()`)

One sheet, one row per Elexon wind BM unit (`BMU ID`, e.g. `T_WDNSO-1`, the Elexon id used in `wind_sites`), with its farm record (`TheWindPower_index`). 31 units name further records in the next columns (phases, extensions), which `read` joins into `alternative_ids`. The ids are written as quoted text (`'24364'`).

- 219 units, 216 with a record. Three have none: `T_ABRBO-1`, `T_LNCSW-3`, `T_WISTW-2`.
- 200 of the linked units are in `data/processed/wind_sites.parquet`, with 24.0 of its 27.4 GW. 96 % of that capacity gets a hub height and 97 % a turbine model.
- 17 units in the file are not in `wind_sites`.
- **Crossed links:** `T_HOWAO-2` (Hornsea One) points to Hornsea Two's record and `T_HOWBO-1` (Hornsea Two) to Hornsea One's; `T_EAAO-2` (East Anglia One) points to East Anglia Three (16700), not built in 2024. Four units add a farm only consented or planned in 2024 as a further phase (`T_HOWAO-3`: Hornsea Three, `T_HOWBO-3`: Hornsea Four, `T_EAAO-1`: East Anglia One North, `T_GRGBW-3`: North Falls). `T_CRYRW-4` (48 MW) points to Crystal Rig 3 (13.8 MW), like `T_CRYRW-3`; the extract has no Crystal Rig 4 record, so this is left as it is. `build` fixes the rest.
- 39 `wind_sites` units (3.4 GW) have no link. 26 of them (1.9 GW) have a record of the same name and capacity, which `site_overrides.yaml` adds.

## The per-unit table (`wind_turbines.parquet`, `build.load()`)

`python -m ukwind.data.twp.build` (after `python -m ukwind.data.sites`) writes
`data/processed/wind_turbines.parquet` (`twp.output`): one row per unit of `wind_sites`, with
the fixes in `src/ukwind/data/site_overrides.yaml` (`twp`). `build.load()` joins it to
`sites.read()`. It is a separate step so that `ukwind.data.sites` still runs from public data
alone, without the licensed extract.

| Column | Meaning |
| --- | --- |
| `twp_id`, `alternative_ids` | The unit's farm record, and its further records (phases) |
| `twp_link` | Where the link comes from: `bmu_file`, `override` (`twp.units`) or `none` |
| `twp_name`, `twp_status`, `manufacturer`, `model` | The record's name and phase, status and turbine |
| `turbine_id`, `curve_rated_kw` | The power curve (`read.power_curves()`): same manufacturer and model, or a `twp.models` alias; its highest output [kW] |
| `turbine_kw` | The record's capacity over its turbines [kW]. Off `curve_rated_kw` where the record names the wrong model |
| `hub_height_m`, `hub_source`, `hub_source_url` | Hub height [m]: `twp`, `override` (a sourced correction) or `missing`; the link of a correction |
| `rotor_m` | Rotor diameter [m] read from the model name, or from `twp.rotors` |

Rules:

- **Links.** `twp.units` replaces a unit's link; the first id gives the turbine and hub height.
  Each was checked against the record's name, capacity (within 10 %) and distance from the
  unit's position. Left unlinked on purpose: Inch Cape (its only record is the 784 MW consent
  design, with no model), Hagshaw Hill repowering and Greengairs East (capacities disagree),
  and Kilgallioch Extension, Pencloe, Priestgill and Strathrory (no record).
- **Hub heights** are the record's, or the value of a cited source in `twp.hub_height` (a
  correction, or a check that confirms TWP's value), which always has a `source` link.
  `hub_height_m: null` removes a value that a source contradicts when no source gives the
  right one: a hub height is never estimated. Where the first record has none, a further
  record of the unit with the same model gives it (Hornsea One: Heron Wind, 16677, has none
  and takes Njord's).
- **Datum.** TWP gives none. The offshore sources give the hub above Lowest Astronomical Tide
  (LAT), the lowest tide level, a few metres below mean sea level. The best sources are the
  developer's document for the turbine actually chosen: the safety zone application (England
  and Wales, [GOV.UK](https://www.gov.uk/search/all?keywords=safety+zone+application+offshore+wind+farm))
  or the Development Specification and Layout Plan (Scotland, marine.gov.scot). The consent
  order only gives maxima, and press figures (a "105 m hub") are often above the tower base.
  East Anglia One is the exception: its source gives the as-built mean above mean sea level,
  which lies above LAT, so the same hub above LAT would be a little higher (the largest of its
  hubs is 111 m above LAT).
- **Rotor** from the model name: the number after the letters before `/` (`V164/9500`,
  `N133/4800`, `MM82/2050`), else after the last `-` (`SWT-6.0-154`, `SG 8.0-167 DD`), else
  straight after a letter at the end (`3.4M114`). A number over 260 m is a rating, not a rotor
  (`NTK600/43`), and is dropped. `twp.rotors` gives the two names that do not say it:
  `Haliade-X 12 MW`, 220 m ([GE, 2019](https://www.ge.com/news/press-releases/ge-renewable-energy-haliade-x-turbines-be-used-dogger-bank-wind-farms)),
  and the REpower `5M`, 126 m ([REpower, 2006](https://www.iwrpressedienst.de/energie-themen/pm-2361-successful-erection-of-two-repower-5m-in-offshore-test-field-in-cuxhaven-germany-en)).

Hub heights from a cited source (above LAT, except East Anglia One):

| Record | TWP | Source value | Source |
| --- | --- | --- | --- |
| 16530 Hornsea Two | 95 m | 120.5 m (tip 204.4 m, rotor 167 m) | Ørsted, [safety zone application](https://cdn.orsted.com/-/media/www/docs/corp/uk/hornsea-project-two/how02offex-safety-zone-application-03767092a.pdf), 8 April 2020, Table 3.1 |
| 16772, 33433, 33434 Moray East | 105 m | 115.2 m: the middle of 113.5–116.9 m by cluster (tip 195.5–198.9 m) | [DSLP v5](https://marine.gov.scot/sites/default/files/moray_east_dslp_version_5.pdf), September 2020, Table 3-4 |
| 16773 Dogger Bank B | 150 m | 139 m (tip 249 m, GE 13 MW, rotor 220 m) | [Safety zone application](https://assets.publishing.service.gov.uk/media/65b8c97331079b0013b06688/dogger-bank-b-application-LF600013-CST-DOG-REP-0025-DBB-SZA.pdf), 6 December 2022, Table 3.1 |
| 32271 Sofia | none | 142 m (tip 254 m, rotor 222 m) | [Safety zone application](https://assets.publishing.service.gov.uk/media/64ddf4a4c8dee400127f1e05/sofia-safety-zone-application-document.pdf), May 2023, Table 3.1 |
| 19950 Moray West | 151 m | 151.02 m, confirms TWP (tip 262.02 m, rotor 222 m) | [DSLP Rev 2](https://marine.gov.scot/sites/default/files/moray_west_-_development_specification_and_layout_plan_-_final_redacted.pdf), 17 October 2022, Table 3-2 |
| 16790 East Anglia One | 120 m | 107.8 m above MSL, the mean of the 102 built turbines (largest 111 m above LAT; 120 m is the consented maximum) | ScottishPower Renewables, [DCO non-material change statement](https://assets.publishing.service.gov.uk/media/61b20b04e90e0704478a9e87/EA1-CON-F-GBE-242081_NMC_Report_FINAL.pdf), March 2021, Appendix A Table 2-2 and Table 2-1 |
| 16768 Seagreen | 120 m | 121 m: the middle of 119–123 m, by water depth (tip 201–205 m, V164 10 MW) | [DSLP Rev 06](https://marine.gov.scot/sites/default/files/dslp_rev_06_redacted.pdf), approved 14 April 2023, Table 3.3 |
| 10786 Triton Knoll | 140 m | removed: 140 m is the consent maximum ([Order 2013](https://www.legislation.gov.uk/uksi/2013/1734/made)); RWE's "187 metres from the base of the tower to the tip" ([2021](https://www.rwe.com/en/press/rwe-renewables/2021-01-25-first-turbine-is-installed-at-triton-knoll-offshore-wind-farm/)) and the "approximate hub height of 105 m" ([2017](https://www.tritonknoll.co.uk/1172-2/)) have no datum | the safety zone decision, the varied generation licence (2018) and the decommissioning programme (2018) give only maxima; no hub above LAT found |

Checked and kept as TWP's:

- **Hornsea One** (16665, 16677): 113 m. Ørsted's
  [project summary](https://cdn.orsted.com/-/media/www/docs/corp/uk/updated-project-summaries-06-19/sept-2020/200819_ps_hornsea-one_v3_web-aw.pdf)
  (2020, p. 4) draws the 7 MW turbine 190 m above mean sea level; less half the 154 m rotor,
  that is TWP's 113 m. A rounded drawing, not a hub height, so it is a check and not an entry.
- **Dogger Bank A** (10776): 150 m. Its [safety zone decision](https://assets.publishing.service.gov.uk/media/62ac59008fa8f5356fade931/dogger-bank-a-safety-zone-application-decision-letter-24052022.pdf)
  gives no heights and the application is not published. Dogger Bank B, with the same turbine,
  is at 139 m, and the press figures (138 m, 150 m, "260 m tall") give no datum. Neither farm
  has a curve, so this does not reach the power baseline.

### Hub height against tip height

The build report and the notebook compare each farm code's hub height with REPD's tip height
minus half the rotor (`summary.hub_versus_tip`). It needs one turbine model, a hub height, a
rotor and a single REPD tip: 32 farm codes, 8.0 GW. The median gap is 0 m, but 10 farm codes are
more than 15 m off. Offshore, where a cited document gives the heights, REPD's tip is the one
that is off:

- **Moray West** (19950): 151 m against 119 m from REPD's 230 m tip. The layout plan gives a
  262.02 m tip above LAT, so REPD's tip is too low and TWP's hub is right.
- **Moray East**: REPD's 204 m is the "maximum turbine blade-tip height" on
  [morayeast.com](https://morayeast.com/); the layout plan gives 195.5–198.9 m. With the
  layout plan's hub (115.2 m) the gap is −6.8 m.
- **Dogger Bank A and B**: REPD's 260 m is above the 249 m maximum tip in Dogger Bank B's
  application.
- **Race Bank**: REPD's "tip" is 154 m, the rotor diameter. TWP's 110 m is kept.
- **Kincardine**: filed as the `V80/2000`, but Vestas lists "5 x V164-9.525 MW + 1 V80-2.0
  MW" with a "Blade tip height: 190 metres"
  ([press release, 2020](https://www.vestas.com/en/media/mwow-press-releases/2020/first-ever-v164-9-5-mw-turbine-installed-on-a-floating-wind-proj)),
  so its rotor, curve and gap are wrong. TWP's 100 m hub is kept: with the V164's rotor the
  tip implies about 108 m, close enough not to call it wrong.
- **Walney** (WLNYO): three records with different turbines, so it is not compared; the
  V164 record of Walney Extension (22261) has no hub height.
- **Seagreen**, **East Anglia One**, **Hornsea One** and **Hornsea Two** have no REPD tip, so
  they are not compared; their hubs are checked against the developers' documents above.
- **Dogger Bank A and B** are filed as the `Haliade-X 12 MW` but have the 13 MW uprate
  ([GE, September 2020](https://www.ge.com/news/press-releases/ge-renewable-energy-launches-uprated-haliade-x-13-mw-wind-turbine-uk-dogger-bank)),
  same 220 m rotor; neither has a curve.

Onshore, the biggest gaps (Kype Muir −68 m, Bhlaraidh +58 m with hub = REPD tip, Cumberhead −50
m, Stronelairg +48 m) look like REPD giving an extension's tip or the hub as the tip. They are
left as TWP's.
