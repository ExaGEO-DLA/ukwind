"""Read the files `ukwind.data.neso.download` writes, as frames ready to analyse.

Units carry the system operator's id (`HOWAO-1`), which is Elexon's `nationalGridBmUnit`.
All times are naive UTC and mark the start of the half hour.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ukwind import paths


CONFIG = paths.config("neso")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])


def units() -> pd.DataFrame:
    """Every wind unit NESO has forecast, indexed by its id.

    `name`, `region` and `capacity` are the latest values; `first` and `last` are the first
    and last half hour forecast, so a unit whose `last` is old has left the forecast.
    """
    return pd.read_parquet(RAW_DIR / "wind_units.parquet").set_index("unit")


def _read(
    dataset: str,
    columns: list[str],
    years: range | None,
    latest: bool = False,
) -> pd.DataFrame:
    files = sorted(p for p in (RAW_DIR / dataset).glob("*.parquet") if latest or p.stem != "latest")
    if years is not None:
        files = [p for p in files if p.stem == "latest" or int(p.stem[:4]) in years]
    if not files:
        raise FileNotFoundError(
            f"No {dataset} files in {RAW_DIR / dataset}: run ukwind.data.neso.download"
        )
    table = pa.concat_tables(
        [pq.read_table(p, columns=columns) for p in files], promote_options="permissive",
    )
    return table.to_pandas(categories=["Generator_Name"])


def forecast(start: int | None = None, end: int | None = None) -> pd.DataFrame:
    """NESO's day-ahead forecast as `unit`, `time`, `mw`, `capacity` and `issued`.

    The years run from `start` to `end`.

    `capacity` is the unit's capacity on that day [MW]. `issued` is when the forecast was
    made, as published (the portal does not say whether it is UTC or local time).
    """
    years = None if start is None and end is None else range(start or 2018, (end or 2100) + 1)
    frame = _read(
        "wind_forecast",
        ["Generator_Name", "Datetime", "Wind_Forecast", "Capacity", "Timestamp"],
        years,
    )
    names = {
        "Generator_Name": "unit",
        "Datetime": "time",
        "Wind_Forecast": "mw",
        "Capacity": "capacity",
        "Timestamp": "issued",
    }
    return frame.rename(columns=names)


def curtailment(start: int | None = None, end: int | None = None) -> pd.DataFrame:
    """How far each wind unit was instructed down, as `unit`, `time` and `mw`.

    `mw` is positive: power not generated.

    `mw` is the mean over the half hour, so the energy lost is half of it in MWh. The portal
    does not state the unit of `BOA_Volume`; this was settled against Elexon, where a unit
    that is switched off shows a volume equal to its planned output in MW. Rows of the same
    unit and half hour (several instructions) are added up.

    `start` and `end` are calendar years; the files are financial years (April to March).
    The portal dates rows by settlement day and period, which are local time. Period 1
    starts at local midnight, so the UTC start is that midnight plus 30 minutes per period,
    which also holds on the 46- and 50-period days of the clock changes.
    """
    years = None if start is None and end is None else range((start or 2018) - 1, (end or 2100) + 1)
    frame = _read("wind_boa", ["Generator_Name", "Date", "Settlement_Period", "BOA_Volume"], years)
    midnight = frame.Date.dt.tz_localize("Europe/London").dt.tz_convert("UTC").dt.tz_localize(None)
    time = midnight + pd.to_timedelta((frame.Settlement_Period - 1) * 30, unit="min")
    out = pd.DataFrame({"unit": frame.Generator_Name, "time": time, "mw": -frame.BOA_Volume})
    if start is not None:
        out = out[out.time >= f"{start}-01-01"]
    if end is not None:
        out = out[out.time < f"{end + 1}-01-01"]
    return out.groupby(["unit", "time"], observed=True, as_index=False).mw.sum()
