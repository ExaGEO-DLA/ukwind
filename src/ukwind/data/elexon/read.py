"""Read the files `ukwind.data.elexon.download` writes, as frames ready to analyse.

All times are naive UTC and mark the start of the half hour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ukwind import paths


CONFIG = paths.config("elexon")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
HALF_HOURS_PER_HOUR = 2   # MWh in a half hour -> mean MW
HALF_HOUR = pd.Timedelta(minutes=30)


def farm_code(unit: pd.Series) -> pd.Series:
    """BM unit ids without the type prefix and unit number: `T_HOWAO-1` or `HOWAO-1` -> `HOWAO`.

    Units of one wind farm usually share this code, but not always (Triton Knoll is `TKNEW`
    and `TKNWW`), and extensions of a farm often have a code of their own.
    """
    without_prefix = unit.astype(str).str.replace(r"^[A-Z0-9]_+", "", regex=True)
    return without_prefix.str.replace(r"-?\d+$", "", regex=True)


def units(fuel_type: str | None = CONFIG["fuel_type"]) -> pd.DataFrame:
    """The BM unit reference list, indexed by Elexon id, for one fuel type (None: every unit).

    Units without an Elexon id (registered with the system operator only) have no data in
    the API and are left out. `farm` is `farm_code` of the system operator's id, which names
    the wind farm even where the Elexon id names a supplier (`2__PEDGE003` is `CMSTW-1`, Camster).
    """
    frame = pd.read_parquet(RAW_DIR / "bm_units.parquet")
    if fuel_type is not None:
        frame = frame[frame.fuelType == fuel_type]
    frame = frame[frame.elexonBmUnit.notna()].drop_duplicates("elexonBmUnit")
    farm = farm_code(frame.nationalGridBmUnit.fillna(frame.elexonBmUnit))
    return frame.assign(farm=farm).set_index("elexonBmUnit").sort_index()


def months(name: str) -> pd.PeriodIndex:
    """The months of dataset `name` on disk."""
    return pd.PeriodIndex(sorted(p.stem for p in (RAW_DIR / name).glob("*.parquet")), freq="M")


def dataset(name: str, start: str | None = None, end: str | None = None,
            columns: list[str] | None = None) -> pd.DataFrame:
    """Rows of dataset `name` for the months `start` to `end` (YYYY-MM, inclusive; default: all).

    Unit ids and settlement run types come back as categoricals, which keeps the whole
    B1610 archive (~30M rows) to a few hundred MB.
    """
    wanted = months(name)
    wanted = wanted[(wanted >= (start or wanted.min())) & (wanted <= (end or wanted.max()))]
    if not len(wanted):
        raise FileNotFoundError(
            f"No {name} months in {RAW_DIR / name}: run ukwind.data.elexon.download"
        )
    tables = [
        pq.read_table(RAW_DIR / name / f"{month}.parquet", columns=columns)
        for month in wanted
    ]
    table = pa.concat_tables(tables, promote_options="permissive")
    categories = [c for c in ("bmUnit", "settlementRunType") if c in table.column_names]
    return table.to_pandas(categories=categories)


def generation(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """B1610 metered output as `unit`, `time`, `mw` (mean power over the half hour) and `run`.

    B1610 gives energy per half hour [MWh], so `mw` is twice that. Negative values are net
    import: a farm that is not generating still draws power.
    """
    frame = dataset("B1610", start, end, ["bmUnit", "startTime", "quantity", "settlementRunType"])
    mean_power = frame.quantity * HALF_HOURS_PER_HOUR
    return pd.DataFrame({
        "unit": frame.bmUnit,
        "time": frame.startTime,
        "mw": mean_power.astype("float32"),
        "run": frame.settlementRunType,
    })


def half_hourly(levels: pd.DataFrame) -> pd.Series:
    """Mean level [MW] per unit and half hour of PN or MELS rows, indexed by (`unit`, `time`).

    Each row is a segment from (`timeFrom`, `levelFrom`) to (`timeTo`, `levelTo`), linear in
    between. The mean weights every segment by its length. Where a period was notified more
    than once (MELS), only the last notification is used.
    """
    if "notificationSequence" in levels:
        key = [levels.bmUnit, levels.settlementDate, levels.settlementPeriod]
        by_period = levels.groupby(key, observed=True)
        last_notification = by_period.notificationSequence.transform("max")
        levels = levels[levels.notificationSequence == last_notification]
    seconds = (levels.timeTo - levels.timeFrom).dt.total_seconds()
    mean_level = (levels.levelFrom + levels.levelTo) / 2
    frame = pd.DataFrame({
        "unit": levels.bmUnit,
        "time": levels.timeFrom.dt.floor("30min"),
        "seconds": seconds,
        "mw_seconds": mean_level * seconds,
    })
    total = frame.groupby(["unit", "time"], observed=True)[["mw_seconds", "seconds"]].sum()
    return (total.mw_seconds / total.seconds).astype("float32").rename("mw")


def accepted_half_hours(boalf: pd.DataFrame) -> pd.MultiIndex:
    """The (`unit`, `time`) half hours that at least one Bid-Offer Acceptance in `boalf` covers."""
    first = boalf.timeFrom.dt.floor("30min")
    last = (boalf.timeTo - pd.Timedelta(seconds=1)).dt.floor("30min").clip(lower=first)
    count = ((last - first) // HALF_HOUR + 1).to_numpy()
    step = np.concatenate([np.arange(n) for n in count]) if len(count) else np.array([], dtype=int)
    frame = pd.DataFrame({
        "unit": np.repeat(boalf.bmUnit.astype(str).to_numpy(), count),
        "time": np.repeat(first.to_numpy(), count) + step * HALF_HOUR.to_timedelta64(),
    })
    return pd.MultiIndex.from_frame(frame.drop_duplicates())
