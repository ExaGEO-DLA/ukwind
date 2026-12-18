"""Shared file reading and writing.

The writers never leave a half-written file: they write to `<name>.tmp`, then rename, so a
reader, or a rerun after an interruption, sees either the old file or the complete new one.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xarray as xr


def temporary(path: Path) -> Path:
    """The `.tmp` path next to `path`, with its folder created."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".tmp")


def write_parquet(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    tmp = temporary(path)
    frame.to_parquet(tmp, index=index)
    tmp.replace(path)


def write_bytes(content: bytes, path: Path) -> None:
    tmp = temporary(path)
    tmp.write_bytes(content)
    tmp.replace(path)


def write_zarr(ds: xr.Dataset, path: Path, **to_zarr) -> None:
    """Write `ds` as a zarr store at `path`, replacing a store that is already there.

    A folder cannot be renamed over a non-empty one, so the old store steps aside to `.old`
    and is deleted only once the new one is in place: there is never a moment without either.
    """
    tmp = temporary(path)
    old = path.with_name(path.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    ds.to_zarr(tmp, mode="w", **to_zarr)
    if path.exists():
        shutil.rmtree(old, ignore_errors=True)
        path.replace(old)
    tmp.replace(path)
    shutil.rmtree(old, ignore_errors=True)


def is_current(path: Path, inputs: list[Path]) -> bool:
    """Whether `path` exists and was written after every file of `inputs`: a cached part
    older than one of its inputs has to be computed again.
    """
    if not path.exists():
        return False
    written = path.stat().st_mtime
    return all(source.stat().st_mtime <= written for source in inputs)


def write_netcdf(ds: xr.Dataset, path: Path) -> None:
    tmp = temporary(path)
    ds.to_netcdf(tmp)
    tmp.replace(path)


def read_parquet_compact(path: Path, columns: tuple[str, ...] | list[str]) -> pd.DataFrame:
    """Read `columns` of a large parquet file in compact dtypes, one row group at a time.

    Floats become float32, strings become categoricals and timestamps become UTC-aware.
    The station tables (tens of millions of rows) do not fit in memory at float64 and
    string widths. Columns the file does not have are left out.
    """
    parquet = pq.ParquetFile(path)
    columns = [name for name in columns if name in parquet.schema_arrow.names]
    tables = []
    for row_group in range(parquet.num_row_groups):
        table = parquet.read_row_group(row_group, columns=columns)
        for index, field in enumerate(table.schema):
            column = table.column(index)
            if pa.types.is_floating(field.type):
                column = column.cast(pa.float32())
            elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                column = pc.dictionary_encode(column)
            elif pa.types.is_timestamp(field.type) and field.type.tz is None:
                column = column.cast(pa.timestamp(field.type.unit, tz="UTC"))
            table = table.set_column(index, field.name, column)
        tables.append(table)
    table = pa.concat_tables(tables).unify_dictionaries()
    del tables
    frame = table.to_pandas(self_destruct=True, split_blocks=True)
    del table
    # Arrow keeps the freed buffers (~2.6 GB after matched.parquet) unless asked to return them
    pa.default_memory_pool().release_unused()
    return frame
