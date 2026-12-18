"""Download selected UKV fields from the CEDA archive, one GRIB message at a time.

Reads: the CEDA archive (needs the CEDA token)
Writes: `data/raw/ukv/YYYY/MM/DD/` (`ukv.raw_dir`); message layouts in `ukv.layout_dir`
Run: python -m ukwind.data.ukv.download --start YYYY-MM-DD [--end YYYY-MM-DD]

The archive (2 km grid, 8 runs a day since 2016) is ~21 GB a day and ~69 TB in all,
split per run into "Wholesale" files that each hold many fields. A GRIB file is a
sequence of self-contained messages (one field, level and lead time each), so only the
wanted messages are read, with HTTP Range requests:

1. A reference *layout*, the header of every message in one file of a group, is built
   once by walking that file header by header, and cached in `layout_dir`.
2. In other runs the same message moves, as the packing width (and, for fields with a
   bitmap such as pressure levels below ground, the number of values) of each earlier
   message changes. Where every message before it (or after it) has a regular length,
   it sits at its reference offset plus a whole number of bit-planes (nx * ny / 8
   bytes) from that end, and one multi-range request over those offsets finds it.
   Otherwise byte windows around the predicted offset are scanned for message headers,
   re-predicting from the nearest recognised one until the target is found.
3. Runs of wanted messages are streamed, reading through gaps under GAP_BYTES, every
   header is checked against the layout, and the wanted ones are written to
   `raw_dir/YYYY/MM/DD/YYYYMMDDHHMM_<field>.grib`. If a file does not match any cached
   layout it is walked, and its layout becomes the newest reference. Existing output
   files are skipped, so delete them to fetch other lead times or levels.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import struct
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import zip_longest
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

from ukwind import paths
from ukwind.data import ceda
from ukwind.data.ukv.grib2 import INDICATOR_LENGTH, Header, parse_header


LOGGER = logging.getLogger(__name__)
DATA_URL = "https://dap.ceda.ac.uk/badc/ukmo-nwp/data/ukv-grib"
CONSTANTS_URL = f"{DATA_URL}/constants/constant_u1096_ng_umqv_Wholesale.grib"
# Each run's group is split by lead time: the plain file runs to 36 h, then T54 to 54 h,
# and (03 and 15 UTC runs only) T120 to 120 h.
PARTS = (("", 0, 36), ("T54", 37, 54), ("T120", 55, 120))
HEADER_BYTES = 512
PROBE_BATCH = 100  # byte ranges per multi-range request
PROBE_PLANES = 300  # how far from the reference offset to look, in bit-planes
MAX_LAYOUTS = 5  # reference layouts kept per group, newest first
GAP_BYTES = 2_000_000  # unwanted bytes read through rather than searching past them
SEARCH_WINDOW = 2_000_000  # first byte window when searching without an anchor
NEAR_WINDOW = 512_000  # byte window when searching near an already-found message
SEARCH_ROUNDS = 8
TIMEOUT = 60.0
RETRIES = 5


@dataclass(frozen=True)
class Field:
    group: str
    key: tuple[int, int, int, int, int]  # discipline, category, number, template, surface
    level: float | None = None  # None: every level in the file, filtered by --levels
    description: str = ""


FIELDS = {
    "ws10": Field("Wholesale1", (0, 2, 1, 0, 103), 10, "10 m wind speed (m/s)"),
    "wdir10": Field("Wholesale1", (0, 2, 0, 0, 103), 10, "10 m wind direction (deg, from)"),
    "gust10": Field("Wholesale4", (0, 2, 22, 0, 103), 10, "10 m wind gust, instantaneous (m/s)"),
    "gust10_max": Field(
        "Wholesale4", (0, 2, 22, 8, 103), 10, "10 m wind gust, max over the past hour (m/s)",
    ),
    "t_screen": Field("Wholesale1", (0, 0, 0, 0, 103), 1, "screen temperature (K)"),
    "rh_screen": Field("Wholesale1", (0, 1, 1, 0, 103), 1, "screen relative humidity (%)"),
    "prmsl": Field("Wholesale1", (0, 3, 1, 0, 101), 0, "mean sea level pressure (Pa)"),
    "sdswrf": Field(
        "Wholesale2", (0, 4, 7, 0, 1), 0, "surface downward shortwave flux, instantaneous (W/m2)",
    ),
    "sdlwrf": Field(
        "Wholesale2", (0, 5, 3, 0, 1), 0, "surface downward longwave flux, instantaneous (W/m2)",
    ),
    "tcc": Field("Wholesale2", (0, 6, 1, 0, 10), 0, "total cloud cover (%)"),
    "ws_pl": Field("Wholesale3", (0, 2, 1, 0, 100), None, "wind speed on pressure levels (m/s)"),
    "wdir_pl": Field(
        "Wholesale3", (0, 2, 0, 0, 100), None, "wind direction on pressure levels (deg, from)",
    ),
    "t_pl": Field("Wholesale3", (0, 0, 0, 0, 100), None, "temperature on pressure levels (K)"),
    "gh_pl": Field(
        "Wholesale3", (0, 3, 5, 0, 100), None, "geopotential height on pressure levels (gpm)",
    ),
}


class TokenError(RuntimeError):
    pass


class MissingFile(RuntimeError):
    pass


@dataclass(frozen=True)
class Selection:
    min_step: int  # hours
    max_step: int
    levels_hpa: tuple[float, ...]

    def wants(self, field: Field, header: Header) -> bool:
        if header.key != field.key or not self.min_step * 60 <= header.step <= self.max_step * 60:
            return False
        if field.level is not None:
            return header.level == field.level
        return header.level / 100 in self.levels_hpa


# A layout row: discipline, category, number, template, surface, level, step, offset, length.
Layout = dict  # {"file": name, "unit": bytes per bit-plane or 0, "messages": [row, ...]}


def _row_header(row: list, ref_time: datetime) -> Header:
    *key, level, step, _offset, length = row
    level = math.nan if level is None else level
    return Header(length, key[0], ref_time, 0, 0, key[1], key[2], key[3], key[4], level, step)


def _same_message(a: Header, b: Header) -> bool:
    same_level = a.level == b.level or (math.isnan(a.level) and math.isnan(b.level))
    return a.ref_time == b.ref_time and a.key == b.key and a.step == b.step and same_level


def run_url(run: datetime, group: str) -> str:
    return f"{DATA_URL}/{run:%Y/%m/%d}/{run:%Y%m%d%H%M}_u1096_ng_umqv_{group}.grib"


class Archive:
    """Range reads from the CEDA archive, with per-group reference layouts."""

    def __init__(self, layout_dir: Path, token: str) -> None:
        self.layout_dir = layout_dir
        self.token = token
        self._local = threading.local()
        self._lock = threading.Lock()
        self._layouts: dict[str, list[Layout]] = {}
        self._walk_locks: dict[str, threading.Lock] = {}

    # --- HTTP ---------------------------------------------------------------------

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            session = requests.Session()
            session.headers["Authorization"] = f"Bearer {self.token}"
            self._local.session = session
        return self._local.session

    def get(self, url: str, ranges: str, *, stream: bool = False) -> requests.Response:
        for attempt in range(RETRIES + 1):
            try:
                response = self._session().get(
                    url, headers={"Range": f"bytes={ranges}"}, timeout=TIMEOUT,
                    stream=stream, allow_redirects=False,
                )
                if response.status_code == 206:
                    return response
                redirected = response.status_code in (301, 302, 303, 307)
                if redirected and "/login" in response.headers.get("Location", ""):
                    raise TokenError(
                        "CEDA redirected to login: the token has expired or lacks access"
                    )
                if response.status_code == 404:
                    raise MissingFile(url)
                if response.status_code == 416:
                    return response
                raise OSError(f"HTTP {response.status_code} for {url}")
            except (requests.RequestException, OSError) as error:
                if attempt == RETRIES:
                    raise
                delay = min(60.0, 2.0**attempt)
                LOGGER.debug("retrying %s in %gs: %s", url, delay, error)
                time.sleep(delay)
        raise AssertionError("unreachable")

    def read_ranges(
        self,
        url: str,
        spans: list[tuple[int, int]],
    ) -> tuple[dict[int, bytes], int | None]:
        """Fetch several (start, length) spans in one request: ({start: bytes}, file size)."""
        response = self.get(
            url, ",".join(f"{start}-{start + length - 1}" for start, length in spans),
        )
        if response.status_code == 416:
            return {}, None
        content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/byteranges"):
            match = re.match(r"bytes (\d+)-\d+/(\d+)", response.headers["Content-Range"])
            return {int(match.group(1)): response.content}, int(match.group(2))
        boundary = b"--" + content_type.split("boundary=", 1)[1].strip('"').encode()
        parts, size = {}, None
        for chunk in response.content.split(boundary):
            head, sep, body = chunk.partition(b"\r\n\r\n")
            match = re.search(rb"content-range: bytes (\d+)-(\d+)/(\d+)", head, re.IGNORECASE)
            if sep and match:
                start, end, size = (int(group) for group in match.groups())
                parts[start] = body[: end - start + 1]
        return parts, size

    def read_header(self, url: str, offset: int) -> tuple[Header | None, int]:
        """Header of the message at `offset`, and the file size (None at end of file)."""
        size = HEADER_BYTES
        while True:
            response = self.get(url, f"{offset}-{offset + size - 1}")
            if response.status_code == 416:
                return None, offset
            total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
            header = parse_header(response.content)
            if header is not None or offset + len(response.content) >= total:
                return header, total
            size *= 4

    # --- Layouts --------------------------------------------------------------------

    def layouts(self, group: str) -> list[Layout]:
        with self._lock:
            if group not in self._layouts:
                path = self.layout_dir / f"{group}.json"
                self._layouts[group] = json.loads(path.read_text()) if path.is_file() else []
            return list(self._layouts[group])

    def _save_layout(self, group: str, layout: Layout) -> None:
        with self._lock:
            others = [old for old in self._layouts.get(group, []) if old["file"] != layout["file"]]
            layouts = [layout] + others[: MAX_LAYOUTS - 1]
            self._layouts[group] = layouts
            self.layout_dir.mkdir(parents=True, exist_ok=True)
            path = self.layout_dir / f"{group}.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(layouts))
            tmp.replace(path)

    def walk(self, url: str, group: str) -> Layout:
        """Read every message header in the file (one request each) and save its layout."""
        LOGGER.info("walking %s to build a %s layout", url.rsplit("/", 1)[1], group)
        rows, offset, unit = [], 0, 0
        while True:
            header, total = self.read_header(url, offset)
            if header is None:
                break
            level = None if math.isnan(header.level) else header.level
            rows.append([*header.key, level, header.step, offset, header.length])
            unit = header.nx * header.ny // 8 if header.nx * header.ny % 8 == 0 else 0
            offset += header.length
            if offset >= total:
                break
        layout = {"file": url.rsplit("/", 1)[1], "unit": unit, "messages": rows}
        self._save_layout(group, layout)
        return layout

    # --- Locating and streaming -----------------------------------------------------

    def probe(self, url: str, run: datetime, layout: Layout, index: int) -> int | None:
        """Find message `index` of `layout` in `url` from bit-plane shifts of its offset.

        Offsets are anchored at the start of the file and at its end, each used only if
        every message on that side has a regular length (no bitmap, which changes it).
        """
        rows, unit = layout["messages"], layout["unit"]
        if not unit:
            return None
        remainders: dict[tuple, set[int]] = {}
        for row in rows:
            remainders.setdefault(tuple(row[:5]), set()).add(row[8] % unit)
        irregular = [len(remainders[tuple(row[:5])]) > 1 for row in rows]
        from_start, from_end = not any(irregular[:index]), not any(irregular[index:])
        if not (from_start or from_end):
            return None
        offset = rows[index][7]
        to_end = rows[-1][7] + rows[-1][8] - offset
        target = _row_header(rows[index], run)
        shifts = sorted(range(-PROBE_PLANES, PROBE_PLANES + 1), key=abs)
        candidates = [offset + shift * unit for shift in shifts] if from_start else [offset]
        tried: set[int] = set()
        anchored_at_end = not from_end
        while candidates:
            batch = [c for c in candidates[:PROBE_BATCH] if c >= 0 and c not in tried]
            candidates = candidates[PROBE_BATCH:]
            if not batch:
                continue
            tried.update(batch)
            parts, size = self.read_ranges(url, [(candidate, HEADER_BYTES) for candidate in batch])
            if size is not None and not anchored_at_end:
                # The first reply gives the file size: interleave the end-anchored offsets.
                anchored_at_end = True
                from_tail = [size - to_end + shift * unit for shift in shifts]
                candidates = [
                    c
                    for pair in zip_longest(candidates, from_tail)
                    for c in pair
                    if c is not None
                ]
            for candidate in batch:
                header = _try_header(parts.get(candidate, b""))
                if header is not None and _same_message(header, target):
                    return candidate
        return None

    def search(
        self,
        url: str,
        run: datetime,
        layout: Layout,
        index: int,
        anchor: tuple[int, int] | None,
    ) -> int | None:
        """Find message `index` of `layout` in `url` by scanning byte windows for headers.

        Any message recognised in a window has a known position in the layout, so the
        prediction is re-made from the one nearest the target; the error shrinks with
        that distance. `anchor` is (offset, layout index) of a message already found.
        """
        rows = layout["messages"]
        positions: dict[tuple, list[int]] = {}
        for i, row in enumerate(rows):
            positions.setdefault(_row_id(row), []).append(i)

        def predict(offset: int, i: int) -> int:
            reference = rows[i][7] if i < len(rows) else rows[-1][7] + rows[-1][8]
            return offset + rows[index][7] - reference

        if anchor is None:
            predicted, window = rows[index][7], SEARCH_WINDOW
        else:
            predicted, window = predict(*anchor), NEAR_WINDOW
        for _ in range(SEARCH_ROUNDS):
            start = max(0, predicted - window // 2)
            parts, _size = self.read_ranges(url, [(start, window)])
            data = parts.get(start, b"")
            nearest = None
            for match in re.finditer(b"GRIB", data):
                header = _try_header(data[match.start() : match.start() + HEADER_BYTES])
                if header is None or header.ref_time != run or _header_id(header) not in positions:
                    continue
                i = min(positions[_header_id(header)], key=lambda candidate: abs(candidate - index))
                if i == index:
                    return start + match.start()
                if nearest is None or abs(i - index) < abs(nearest[0] - index):
                    nearest = (i, start + match.start())
            if nearest is None:
                window *= 2
            else:
                predicted = predict(nearest[1], nearest[0])
        return None

    def read_messages(self, url: str, offset: int, count: int) -> list[bytes]:
        """Read `count` consecutive messages starting at `offset` in one streamed request."""
        response = self.get(url, f"{offset}-", stream=True)
        messages = []
        try:
            while len(messages) < count:
                head = _read_exact(response.raw, INDICATOR_LENGTH)
                if len(head) < INDICATOR_LENGTH or not head.startswith(b"GRIB"):
                    break
                length = int.from_bytes(head[8:16], "big")
                message = head + _read_exact(response.raw, length - INDICATOR_LENGTH)
                if len(message) < length:
                    raise OSError(f"stream ended inside a message in {url}")
                messages.append(message)
        finally:
            response.close()
        return messages

    def _fetch_with(
        self, url: str, run: datetime, layout: Layout, wants: Callable[[Header], bool], exact: bool
    ) -> list[bytes] | None:
        """Wanted messages of `url`, located through `layout`; None if the file does not match it.

        `exact` means the layout was built from this very file, so its offsets are used as is.
        """
        rows = layout["messages"]
        headers = [_row_header(row, run) for row in rows]
        wanted = [i for i, header in enumerate(headers) if wants(header)]
        if not wanted:
            return [] if exact else None
        # Consecutive wanted messages are read in one stream, unless the gap is big enough
        # that finding the next one afresh costs less than reading through the gap.
        spans = [[wanted[0]]]
        for i in wanted[1:]:
            previous = rows[spans[-1][-1]]
            if rows[i][7] - (previous[7] + previous[8]) > GAP_BYTES:
                spans.append([i])
            else:
                spans[-1].append(i)
        out, anchor = [], None
        for span in spans:
            first, last = span[0], span[-1]
            if exact:
                offset = rows[first][7]
            else:
                offset = self.probe(url, run, layout, first) if anchor is None else None
                if offset is None:
                    offset = self.search(url, run, layout, first, anchor)
                if offset is None:
                    return None
            messages = self.read_messages(url, offset, last - first + 1)
            if len(messages) < last - first + 1:
                return None
            keep = set(span)
            for i, message in zip(range(first, last + 1), messages):
                if not _same_message(parse_header(message), headers[i]):
                    return None
                if i in keep:
                    out.append(message)
            anchor = (offset + sum(map(len, messages)), last + 1)
        return out

    def fetch_file(
        self,
        url: str,
        run: datetime,
        group: str,
        wants: Callable[[Header], bool],
    ) -> list[bytes]:
        """The wanted messages of one archive file, walking it if no layout matches."""
        tried = self.layouts(group)
        for layout in tried:
            messages = self._fetch_with(url, run, layout, wants, exact=False)
            if messages is not None:
                return messages
        # One walk per group at a time: workers that were waiting try its layout first.
        with self._walk_locks.setdefault(group, threading.Lock()):
            for layout in [layout for layout in self.layouts(group) if layout not in tried]:
                messages = self._fetch_with(url, run, layout, wants, exact=False)
                if messages is not None:
                    return messages
            layout = self.walk(url, group)
        messages = self._fetch_with(url, run, layout, wants, exact=True)
        if messages is None:
            raise RuntimeError(f"{url} changed while it was read")
        return messages


def _row_id(row: list) -> tuple:
    return (tuple(row[:5]), row[6], row[5])


def _header_id(header: Header) -> tuple:
    return (header.key, header.step, None if math.isnan(header.level) else header.level)


def _try_header(data: bytes) -> Header | None:
    """Parse a candidate message start; None for anything that is not a complete header."""
    if not data.startswith(b"GRIB"):
        return None
    try:
        return parse_header(data)
    except (ValueError, KeyError, IndexError, struct.error):
        return None


def _read_exact(raw, size: int) -> bytes:
    chunks, remaining = [], size
    while remaining:
        chunk = raw.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def output_path(raw_dir: Path, run: datetime, name: str) -> Path:
    return raw_dir / f"{run:%Y/%m/%d}" / f"{run:%Y%m%d%H%M}_{name}.grib"


def fetch(
    archive: Archive,
    run: datetime,
    name: str,
    selection: Selection,
    destination: Path,
) -> tuple[int, list[str]]:
    """Write the selected messages of one field and run; returns (message count, missing files)."""
    field = FIELDS[name]
    wants = lambda header: selection.wants(field, header)  # noqa: E731
    messages, missing = [], []
    for suffix, first, last in PARTS:
        if last < selection.min_step or first > selection.max_step:
            continue
        group = field.group + suffix
        url = run_url(run, group)
        try:
            messages.extend(archive.fetch_file(url, run, group, wants))
        except MissingFile:
            missing.append(url.rsplit("/", 1)[1])
    if messages:
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        partial.write_bytes(b"".join(messages))
        partial.replace(destination)
    return len(messages), missing


def _date(text: str) -> date:
    return datetime.strptime(text, "%Y-%m-%d").date()


def parse_args() -> argparse.Namespace:
    cfg = paths.config("ukv")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--start", type=_date, help="first run date, YYYY-MM-DD (required unless --list-fields)",
    )
    parser.add_argument("--end", type=_date, help="last run date, inclusive (default: --start)")
    parser.add_argument("--fields", nargs="+", choices=sorted(FIELDS), default=cfg["fields"])
    parser.add_argument("--runs", nargs="+", type=int, default=cfg["runs"], help="run hours (UTC)")
    parser.add_argument(
        "--steps",
        nargs=2,
        type=int,
        default=cfg["steps"],
        metavar=("MIN", "MAX"),
        help="lead times in hours, inclusive",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=float,
        default=cfg["pressure_levels"],
        help="hPa, for *_pl fields",
    )
    parser.add_argument("--workers", type=int, default=cfg["workers"])
    parser.add_argument(
        "--dry-run", action="store_true", help="count pending files and estimate their size",
    )
    parser.add_argument(
        "--list-fields", action="store_true", help="describe the available fields and exit",
    )
    parser.add_argument(
        "--constants",
        action="store_true",
        help="fetch the orography and land fraction file and exit",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def estimate_bytes(archive: Archive, name: str, selection: Selection, run: datetime) -> int | None:
    field, total = FIELDS[name], 0
    for suffix, first, last in PARTS:
        if last < selection.min_step or first > selection.max_step:
            continue
        layouts = archive.layouts(field.group + suffix)
        if not layouts:
            return None
        total += sum(
            row[8]
            for row in layouts[0]["messages"]
            if selection.wants(field, _row_header(row, run))
        )
    return total


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.list_fields:
        for name, field in FIELDS.items():
            print(f"{name:12s} {field.group:11s} {field.description}")
        return 0
    cfg = paths.config("ukv")
    if args.constants:
        destination = paths.resolve(cfg["constants_path"])
        response = Archive(destination.parent, ceda.token()).get(CONSTANTS_URL, "0-")
        if not response.content.startswith(b"GRIB"):
            raise SystemExit(f"{CONSTANTS_URL} did not return GRIB data")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(response.content)
        LOGGER.info("wrote %s", destination)
        return 0
    if args.start is None:
        raise SystemExit("--start is required")
    raw_dir = paths.resolve(cfg["raw_dir"])
    archive = Archive(paths.resolve(cfg["layout_dir"]), ceda.token())
    selection = Selection(args.steps[0], args.steps[1], tuple(args.levels))

    end = args.end or args.start
    days = [args.start + timedelta(days=offset) for offset in range((end - args.start).days + 1)]
    tasks = [
        (run, name, output_path(raw_dir, run, name))
        for day in days
        for run in (datetime(day.year, day.month, day.day, hour) for hour in sorted(args.runs))
        for name in args.fields
    ]
    pending = [task for task in tasks if not task[2].exists()]
    LOGGER.info(
        "%d files requested, %d already present, %d pending",
        len(tasks),
        len(tasks) - len(pending),
        len(pending),
    )
    if args.dry_run:
        sizes = {
            name: estimate_bytes(archive, name, selection, datetime(2000, 1, 1))
            for name in args.fields
        }
        known = [sizes[name] for _run, name, _path in pending if sizes[name] is not None]
        unknown = sum(sizes[name] is None for _run, name, _path in pending)
        LOGGER.info("estimated download ~%.1f GB%s", sum(known) / 1e9,
                    f" plus {unknown} files with no layout yet" if unknown else "")
        return 0

    failures, missing, written = [], [], 0
    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(fetch, archive, run, name, selection, path): (run, name)
            for run, name, path in pending
        }
        for done, future in enumerate(as_completed(futures), start=1):
            run, name = futures[future]
            try:
                count, absent = future.result()
            except TokenError as error:
                LOGGER.error("%s", error)
                pool.shutdown(cancel_futures=True)
                return 2
            except Exception as error:  # keep going; report at the end
                failures.append((run, name, error))
                LOGGER.warning("%s %s failed: %s", f"{run:%Y%m%d%H%M}", name, error)
                continue
            missing.extend(absent)
            written += count > 0
            if count == 0 and not absent:
                LOGGER.warning("%s %s: no matching messages", f"{run:%Y%m%d%H%M}", name)
            LOGGER.info("[%d/%d] %s %s: %d messages (%.0fs elapsed)", done, len(pending),
                        f"{run:%Y%m%d%H%M}", name, count, time.monotonic() - started)
    for name in sorted(set(missing)):
        LOGGER.warning("missing from the archive: %s", name)
    LOGGER.info(
        "wrote %d files; %d failed; %d source files missing",
        written,
        len(failures),
        len(set(missing)),
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
