"""Back up `data/` as a few large archives, and restore it on another machine.

Reads: `data/raw/` and `data/processed/` (`save`), or the backup folder (`restore`)
Writes: the backup folder (`save`), or `data/` (`restore`)
Run: python -m ukwind.data.backup save|restore|status [items] [--dir FOLDER]

Each folder or file directly under `data/raw/` and `data/processed/` becomes one
zstd-compressed tar in the backup folder, e.g. `raw__midas.tar.zst`. A synced folder
(OneDrive) or a USB drive copies a handful of large files much faster than ~135k small
ones. A folder listed in `backup.split` in config.yaml gives one archive per entry
inside it instead, e.g. `raw__ukv__2016.tar.zst`, so a large dataset that keeps growing
does not rewrite one huge archive. `manifest.json` records what each archive holds, so
`save` skips unchanged items and `restore` knows what to unpack.

The backup folder is `--dir`, else `UKWIND_BACKUP_DIR`, else `<OneDrive>/ukwind-backup`.
Under WSL, both variables are also read from Windows and translated to `/mnt/...` paths.
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
from collections import deque
from collections.abc import Iterator
try:
    from compression import zstd
except ImportError:  # Python < 3.14
    from backports import zstd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from ukwind import paths


CONFIG = paths.config("backup")
SECTIONS = ("raw", "processed")
MANIFEST = "manifest.json"
SUFFIX = ".tar.zst"
# Opening a small file costs far more than reading it on Windows (antivirus scans each
# open and close), so files up to this size are read and written by a thread pool.
SMALL_FILE = 16 * 2**20
WORKERS = 16
BYTES_PER_GB = 1e9


def windows_env(name: str) -> Path | None:
    """Read a Windows user variable from WSL, as a `/mnt/...` path (None outside WSL).

    Reads the registry, since the environment WSL inherited from Windows can be stale.
    """
    if "WSL_DISTRO_NAME" not in os.environ:
        return None
    try:
        # reg.exe cannot start in a \\wsl.localhost folder, hence cwd.
        command = ["reg.exe", "query", r"HKCU\Environment", "/v", name]
        query = subprocess.run(command, cwd="/mnt/c", capture_output=True, text=True)
        if query.returncode != 0:
            return None
        # "    OneDrive    REG_EXPAND_SZ    C:\Users\..."
        value = query.stdout.strip().splitlines()[-1].split(None, 2)[2]
        windows = subprocess.run(
            ["wslpath", "-u", value], capture_output=True, text=True, check=True,
        )
        return Path(windows.stdout.strip())
    except (OSError, IndexError, subprocess.CalledProcessError):
        return None


def default_backup_dir() -> Path | None:
    if "UKWIND_BACKUP_DIR" in os.environ:
        return Path(os.environ["UKWIND_BACKUP_DIR"]).expanduser()
    if "OneDrive" in os.environ:
        return Path(os.environ["OneDrive"]) / "ukwind-backup"
    # WSL does not see Windows user variables, so read the same two settings from Windows.
    if folder := windows_env("UKWIND_BACKUP_DIR"):
        return folder
    if folder := windows_env("OneDrive"):
        return folder / "ukwind-backup"
    return None


def archive_name(item: str) -> str:
    """`raw/midas` -> `raw__midas.tar.zst`."""
    return item.replace("/", "__") + SUFFIX


def folder_items(folder: Path) -> list[str]:
    """Entries of `folder` as items, recursing into the `split` folders in config.yaml."""
    items = []
    for path in sorted(folder.iterdir()):
        item = path.relative_to(paths.DATA_DIR).as_posix()
        if any(fnmatch.fnmatch(item, pattern) for pattern in CONFIG["exclude"]):
            continue
        if path.is_dir() and item in CONFIG.get("split", []):
            items.extend(folder_items(path))
        else:
            items.append(item)
    return items


def local_items() -> list[str]:
    """Items under `data/` (as `raw/midas`, or `raw/ukv/2016` in a split folder), minus the
    `exclude` patterns.
    """
    items = []
    for section in SECTIONS:
        folder = paths.DATA_DIR / section
        if folder.is_dir():
            items.extend(folder_items(folder))
    return items


def save_items(items: list[str]) -> list[str]:
    """Items named on the command line, with a `split` folder (or one above it) expanded as
    `local_items` does, so `save processed/forecasts` still writes one archive per entry.
    """
    expanded = []
    for item in items:
        path = paths.DATA_DIR / item
        splits = CONFIG.get("split", [])
        holds_split = any(split == item or split.startswith(item + "/") for split in splits)
        if path.is_dir() and holds_split:
            expanded.extend(folder_items(path))
        else:
            expanded.append(item)
    return expanded


def restore_items(items: list[str], manifest: dict) -> list[str]:
    """Items named on the command line -> the backed-up items they are or contain."""
    expanded = []
    for item in items:
        inside = sorted(name for name in manifest if name.startswith(item + "/"))
        expanded.extend(inside if item not in manifest and inside else [item])
    return expanded


def walk_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [Path(root) / name for root, _, names in os.walk(path) for name in sorted(names)]


def signature(files: list[Path]) -> dict[str, int]:
    """File count, total size and newest mtime: changes whenever a stage rewrites an item.

    The mtime is in whole seconds, so it survives the round trip through a tar.
    """
    stats = [file.stat() for file in files]
    return {
        "files": len(stats),
        "bytes": sum(stat.st_size for stat in stats),
        "mtime": max((int(stat.st_mtime) for stat in stats), default=0),
    }


def read_ahead(files: list[Path]) -> Iterator[tuple[Path, os.stat_result, bytes | None]]:
    """Yield each file with its stat and, for small files, its contents read in threads."""

    def read(file: Path) -> tuple[os.stat_result, bytes | None]:
        stat = file.stat()
        return stat, file.read_bytes() if stat.st_size <= SMALL_FILE else None

    with ThreadPoolExecutor(WORKERS) as pool:
        pending: deque = deque()
        for file in files:
            pending.append((file, pool.submit(read, file)))
            if len(pending) > 2 * WORKERS:
                done, future = pending.popleft()
                yield done, *future.result()
        while pending:
            done, future = pending.popleft()
            yield done, *future.result()


def rename(source: Path, target: Path, attempts: int = 30) -> None:
    """`source.replace(target)`, retrying while Windows still holds files open.

    Antivirus keeps freshly written files open for a moment, and Windows cannot rename
    a folder while anything inside it is open.
    """
    for attempt in range(attempts):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(2)


def write_file(path: Path, data: bytes, mtime: float) -> None:
    path.write_bytes(data)
    os.utime(path, (mtime, mtime))


def read_manifest(backup_dir: Path) -> dict[str, dict]:
    path = backup_dir / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_manifest(backup_dir: Path, manifest: dict[str, dict]) -> None:
    temporary = backup_dir / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(backup_dir / MANIFEST)


def save(backup_dir: Path, items: list[str], level: int, force: bool = False) -> None:
    """Write one archive per changed item. Archives are written to `.tmp` and then renamed."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(backup_dir)
    options = {
        zstd.CompressionParameter.compression_level: level,
        zstd.CompressionParameter.nb_workers: os.cpu_count() or 1,
    }
    written = 0
    for number, item in enumerate(items, 1):
        step = f"[{number}/{len(items)}] {item}"
        source = paths.DATA_DIR / item
        files = walk_files(source)
        current = signature(files)
        archive = backup_dir / archive_name(item)
        previous = manifest.get(item, {})
        if not force and archive.is_file() and previous.get("source") == current:
            print(f"{step}: unchanged; skipping")
            continue

        temporary = archive.with_name(archive.name + ".tmp")
        with (
            zstd.ZstdFile(temporary, "w", options=options) as stream,
            tarfile.open(fileobj=stream, mode="w") as tar,
            tqdm(
                total=current["bytes"], desc=step, unit="B", unit_scale=True, dynamic_ncols=True,
            ) as progress,
        ):
            for file, stat, data in read_ahead(files):
                arcname = file.relative_to(source.parent).as_posix()
                if data is None:
                    tar.add(file, arcname=arcname, recursive=False)
                else:
                    info = tarfile.TarInfo(arcname)
                    info.size, info.mtime, info.mode = len(data), stat.st_mtime, 0o644
                    tar.addfile(info, io.BytesIO(data))
                progress.update(stat.st_size)
        rename(temporary, archive)
        manifest[item] = {
            "archive": archive.name, "source": current, "archive_bytes": archive.stat().st_size,
        }
        write_manifest(backup_dir, manifest)
        written += 1
        archive_gb = archive.stat().st_size / BYTES_PER_GB
        source_gb = current["bytes"] / BYTES_PER_GB
        print(f"{step}: wrote {archive} ({archive_gb:.2f} GB from {source_gb:.2f} GB)")
    total = sum(entry["archive_bytes"] for entry in manifest.values())
    skipped = len(items) - written
    print(
        f"Done: wrote {written}, skipped {skipped}; "
        f"the backup holds {total / BYTES_PER_GB:.2f} GB"
    )


def restore(backup_dir: Path, items: list[str], force: bool = False) -> None:
    """Unpack each archive into a temporary folder, then move it into place.

    An interrupted restore never leaves a half-written store where a pipeline stage
    would take it as finished (`convert` and `rechunk` skip existing stores).
    """
    manifest = read_manifest(backup_dir)
    restored = 0
    for number, item in enumerate(items, 1):
        step = f"[{number}/{len(items)}] {item}"
        target = paths.DATA_DIR / item
        if target.exists() and not force:
            print(f"{step}: already exists; skipping (use --force to replace)")
            continue

        archive = backup_dir / manifest[item]["archive"]
        if not archive.is_file():
            # e.g. OneDrive has not finished syncing it from the machine that saved it
            print(f"{step}: {archive.name} is in the manifest but not in {backup_dir}; skipping")
            continue
        staging = target.parent / f".restore-{target.name}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        total = manifest[item]["source"]["bytes"]
        # Read the members in order (no seeking): seeking a zstd stream decompresses it again.
        with (
            zstd.ZstdFile(archive) as stream,
            tarfile.open(fileobj=stream, mode="r") as tar,
            ThreadPoolExecutor(WORKERS) as pool,
            tqdm(total=total, desc=step, unit="B", unit_scale=True, dynamic_ncols=True) as progress,
        ):
            pending: deque = deque()
            folders: set[Path] = set()
            for member in tar:
                member = tarfile.data_filter(member, str(staging))  # rejects paths outside staging
                if member.isfile() and member.size <= SMALL_FILE:
                    path = staging / member.name
                    if path.parent not in folders:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        folders.add(path.parent)
                    data = tar.extractfile(member).read()
                    pending.append(pool.submit(write_file, path, data, member.mtime))
                    if len(pending) > 2 * WORKERS:
                        pending.popleft().result()
                else:
                    tar.extract(member, staging, filter="data")
                progress.update(member.size)
            for future in pending:
                future.result()

        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        rename(staging / target.name, target)
        staging.rmdir()
        restored += 1
        print(f"{step}: restored {target}")
    print(f"Done: restored {restored}, skipped {len(items) - restored}")


def status(backup_dir: Path) -> None:
    manifest = read_manifest(backup_dir)
    for item in sorted(set(local_items()) | set(manifest)):
        source = paths.DATA_DIR / item
        backed_up = manifest.get(item)
        if backed_up and not (backup_dir / backed_up["archive"]).is_file():
            state = "archive missing"
        elif not source.exists():
            state = "backup only"
        elif backed_up is None:
            state = "not backed up"
        elif backed_up["source"] == signature(walk_files(source)):
            state = "up to date"
        else:
            state = "changed"
        size = f"{backed_up['archive_bytes'] / BYTES_PER_GB:7.2f} GB" if backed_up else " " * 10
        print(f"{item:40} {size}  {state}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=["save", "restore", "status"])
    parser.add_argument("items", nargs="*", help="Items such as raw/midas (default: all)")
    parser.add_argument("--dir", type=Path, default=default_backup_dir(), help="Backup folder")
    parser.add_argument(
        "--force",
        action="store_true",
        help="save: rewrite unchanged archives; restore: replace existing data",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=3,
        help="zstd level (default: 3; higher is smaller but slower)",
    )
    args = parser.parse_intermixed_args()  # allow items after options
    if args.dir is None:
        parser.error("No backup folder: pass --dir or set UKWIND_BACKUP_DIR")

    if args.command == "save":
        items = save_items(args.items) if args.items else local_items()
        save(args.dir, items, args.level, args.force)
    elif args.command == "restore":
        manifest = read_manifest(args.dir)
        items = restore_items(args.items, manifest) if args.items else sorted(manifest)
        restore(args.dir, items, args.force)
    else:
        status(args.dir)


if __name__ == "__main__":
    main()
