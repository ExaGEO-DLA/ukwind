"""Reliably mirror the CEDA MIDAS Open dataset.

Reads: the CEDA archive (needs the CEDA token)
Writes: `data/raw/midas/` (`midas.input_dir`)
Run: python -m ukwind.data.midas.download [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import html.parser
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen

from ukwind import paths


DATASET_URL = (
	"https://dap.ceda.ac.uk/badc/ukmo-midas-open/data/"
	"uk-hourly-weather-obs/dataset-version-202607/"
)
DEFAULT_TIMEOUT = 60.0
CHUNK_SIZE = 1024 * 1024
PROGRESS_INTERVAL = 0.5


@dataclass(frozen=True)
class RemoteFile:
	url: str
	relative_path: PurePosixPath
	size: int | None


def status(marker: str, message: str) -> None:
	print(f"[{marker}] {message}", flush=True)


class IndexParser(html.parser.HTMLParser):
	def __init__(self) -> None:
		super().__init__()
		self.links: list[str] = []

	def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
		if tag.lower() != "a":
			return
		href = dict(attrs).get("href")
		if href:
			self.links.append(href)


def parse_index(body: str) -> list[tuple[str, int | None]]:
	parser = IndexParser()
	parser.feed(body)
	results: list[tuple[str, int | None]] = []
	lines = body.splitlines()
	for href in parser.links:
		size = None
		for line in lines:
			if f'href="{href}"' not in line and f"href='{href}'" not in line:
				continue
			suffix = line.split("</a>", 1)[-1]
			match = re.search(r"(\d+)\s*$", suffix)
			if match:
				size = int(match.group(1))
			break
		results.append((href, size))
	return results


def request(url: str, token: str, *, timeout: float, headers: dict[str, str] | None = None):
	request_headers = {"Authorization": f"Bearer {token}", "User-Agent": "midas-downloader/1.0"}
	if headers:
		request_headers.update(headers)
	return urlopen(Request(url, headers=request_headers), timeout=timeout)


def retry_request(
	url: str,
	token: str,
	*,
	timeout: float,
	retries: int,
	headers: dict[str, str] | None = None,
) -> bytes:
	for attempt in range(retries + 1):
		try:
			with request(url, token, timeout=timeout, headers=headers) as response:
				return response.read()
		except (HTTPError, URLError, OSError) as error:
			if attempt == retries:
				raise RuntimeError(f"request failed after {retries + 1} attempts: {error}") from error
			delay = min(30.0, 2**attempt)
			print(f"[RETRY] request failed ({error}); retrying in {delay:g}s", file=sys.stderr, flush=True)
			time.sleep(delay)
	raise AssertionError("unreachable")


def safe_relative_path(root_url: str, url: str) -> PurePosixPath:
	root_path = urlparse(root_url).path.rstrip("/") + "/"
	path = urlparse(url).path
	if not path.startswith(root_path):
		raise ValueError(f"URL escapes dataset root: {url}")
	relative = unquote(path[len(root_path) :])
	candidate = PurePosixPath(relative)
	if not relative or candidate.is_absolute() or ".." in candidate.parts:
		raise ValueError(f"unsafe dataset path: {relative!r}")
	return candidate


def crawl_files(root_url: str, token: str, *, timeout: float, retries: int) -> list[RemoteFile]:
	pending = [root_url]
	visited: set[str] = set()
	files: list[RemoteFile] = []
	while pending:
		directory_url = pending.pop()
		if directory_url in visited:
			continue
		visited.add(directory_url)
		status("CRAWL", f"index {len(visited)} (queued: {len(pending)}): {directory_url}")
		body = retry_request(directory_url, token, timeout=timeout, retries=retries).decode(
			"utf-8", errors="replace"
		)
		for href, size in parse_index(body):
			if href in {"../", "./"} or href.startswith(("/", "#")):
				continue
			child_url = urljoin(directory_url, href)
			parsed = urlparse(child_url)
			if parsed.netloc != urlparse(root_url).netloc:
				continue
			if href.endswith("/"):
				pending.append(child_url)
				continue
			relative_path = safe_relative_path(root_url, child_url)
			files.append(RemoteFile(child_url, relative_path, size))
	return sorted(files, key=lambda item: str(item.relative_path))


def local_path(output_root: Path, root_url: str, remote: RemoteFile) -> Path:
	return output_root / urlparse(root_url).netloc / Path(*remote.relative_path.parts)


def looks_like_error_page(path: Path) -> bool:
	with path.open("rb") as stream:
		prefix = stream.read(512).lstrip().lower()
	return prefix.startswith((b"<!doctype html", b"<html", b"<?xml"))


def is_valid_file(path: Path, expected_size: int | None) -> bool:
	try:
		if not path.is_file() or (expected_size is not None and path.stat().st_size != expected_size):
			return False
		if looks_like_error_page(path):
			return False
		if path.suffix.lower() != ".csv":
			return True
		with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
			reader = csv.reader(stream)
			first_row = next(reader, None)
			if not first_row or len(first_row) < 2 or first_row[:2] != ["Conventions", "G"]:
				return False
			checked = 1
			for row in reader:
				if not row:
					return False
				checked += 1
				if checked == 5:
					break
		return checked > 0
	except (OSError, UnicodeError, csv.Error):
		return False


def format_bytes(value: int) -> str:
	units = ("B", "KiB", "MiB", "GiB", "TiB")
	amount = float(value)
	for unit in units:
		if amount < 1024 or unit == units[-1]:
			return f"{amount:.1f} {unit}" if unit != "B" else f"{value} B"
		amount /= 1024
	return f"{value} B"


def show_progress(label: str, transferred: int, total: int | None, started: float) -> None:
	elapsed = max(time.monotonic() - started, 0.001)
	rate = format_bytes(int(transferred / elapsed)) + "/s"
	if total:
		percent = min(100.0, transferred * 100 / total)
		progress = f"{format_bytes(transferred)}/{format_bytes(total)}"
		message = f"  {label}: {percent:6.2f}% {progress} at {rate}"
	else:
		message = f"  {label}: {format_bytes(transferred)} at {rate}"
	print(message[:160].ljust(160), end="\r", flush=True)


def download_file(
	remote: RemoteFile,
	destination: Path,
	token: str,
	*,
	timeout: float,
	retries: int,
) -> bool:
	partial = destination.with_name(destination.name + ".part")
	for attempt in range(retries + 1):
		existing_size = partial.stat().st_size if partial.exists() else 0
		if remote.size is not None and existing_size == remote.size:
			if is_valid_file(partial, remote.size):
				destination.parent.mkdir(parents=True, exist_ok=True)
				os.replace(partial, destination)
				return True
			partial.unlink()
			existing_size = 0
		if remote.size is not None and existing_size > remote.size:
			existing_size = 0
		headers = {"Range": f"bytes={existing_size}-"} if existing_size else None
		try:
			with request(remote.url, token, timeout=timeout, headers=headers) as response:
				status = response.getcode()
				resume = existing_size > 0 and status == 206
				if existing_size and not resume:
					existing_size = 0
				mode = "ab" if resume else "wb"
				destination.parent.mkdir(parents=True, exist_ok=True)
				transferred = existing_size
				started = time.monotonic()
				last_progress = 0.0
				label = str(remote.relative_path)
				with partial.open(mode) as output:
					while chunk := response.read(CHUNK_SIZE):
						output.write(chunk)
						transferred += len(chunk)
						if time.monotonic() - last_progress >= PROGRESS_INTERVAL:
							show_progress(label, transferred, remote.size, started)
							last_progress = time.monotonic()
					output.flush()
					os.fsync(output.fileno())
			actual_size = partial.stat().st_size
			if remote.size is not None and actual_size != remote.size:
				raise IOError(f"expected {remote.size} bytes, received {actual_size}")
			if not is_valid_file(partial, remote.size):
				raise IOError("downloaded content failed integrity checks")
			show_progress(str(remote.relative_path), actual_size, remote.size, started)
			print()
			os.replace(partial, destination)
			return resume
		except (HTTPError, URLError, OSError) as error:
			if attempt == retries:
				raise RuntimeError(f"download failed after {retries + 1} attempts: {error}") from error
			delay = min(30.0, 2**attempt)
			print(f"[RETRY] download failed ({error}); retrying in {delay:g}s", file=sys.stderr, flush=True)
			time.sleep(delay)
	raise AssertionError("unreachable")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
	)
	parser.add_argument(
		"--output", type=Path, default=paths.resolve(paths.config("midas")["input_dir"]),
		help="mirror root (default: midas.input_dir in config.yaml)",
	)
	parser.add_argument(
		"--dry-run", action="store_true", help="crawl and list pending files without downloading",
	)
	parser.add_argument(
		"--retries", type=int, default=5, help="retries per request or file (default: 5)",
	)
	parser.add_argument(
		"--timeout", type=float, default=DEFAULT_TIMEOUT, help="network timeout in seconds",
	)
	return parser.parse_args()


def main() -> int:
	args = parse_args()
	status("START", "MIDAS downloader starting.")
	token = os.environ.get("TOKEN_CEDA")
	if not token:
		print("TOKEN_CEDA is not set; export the CEDA bearer token first.", file=sys.stderr)
		return 2
	if args.retries < 0 or args.timeout <= 0:
		print("--retries must be non-negative and --timeout must be positive.", file=sys.stderr)
		return 2

	try:
		files = crawl_files(DATASET_URL, token, timeout=args.timeout, retries=args.retries)
	except (RuntimeError, ValueError, UnicodeError) as error:
		print(f"Unable to crawl dataset: {error}", file=sys.stderr)
		return 1

	status("SCAN", f"crawl complete: found {len(files)} files; checking local files...")
	skipped = 0
	pending: list[tuple[RemoteFile, Path]] = []
	for remote in files:
		destination = local_path(args.output, DATASET_URL, remote)
		if is_valid_file(destination, remote.size):
			skipped += 1
		else:
			pending.append((remote, destination))

	status("QUEUE", f"found {len(files)} files; {skipped} complete, {len(pending)} pending")
	if args.dry_run:
		for remote, destination in pending:
			size = f" ({remote.size} bytes)" if remote.size is not None else ""
			print(f"  {destination}{size}")
		return 0

	failures: list[tuple[RemoteFile, str]] = []
	downloaded = 0
	resumed = 0
	for index, (remote, destination) in enumerate(pending, start=1):
		status("DOWNLOAD", f"{index}/{len(pending)} {remote.relative_path}")
		try:
			did_resume = download_file(
				remote, destination, token, timeout=args.timeout, retries=args.retries
			)
			downloaded += 1
			resumed += int(did_resume)
			status("OK", str(remote.relative_path))
		except RuntimeError as error:
			failures.append((remote, str(error)))
			print(f"[FAIL] {remote.relative_path}: {error}", file=sys.stderr, flush=True)

	status(
		"DONE",
		f"downloaded {downloaded} files ({resumed} resumed); skipped {skipped} complete files",
	)
	if failures:
		print(f"{len(failures)} files failed:", file=sys.stderr)
		for remote, error in failures:
			print(f"  {remote.url}: {error}", file=sys.stderr)
		return 1
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
