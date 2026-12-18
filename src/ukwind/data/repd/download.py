"""Download the latest Renewable Energy Planning Database extract.

Reads: the gov.uk content API
Writes: `data/raw/repd/<published name>.csv` (`repd.raw_dir`)
Run: python -m ukwind.data.repd.download

DESNZ publishes the database every quarter on gov.uk as one CSV of every renewable project
of 150 kW or more, at every planning stage. The publication's record (`repd.publication`,
the gov.uk content API) lists the current file; it is saved under its published name in
`repd.raw_dir` and skipped if already there. Older extracts are kept: `read.sites()` takes
the newest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ukwind import files, paths
from ukwind.data import http


CONFIG = paths.config("repd")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])


def latest_url() -> str:
    """URL of the CSV attached to the publication."""
    attachments = http.get(CONFIG["publication"]).json()["details"]["attachments"]
    urls = [a["url"] for a in attachments if a["url"].lower().endswith(".csv")]
    if len(urls) != 1:
        raise RuntimeError(f"Expected one CSV in the REPD publication, found {urls}")
    return urls[0]


def run() -> Path:
    url = latest_url()
    path = RAW_DIR / url.rsplit("/", 1)[-1]
    if path.exists():
        print(f"REPD: exists ({path})")
        return path
    files.write_bytes(http.get(url, timeout=(10, 60)).content, path)
    print(f"REPD: {path.stat().st_size / 1e6:.1f} MB -> {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()
