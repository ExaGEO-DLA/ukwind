"""HTTP GET with retries, shared by the downloaders of the public APIs (Elexon, NESO, gov.uk)."""

from __future__ import annotations

import time

import requests


# Seconds to connect, and between two reads: now and then a request stalls, and the same
# request answers in seconds when sent again. One session keeps the connections open.
TIMEOUT = (10, 20)
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
NETWORK_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def get(url: str, params: list[tuple[str, str]] | dict | None = None, attempts: int = 6,
        timeout: tuple[float, float] = TIMEOUT) -> requests.Response:
    """GET `url`, retrying on rate limits, server errors, timeouts and broken connections."""
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=timeout)
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response
            wait = float(response.headers.get("Retry-After", 2 ** attempt))
            error = f"HTTP {response.status_code}"
        except NETWORK_ERRORS as exc:
            wait, error = 2 ** attempt, repr(exc)
        if attempt < attempts - 1:
            time.sleep(wait)
    raise RuntimeError(f"{url}: {error} after {attempts} attempts")
