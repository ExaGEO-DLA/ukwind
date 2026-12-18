"""CEDA archive access token."""

from __future__ import annotations

import os

from ukwind import paths


TOKEN_NAMES = ("TOKEN_CEDA", "CEDA_TOKEN")


def token() -> str:
    """Return the CEDA bearer token from `.env` at the repo root, else from the environment.

    `.env` wins because website tokens expire after 3 days and are refreshed there,
    while an old token can linger in the environment of a long-lived shell.
    """
    env_file = paths.ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in TOKEN_NAMES and value.strip():
                return value.strip().strip("'\"")
    for name in TOKEN_NAMES:
        if os.environ.get(name):
            return os.environ[name].strip()
    raise RuntimeError("No CEDA token: add CEDA_TOKEN=... to .env, or set TOKEN_CEDA")
