"""Import cfgrib with the native ecCodes library available. Import this before using cfgrib."""

from __future__ import annotations

import os
import sys


def _use_ecmwflibs_dll() -> None:
    """Point eccodes at the ecCodes DLL that ecmwflibs bundles (Windows only).

    On Linux and macOS the eccodes package brings its own library (the eccodeslib
    wheel), and loading ecmwflibs there fails on older glib (Rocky Linux 9).
    """
    import ecmwflibs
    import findlibs

    dll = ecmwflibs.find("eccodes")
    if dll is None:
        raise RuntimeError("Could not locate the ecCodes native library")
    # Lets Windows find the DLL's dependencies.
    os.add_dll_directory(os.path.dirname(dll))
    # Make eccodes look the library up through findlibs, and findlibs return the DLL.
    os.environ["ECCODES_PYTHON_USE_FINDLIBS"] = "1"
    findlibs.find = lambda name, *args, **kwargs: dll if name == "eccodes" else None


try:
    if sys.platform == "win32":
        _use_ecmwflibs_dll()
    import cfgrib  # noqa: F401
except Exception as exc:
    raise RuntimeError(
        "The GRIB reader is unavailable. Install cfgrib and eccodes "
        "(and ecmwflibs on Windows) in the selected kernel."
    ) from exc
