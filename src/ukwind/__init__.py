"""AI weather models (AIFS) for UK wind and solar renewable-energy forecasting."""

import sys

# On Linux the ecCodes wheel (eccodeslib) preloads eckitlib, which bundles its own PROJ, into
# the global symbol scope. If pyproj loads after it, pyproj's PROJ binds to those symbols and
# both copies free the same objects when Python exits, which crashes it. Loading pyproj first
# keeps them apart, so do it here, before any ukwind module can import ecCodes or earthkit.
if sys.platform != "win32":
    import pyproj  # noqa: F401
