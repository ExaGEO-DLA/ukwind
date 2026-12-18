"""Build an anemoi runner for the AIFS-ENS v2.0 checkpoint on Hugging Face. Needs the `aifs` extra.

Reads: the `ecmwf/aifs-ens-2.0` checkpoint on Hugging Face
Writes: the Hugging Face cache
Run: python -m ukwind.forecast.download_model
"""

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.runners.default import DefaultRunner


def main() -> None:
    config = RunConfiguration(checkpoint={"huggingface": "ecmwf/aifs-ens-2.0"})
    DefaultRunner(config)


if __name__ == "__main__":
    main()
