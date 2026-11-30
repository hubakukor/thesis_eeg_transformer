"""Run EEG experiments from the command line."""

from src.training.experiments import cli
import sys


if __name__ == "__main__":
    if sys.argv[1:2] == ["sweep"]:
        from src.training.parameter_sweep import cli as sweep_cli

        sys.argv.pop(1)
        sweep_cli()
    else:
        cli()
