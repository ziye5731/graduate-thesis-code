#!/usr/bin/env python3
"""Run this experiment from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import experiment
from thesis_experiments.cli import main


if __name__ == "__main__":
    main(experiment)
