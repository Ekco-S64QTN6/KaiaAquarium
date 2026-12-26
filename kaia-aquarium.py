#!/usr/bin/env python3
"""KAIA // AQUARIUM. See README.md, or --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aquarium.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
