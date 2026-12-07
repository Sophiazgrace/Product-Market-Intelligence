"""Project paths and constant metadata."""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("EXMARKET_DATA_DIR", ROOT / "data"))
MODELS_DIR = ROOT / "models"
HOLDOUT_PERIOD = "2018-06-25 to 2018-08-13"
