"""Shared project paths for the standalone empirical stem allomorphy tree."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATA_ROOT = DATA_ROOT / "raw"
MODELS_ROOT = DATA_ROOT / "models"
STAGING_ROOT = DATA_ROOT / "staging"
SEGMENTED_ROOT = DATA_ROOT / "segmented"
FIGURES_ROOT = PROJECT_ROOT / "figures"
