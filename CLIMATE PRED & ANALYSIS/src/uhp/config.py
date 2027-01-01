"""Paths and shared limits."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
CACHE_DIR = DATA_DIR / "cache"

OFFSET_CAP = 4.0
LAPSE_C_PER_M = 0.0065
HOT_Z_THRESHOLD = 1.5
HOLDOUT_FRACTION = 0.2
MIN_SUPERVISED_ROWS = 40
FORECAST_DAYS = 7

SAMPLE_LAT = 25.2854
SAMPLE_LON = 51.5310
SAMPLE_GRID_N = 4
SAMPLE_RADIUS_KM = 8.0

HTTP_HEADERS = {"User-Agent": "urban-heat-patterns/1.0 (local educational app)"}
