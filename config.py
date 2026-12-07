"""Project-wide paths and settings."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# The local SQLite database. Can be overridden with the SALES_DB_PATH
# environment variable. The file is created automatically on the first run.
DB_PATH = Path(os.environ.get("SALES_DB_PATH", DATA_DIR / "sales.db"))

SAMPLE_CSV = DATA_DIR / "sample_sales.csv"

# Firebase service-account key (see README.md, "Firebase setup").
# Can be overridden with the FIREBASE_CREDENTIALS environment variable.
# NEVER commit the real key file - it is excluded in .gitignore.
DEFAULT_FIREBASE_KEY = BASE_DIR / "firebase_config" / "serviceAccountKey.json"
