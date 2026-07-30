import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
TASKS_DIR = DATA_DIR / "tasks"
OUTPUTS_DIR = DATA_DIR / "outputs"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".xlsm",
    ".xls",
    ".csv",
    ".png",
    ".jpg",
    ".jpeg",
    ".txt",
}

NESTED_ZIP_ENABLED = os.getenv("NESTED_ZIP_ENABLED", "1") == "1"
NESTED_ZIP_MAX_DEPTH = int(os.getenv("NESTED_ZIP_MAX_DEPTH", "2"))
NESTED_ZIP_MAX_FILES = int(os.getenv("NESTED_ZIP_MAX_FILES", "5000"))
NESTED_ZIP_MAX_TOTAL_EXTRACTED_MB = int(os.getenv("NESTED_ZIP_MAX_TOTAL_EXTRACTED_MB", "2048"))
NESTED_ZIP_MAX_ARCHIVE_MB = int(os.getenv("NESTED_ZIP_MAX_ARCHIVE_MB", "1536"))


def ensure_data_dirs() -> None:
    for path in (DATA_DIR, UPLOADS_DIR, TASKS_DIR, OUTPUTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
