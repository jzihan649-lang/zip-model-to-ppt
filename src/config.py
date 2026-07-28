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
    ".csv",
    ".png",
    ".jpg",
    ".jpeg",
    ".txt",
}


def ensure_data_dirs() -> None:
    for path in (DATA_DIR, UPLOADS_DIR, TASKS_DIR, OUTPUTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
