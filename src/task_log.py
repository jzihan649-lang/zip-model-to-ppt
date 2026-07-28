from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.utils import write_json


class TaskLogger:
    def __init__(self, task_dir: Path):
        self.task_dir = task_dir
        self.log_path = task_dir / "task.log"
        self.status_path = task_dir / "status.json"

    def log(self, message: str, **fields) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        status = {"time": timestamp, "message": message, **fields}
        write_json(self.status_path, status)
