from __future__ import annotations

import zipfile
from pathlib import Path

from src.config import SUPPORTED_EXTENSIONS


class ZipProcessor:
    def extract(self, zip_path: Path, extract_dir: Path) -> list[Path]:
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                target = (extract_dir / member.filename).resolve()
                if not str(target).startswith(str(extract_dir.resolve())):
                    raise ValueError(f"Unsafe zip path: {member.filename}")
                zf.extract(member, extract_dir)
        return self.scan_supported_files(extract_dir)

    def scan_supported_files(self, root: Path) -> list[Path]:
        files: list[Path] = []
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(path)
        return sorted(files)
