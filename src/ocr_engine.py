from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from src.utils import file_sha256, read_json, write_json


class OcrEngine:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def image_to_text(self, image_path: Path) -> dict[str, Any]:
        key = file_sha256(image_path)
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            return read_json(cache_path)

        payload = self._run_ocr_subprocess(image_path, cache_path)
        write_json(cache_path, payload)
        return payload

    def _run_ocr_subprocess(self, image_path: Path, output_path: Path) -> dict:
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.ocr_worker",
                    str(image_path),
                    str(output_path),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=240,
            )
            if result.returncode == 0 and output_path.exists():
                return read_json(output_path)
            return self._error_payload(
                image_path,
                f"OCR子进程失败，退出码 {result.returncode}: {result.stderr[-1000:]}",
            )
        except subprocess.TimeoutExpired:
            return self._error_payload(image_path, "OCR子进程超时")
        except Exception as exc:
            return self._error_payload(image_path, str(exc))

    def _error_payload(self, image_path: Path, error: str) -> dict:
        with Image.open(image_path) as image:
            width = image.width
            height = image.height
        return {
            "image": str(image_path),
            "width": width,
            "height": height,
            "text": "",
            "blocks": [],
            "error": error,
        }
