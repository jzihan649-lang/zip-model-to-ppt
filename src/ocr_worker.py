from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PIL import Image


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python -m src.ocr_worker <image_path> <output_path>", file=sys.stderr)
        return 2

    image_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("FLAGS_use_mkldnn", "0")
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    from paddleocr import PaddleOCR

    engine = PaddleOCR(
        use_angle_cls=True,
        lang="ch",
        show_log=False,
        use_gpu=False,
        enable_mkldnn=False,
    )
    result = engine.ocr(str(image_path), cls=True)

    blocks = []
    lines = []
    for page_result in result or []:
        for item in page_result or []:
            bbox, payload = item
            text, confidence = payload
            if text:
                blocks.append({"text": text, "confidence": float(confidence), "bbox": bbox})
                lines.append(text)

    with Image.open(image_path) as image:
        width = image.width
        height = image.height

    payload = {
        "image": str(image_path),
        "width": width,
        "height": height,
        "text": "\n".join(lines),
        "blocks": blocks,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
