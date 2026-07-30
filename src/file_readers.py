from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import fitz
import pandas as pd
from docx import Document
from PIL import Image

from src.models import ParsedChunk, SourceRef
from src.ocr_engine import OcrEngine


class FileReader:
    def __init__(self, ocr_engine: OcrEngine):
        self.ocr_engine = ocr_engine

    def parse_file(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(path, base_dir)
        if suffix == ".docx":
            return self._parse_docx(path, base_dir)
        if suffix in {".xlsx", ".xlsm", ".xls"}:
            return self._parse_excel(path, base_dir)
        if suffix == ".csv":
            return self._parse_csv(path, base_dir)
        if suffix in {".png", ".jpg", ".jpeg"}:
            return self._parse_image(path, base_dir)
        if suffix == ".txt":
            return self._parse_txt(path, base_dir)
        return []

    def _relative(self, path: Path, base_dir: Path) -> str:
        try:
            return str(path.relative_to(base_dir))
        except ValueError:
            return path.name

    def _chunk(self, path: Path, base_dir: Path, kind: str, location: str, text: str) -> ParsedChunk:
        rel = self._relative(path, base_dir)
        snippet = text.strip().replace("\n", " ")[:240]
        return ParsedChunk(
            file=rel,
            kind=kind,
            location=location,
            text=text.strip(),
            sources=[SourceRef(file=rel, location=location, snippet=snippet)],
        )

    def _parse_pdf(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        chunks: list[ParsedChunk] = []
        if not self._has_pdf_header(path):
            raise ValueError("文件后缀是 .pdf，但内容不是标准 PDF（文件头不是 %PDF），可能已损坏、加密或从压缩包中异常提取")
        doc = fitz.open(path)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for idx, page in enumerate(doc, start=1):
                try:
                    text = page.get_text("text").strip()
                    if len(text) < 20:
                        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                        image_path = tmp_dir / f"{path.stem}_p{idx}.png"
                        pix.save(image_path)
                        ocr = self.ocr_engine.image_to_text(image_path)
                        text = ocr.get("text", "")
                except Exception as exc:
                    text = f"[第 {idx} 页解析失败：{exc}]"
                if text.strip():
                    chunks.append(self._chunk(path, base_dir, "pdf", f"第 {idx} 页", text))
        doc.close()
        return chunks

    def _has_pdf_header(self, path: Path) -> bool:
        try:
            with path.open("rb") as file:
                return file.read(5).startswith(b"%PDF")
        except OSError:
            return False

    def _parse_docx(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        doc = Document(path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        text = "\n".join(parts)
        chunks = [self._chunk(path, base_dir, "docx", "全文", text)] if text else []
        chunks.extend(self._extract_docx_images(path, base_dir))
        return chunks

    def _extract_docx_images(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        chunks: list[ParsedChunk] = []
        out_dir = base_dir / "_docx_media" / path.stem
        try:
            with zipfile.ZipFile(path) as archive:
                media_names = [
                    name
                    for name in archive.namelist()
                    if name.startswith("word/media/") and Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
                ]
                for idx, name in enumerate(media_names, start=1):
                    suffix = Path(name).suffix.lower()
                    out_dir.mkdir(parents=True, exist_ok=True)
                    image_path = out_dir / f"{idx:03d}{suffix}"
                    image_path.write_bytes(archive.read(name))
                    image_tag = self._classify_docx_image(image_path)
                    ocr = self.ocr_engine.image_to_text(image_path)
                    text = ocr.get("text", "").strip() or f"[Word嵌入图片] {path.name} {Path(name).name}"
                    chunk = self._chunk(image_path, base_dir, "image", f"来自Word: {path.name}", f"image_tag:{image_tag}\n{text}")
                    chunk.tags = ["docx_embedded_image", image_tag]
                    chunks.append(chunk)
        except Exception:
            return chunks
        return chunks

    def _classify_docx_image(self, image_path: Path) -> str:
        try:
            with Image.open(image_path) as image:
                width, height = image.size
            if width < 80 or height < 50:
                return "tiny"
            ratio = max(width / max(height, 1), height / max(width, 1))
            if ratio > 10:
                return "decorative"
            if width < 220 or height < 120:
                return "small_image"
            return "embedded_image"
        except Exception:
            return "unknown_image"

    def _parse_excel(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        chunks: list[ParsedChunk] = []
        sheets = pd.read_excel(path, sheet_name=None, dtype=str)
        for sheet_name, df in sheets.items():
            df = df.fillna("")
            rows = ["\t".join(map(str, df.columns))]
            for _, row in df.iterrows():
                values = [str(v).strip() for v in row.tolist()]
                if any(values):
                    rows.append("\t".join(values))
            text = "\n".join(rows)
            if text.strip():
                chunks.append(self._chunk(path, base_dir, "excel", f"Sheet: {sheet_name}", text))
        return chunks

    def _parse_csv(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        df = pd.read_csv(path, dtype=str).fillna("")
        text = df.to_csv(index=False)
        return [self._chunk(path, base_dir, "csv", "全文", text)] if text.strip() else []

    def _parse_image(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        ocr = self.ocr_engine.image_to_text(path)
        text = ocr.get("text", "")
        if not text.strip():
            text = f"[图片文件] {path.name}"
        return [self._chunk(path, base_dir, "image", "OCR", text)]

    def _parse_txt(self, path: Path, base_dir: Path) -> list[ParsedChunk]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [self._chunk(path, base_dir, "txt", "全文", text)] if text.strip() else []
