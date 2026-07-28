from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from src.content_store import classify_slide
from src.models import SlideRequirement


class TemplateUnderstandingAgent:
    """Extract page requirements and immutable template intent from PPTX."""

    def analyze(self, template_path: Path) -> list[SlideRequirement]:
        return extract_slide_requirements(template_path)


def extract_slide_requirements(template_path: Path) -> list[SlideRequirement]:
    prs = Presentation(template_path)
    requirements: list[SlideRequirement] = []

    for idx, slide in enumerate(prs.slides, start=1):
        texts: list[str] = []
        placeholders: list[str] = []
        table_blueprints: list[list[list[str]]] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                text = "\n".join(p.text for p in shape.text_frame.paragraphs).strip()
                if text:
                    texts.append(text)
                if getattr(shape, "is_placeholder", False):
                    placeholders.append(text)
            if getattr(shape, "has_table", False):
                table_rows = _extract_table_rows(shape)
                if table_rows:
                    table_blueprints.append(table_rows)
                    texts.append(_table_to_text(table_rows))

        title = ""
        if slide.shapes.title and slide.shapes.title.has_text_frame:
            title = slide.shapes.title.text.strip()
        if not title:
            title = _infer_title(texts, idx)

        notes = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()

        requirement = notes or "\n".join(texts) or f"请根据模板为第 {idx} 页补充内容。"
        slide_type = classify_slide(title, requirement, placeholders)
        requirements.append(
            SlideRequirement(
                slide_number=idx,
                title=title,
                requirement=requirement,
                placeholders=placeholders,
                slide_type=slide_type,
                template_texts=texts,
                table_blueprints=table_blueprints,
            )
        )

    _mark_preserve_section_range(requirements, ["上轮投资预期与实现情况", "预期与实现情况", "预期与现实情况"])
    _mark_preserve_after_section(requirements, "\u6295\u8d44\u65b9\u6848\u53ca\u98ce\u9669\u5206\u6790")
    return requirements


def _mark_preserve_section_range(requirements: list[SlideRequirement], section_names: list[str]) -> None:
    preserve = False
    for req in requirements:
        text = f"{req.title}\n{req.requirement}"
        compact = text.replace(" ", "")
        if req.slide_type == "section_divider":
            preserve = any(name in compact for name in section_names)
        if preserve:
            req.slide_type = "preserve_after_section"


def _mark_preserve_after_section(requirements: list[SlideRequirement], section_name: str) -> None:
    preserve = False
    for req in requirements:
        text = f"{req.title}\n{req.requirement}"
        if section_name in text:
            preserve = True
        if preserve:
            req.slide_type = "preserve_after_section"


def _infer_title(texts: list[str], idx: int) -> str:
    if not texts:
        return f"第 {idx} 页"
    candidates = sorted(texts, key=lambda text: (len(text), text))
    for text in candidates:
        first_line = text.splitlines()[0].strip()
        if 2 <= len(first_line) <= 40:
            return first_line
    return texts[0].splitlines()[0].strip() or f"第 {idx} 页"


def _extract_table_rows(shape) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in shape.table.rows:
        values = []
        for cell in row.cells:
            values.append(cell.text.strip())
        if any(values):
            rows.append(values)
    return rows


def _table_to_text(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
