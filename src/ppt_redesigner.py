from __future__ import annotations

import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.util import Inches, Pt

from src.models import ContentPlan, PagePlan
from src.ppt_writer import _timeline_nodes_from_table
from src.utils import truncate_text


def render_redesigned_ppt(
    template_path: Path,
    content_plan: ContentPlan,
    render_plan: dict,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation(template_path)
    style = render_plan.get("style") or {}
    slide_plans = {int(item.get("slide_number", 0)): item for item in render_plan.get("slides", []) if item.get("slide_number")}
    content_by_number = {page.slide_number: page for page in content_plan.slides}

    for idx, slide in enumerate(prs.slides, start=1):
        page = content_by_number.get(idx)
        if not page:
            continue
        design = slide_plans.get(idx) or {"layout": _fallback_layout(page), "title": page.slots.title or page.title}
        _clear_slide(slide)
        _draw_background(slide, prs, style)
        layout = design.get("layout") or _fallback_layout(page)
        if layout == "cover":
            _draw_cover(slide, prs, page, style)
        elif layout == "section":
            _draw_section(slide, prs, page, style)
        elif layout == "timeline":
            _draw_timeline_slide(slide, prs, page, style)
        elif layout == "table":
            _draw_table_slide(slide, prs, page, style)
        elif layout == "two_column":
            _draw_two_column(slide, prs, page, style)
        elif layout == "image_text":
            _draw_image_text(slide, prs, page, style)
        else:
            _draw_title_body(slide, prs, page, style)

    prs.save(output_path)
    return output_path


def _clear_slide(slide) -> None:
    tree = slide.shapes._spTree
    for element in list(tree):
        if element.tag.endswith("}nvGrpSpPr") or element.tag.endswith("}grpSpPr"):
            continue
        tree.remove(element)


def _draw_background(slide, prs: Presentation, style: dict) -> None:
    bg = _rgb(style.get("background_color", "#FFFFFF"))
    rect = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.fill.background()
    accent = _rgb(style.get("accent_color", style.get("primary_color", "#1F4E79")))
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, prs.slide_height - Inches(0.13), prs.slide_width, Inches(0.13))
    band.fill.solid()
    band.fill.fore_color.rgb = accent
    band.line.fill.background()


def _draw_cover(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    accent = _rgb(style.get("accent_color", "#1F4E79"))
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.3), prs.slide_height)
    band.fill.solid()
    band.fill.fore_color.rgb = accent
    band.line.fill.background()
    title = page.slots.title or page.title
    subtitle = page.slots.subtitle or _first_body_line(page)
    _add_text(slide, title, Inches(0.85), Inches(2.1), prs.slide_width - Inches(1.4), Inches(1.1), style, size=30, bold=True, color=style.get("primary_color", "#1F4E79"))
    if subtitle:
        _add_text(slide, subtitle, Inches(0.9), Inches(3.22), prs.slide_width - Inches(1.8), Inches(0.5), style, size=14, color="#555555")


def _draw_section(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    accent = _rgb(style.get("accent_color", "#1F4E79"))
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.25), prs.slide_width - Inches(1.6), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = accent
    line.line.fill.background()
    _add_text(slide, page.slots.title or page.title, Inches(0.8), Inches(2.45), prs.slide_width - Inches(1.6), Inches(0.65), style, size=26, bold=True, align_center=True, color=style.get("primary_color", "#1F4E79"))


def _draw_title_body(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    _draw_title(slide, prs, page, style)
    text = _body_text(page, max_chars=620)
    _add_text(slide, text, Inches(0.75), Inches(1.45), prs.slide_width - Inches(1.5), prs.slide_height - Inches(2.05), style, size=13, color="#333333")


def _draw_two_column(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    _draw_title(slide, prs, page, style)
    bullets = "\n".join(f"• {item}" for item in page.slots.bullets[:6])
    body = truncate_text(page.slots.body, 520)
    gap = Inches(0.35)
    left = Inches(0.75)
    top = Inches(1.45)
    col_w = int((prs.slide_width - Inches(1.5) - gap) / 2)
    _add_panel(slide, left, top, col_w, prs.slide_height - Inches(2.05), style)
    _add_panel(slide, left + col_w + gap, top, col_w, prs.slide_height - Inches(2.05), style)
    _add_text(slide, bullets or body, left + Inches(0.18), top + Inches(0.18), col_w - Inches(0.36), prs.slide_height - Inches(2.4), style, size=12)
    _add_text(slide, body, left + col_w + gap + Inches(0.18), top + Inches(0.18), col_w - Inches(0.36), prs.slide_height - Inches(2.4), style, size=11)


def _draw_table_slide(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    _draw_title(slide, prs, page, style)
    tables = page.slots.extra_tables or ([{"title": "", "rows": page.slots.table_rows}] if page.slots.table_rows else [])
    if not tables:
        _draw_title_body(slide, prs, page, style)
        return
    top = Inches(1.35)
    available_h = prs.slide_height - Inches(1.85)
    gap = Inches(0.22)
    table_h = int((available_h - gap * (len(tables[:2]) - 1)) / max(len(tables[:2]), 1))
    for idx, table in enumerate(tables[:2]):
        rows = _normalize_rows(table.get("rows") or [], max_rows=44, max_cols=6)
        if not rows:
            continue
        y = top + idx * (table_h + gap)
        if table.get("title"):
            _add_text(slide, str(table.get("title")), Inches(0.72), y - Inches(0.24), prs.slide_width - Inches(1.44), Inches(0.2), style, size=10, bold=True)
        _add_table(slide, rows, Inches(0.72), y, prs.slide_width - Inches(1.44), table_h, style)


def _draw_timeline_slide(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    _draw_title(slide, prs, page, style)
    nodes = _timeline_nodes_from_table(page.slots.table_rows)
    if not nodes:
        text = "\n".join([*page.slots.bullets, page.slots.body])
        nodes = re.findall(r"((?:19|20)\d{2}(?:\.\d{1,2})?)\D{0,6}(.{2,34})", text)[:10]
    nodes = nodes[:12]
    if not nodes:
        _draw_title_body(slide, prs, page, style)
        return
    accent = _rgb(style.get("accent_color", "#1F4E79"))
    rows = 1 if len(nodes) <= 6 else 2
    per_row = (len(nodes) + rows - 1) // rows
    left = Inches(0.8)
    right = prs.slide_width - Inches(0.8)
    top = Inches(2.05)
    circle = Inches(0.62 if per_row >= 6 else 0.78)
    row_gap = Inches(1.75)
    for row_idx in range(rows):
        row_nodes = nodes[row_idx * per_row : (row_idx + 1) * per_row]
        y = top + row_idx * row_gap
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, left, y + circle / 2, right, y + circle / 2)
        line.line.color.rgb = accent
        line.line.width = Pt(1.2)
        step = (right - left) / max(len(row_nodes) - 1, 1)
        for idx, (date, event) in enumerate(row_nodes):
            x = int(left + step * idx - circle / 2)
            oval = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, circle, circle)
            oval.fill.solid()
            oval.fill.fore_color.rgb = accent
            oval.line.color.rgb = accent
            _add_text(oval, str(date), 0, 0, circle, circle, style, size=9, bold=True, color="#FFFFFF", align_center=True)
            _add_text(slide, truncate_text(str(event), 30), x - Inches(0.18), y + circle + Inches(0.08), circle + Inches(0.36), Inches(0.55), style, size=7, align_center=True)


def _draw_image_text(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    _draw_title(slide, prs, page, style)
    _draw_two_column(slide, prs, page, style)


def _draw_title(slide, prs: Presentation, page: PagePlan, style: dict) -> None:
    _add_text(slide, page.slots.title or page.title, Inches(0.62), Inches(0.42), prs.slide_width - Inches(1.24), Inches(0.55), style, size=20, bold=True, color=style.get("primary_color", "#1F4E79"))


def _add_panel(slide, left, top, width, height, style: dict) -> None:
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(248, 250, 252)
    shape.line.color.rgb = RGBColor(220, 226, 232)


def _add_text(slide_or_shape, text: str, left, top, width, height, style: dict, size: int = 12, bold: bool = False, color: str = "#333333", align_center: bool = False):
    if hasattr(slide_or_shape, "text_frame"):
        shape = slide_or_shape
    else:
        shape = slide_or_shape.shapes.add_textbox(left, top, width, height)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    if align_center:
        paragraph.alignment = 2
    run = paragraph.add_run()
    run.text = text or ""
    run.font.name = style.get("font_name", "Microsoft YaHei")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = _rgb(color)
    return shape


def _add_table(slide, rows: list[list[str]], left, top, width, height, style: dict) -> None:
    shape = slide.shapes.add_table(len(rows), max(len(row) for row in rows), left, top, width, height)
    table = shape.table
    accent = _rgb(style.get("accent_color", "#1F4E79"))
    for r, row in enumerate(rows):
        for c in range(len(table.columns)):
            cell = table.cell(r, c)
            text = row[c] if c < len(row) else ""
            cell.text = str(text)
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name = style.get("font_name", "Microsoft YaHei")
                    size = 4.8 if len(rows) > 30 else (5.6 if len(rows) > 22 else (6.8 if len(rows) > 14 else 8.5))
                    run.font.size = Pt(size)
                    run.font.bold = r == 0
                    run.font.color.rgb = RGBColor(255, 255, 255) if r == 0 else RGBColor(40, 40, 40)
            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = accent


def _normalize_rows(rows: list[list[str]], max_rows: int, max_cols: int) -> list[list[str]]:
    result = []
    for row in rows[:max_rows]:
        values = [truncate_text(str(cell).strip(), 38) for cell in row[:max_cols]]
        if any(values):
            result.append(values)
    return result


def _body_text(page: PagePlan, max_chars: int) -> str:
    if page.slots.bullets:
        prefix = "\n".join(f"• {item}" for item in page.slots.bullets[:5])
        body = truncate_text(page.slots.body, max_chars - len(prefix) - 2) if page.slots.body else ""
        return "\n".join(part for part in [prefix, body] if part)
    return truncate_text(page.slots.body, max_chars)


def _first_body_line(page: PagePlan) -> str:
    text = page.slots.body or "\n".join(page.slots.bullets)
    return truncate_text(text.splitlines()[0] if text else "", 80)


def _fallback_layout(page: PagePlan) -> str:
    if page.slide_type == "cover":
        return "cover"
    if page.slide_type == "section_divider":
        return "section"
    if page.slide_type == "timeline":
        return "timeline"
    if page.slots.extra_tables or page.slots.table_rows:
        return "table"
    return "title_body"


def _rgb(value: str) -> RGBColor:
    text = str(value or "#333333").lstrip("#")
    if len(text) != 6:
        text = "333333"
    return RGBColor(int(text[:2], 16), int(text[2:4], 16), int(text[4:], 16))
