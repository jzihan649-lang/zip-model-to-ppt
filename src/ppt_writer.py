from __future__ import annotations

import re
from copy import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Pt

from src.models import ContentPlan, PagePlan


EMU_PER_INCH = 914400
BODY_FONT_NAME = "Microsoft YaHei"
BODY_MIN_FONT_SIZE = 15
BODY_MAX_FONT_SIZE = 18
TABLE_FONT_NAME = "Microsoft YaHei"
TABLE_MIN_FONT_SIZE = 12
TABLE_MAX_FONT_SIZE = 16
TIMELINE_CAPTION_FONT_NAME = "Microsoft YaHei"
TIMELINE_CAPTION_MIN_FONT_SIZE = 12
TIMELINE_CAPTION_MAX_FONT_SIZE = 16


def _apply_guarded_layout(plan: PagePlan, layout_item: dict | None) -> None:
    if not layout_item:
        return
    layout_name = str(layout_item.get("layout") or "")
    if layout_name == "section" and _page_has_generated_content(plan):
        layout_name = "title_body"
    plan.layout.preserve_header_above_line = bool(layout_item.get("preserve_header_above_line", True))
    plan.layout.editable_region = str(layout_item.get("editable_region") or "below_header_line")
    if layout_name in {"cover", "section", "timeline", "preserve"}:
        return
    if layout_name == "table":
        plan.layout.table_priority = True
        plan.layout.allow_body_with_table = False
        plan.layout.max_ppt_body_chars = 0
    elif layout_name == "two_column":
        plan.layout.allow_body_with_table = True
        plan.layout.max_ppt_body_chars = max(plan.layout.max_ppt_body_chars, 520)
    elif layout_name == "title_body":
        plan.layout.allow_body_with_table = True
        plan.layout.max_ppt_body_chars = max(plan.layout.max_ppt_body_chars, 420)
    elif layout_name == "image_text":
        plan.layout.allow_body_with_table = True
        plan.layout.max_ppt_body_chars = max(plan.layout.max_ppt_body_chars, 360)


def fill_ppt_template(
    template_path: Path,
    content_plan: ContentPlan,
    output_path: Path,
    extracted_dir: Path | None = None,
    layout_plan: dict | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation(template_path)
    by_number = {slide.slide_number: slide for slide in content_plan.slides}
    layout_by_number = {
        int(item.get("slide_number", 0)): item
        for item in (layout_plan or {}).get("slides", [])
        if item.get("slide_number")
    }

    for idx, slide in enumerate(prs.slides, start=1):
        plan = by_number.get(idx)
        if not plan or plan.layout.preserve_template:
            continue
        _apply_guarded_layout(plan, layout_by_number.get(idx))

        if plan.slide_type == "cover":
            _format_cover(slide, prs, plan)
            continue

        if plan.slide_type == "section_divider":
            _format_section_divider(slide, prs, plan)
            continue
        header_bottom = _header_bottom_emu(slide, prs) if plan.layout.preserve_header_above_line else int(1.05 * EMU_PER_INCH)
        timeline_rendered = False
        if plan.slide_type == "timeline":
            timeline_rendered = _fill_timeline(slide, plan)
        if timeline_rendered:
            continue
        equity_chart_rendered = False
        extra_tables_applied = False
        if plan.slots.extra_tables and _slide_has_runtime_table(slide):
            extra_tables_applied = True
        if plan.slots.table_rows and plan.slide_type != "timeline":
            _fill_tables(slide, plan)
        elif plan.slots.extra_tables and extra_tables_applied:
            _fill_tables(slide, plan)
        if plan.slots.extra_tables and not extra_tables_applied and not _slide_has_template_table(plan):
            _add_extra_tables(slide, prs, plan)
        elif _should_add_generated_table(plan):
            _add_generated_table(slide, prs, plan)

        prewritten_keep = set()
        if plan.slots.table_rows or plan.slots.extra_tables:
            prewritten_keep = {_shape_element(shape) for shape in slide.shapes if getattr(shape, "has_table", False)}
        if plan.layout.clear_template_examples:
            _cleanup_template_shapes(slide, prs, plan, keep_elements=prewritten_keep, header_bottom=header_bottom)

        runtime_tables = [shape for shape in slide.shapes if getattr(shape, "has_table", False)]
        visible_shapes = [shape for shape in slide.shapes if _is_visible_text_shape(shape, prs)]

        title_shape = _title_shape(slide, visible_shapes)
        content_shapes = _content_shapes(visible_shapes, title_shape, prs, avoid_shapes=runtime_tables, header_bottom=header_bottom)
        body_shape = content_shapes[0] if content_shapes else None

        if title_shape and plan.slots.title and plan.slide_type in {"cover", "section_divider"}:
            _set_text_fit(title_shape, plan.slots.title, bold=True, preferred_size=22, min_size=14)

        visual_shapes = []
        wants_visual = _should_add_side_visual(plan, runtime_tables)
        if extracted_dir and plan.slots.image_path and wants_visual:
            image_shape = _try_add_image(slide, prs, extracted_dir, plan, reserved_shapes=[*visible_shapes, *runtime_tables], header_bottom=header_bottom)
            if image_shape is not None:
                visual_shapes.append(image_shape)
        elif wants_visual:
            visual_shapes.extend(_add_topic_icon(slide, prs, plan, header_bottom=header_bottom))

        body_text = _body_text(plan, body_shape, timeline_rendered=timeline_rendered, equity_chart_rendered=equity_chart_rendered)
        if runtime_tables and _should_suppress_body_with_table(plan):
            body_text = ""
        if not content_shapes and body_text and runtime_tables:
            body_box = _add_body_box_near_tables(slide, prs, runtime_tables, header_bottom=header_bottom)
            if body_box is not None:
                content_shapes = [body_box]
                body_shape = body_box
        if not content_shapes and body_text and not runtime_tables:
            content_shapes = [_add_default_body_box(slide, prs, with_visual=bool(visual_shapes), header_bottom=header_bottom)]
            body_shape = content_shapes[0]
        if body_text and not runtime_tables and _needs_default_body_box(content_shapes, body_text):
            content_shapes = [_add_default_body_box(slide, prs, with_visual=bool(visual_shapes), header_bottom=header_bottom)]
            body_shape = content_shapes[0]
        written_shapes = []
        if content_shapes and body_text:
            written_shapes = _fill_content_shapes(
                content_shapes,
                body_text,
                preferred_size=BODY_MIN_FONT_SIZE,
                min_size=BODY_MIN_FONT_SIZE,
                font_name=BODY_FONT_NAME,
                max_size=BODY_MAX_FONT_SIZE,
            )

        keep_elements = {_shape_element(title_shape)}
        keep_elements.update(_shape_element(shape) for shape in written_shapes)
        keep_elements.update(_shape_element(shape) for shape in visual_shapes)
        if plan.layout.clear_template_examples:
            _cleanup_template_shapes(slide, prs, plan, keep_elements=keep_elements, header_bottom=header_bottom)

    prs.save(output_path)
    return output_path


def _body_text(
    plan: PagePlan,
    body_shape=None,
    timeline_rendered: bool = False,
    equity_chart_rendered: bool = False,
) -> str:
    if plan.slide_type == "cover" or (plan.slide_type == "section_divider" and not _page_has_generated_content(plan)):
        return ""
    if plan.slide_type == "timeline" and timeline_rendered:
        return ""
    if plan.slide_type == "equity_structure" and equity_chart_rendered:
        return ""
    if plan.slide_type == "equity_structure" and _has_inconsistent_shareholding(plan):
        return "资料中同时出现实际控制、控股股东和直接股东持股等不同口径，现有比例合计超过100%，暂不绘制股权结构图；应以最新股东名册中的直接股东及持股比例为准重新核对。"
    if plan.slots.extra_tables and not plan.slots.body.strip() and not plan.slots.bullets:
        return ""
    if plan.layout.max_ppt_body_chars <= 0:
        return ""
    if _is_major_restructuring_plan(plan):
        return _major_restructuring_body_text(plan)
    if _is_technology_content_plan(plan):
        return _technology_body_text(plan)
    capacity = _capacity_chars(body_shape, 13) if body_shape else 0
    if capacity >= 360 and plan.slots.body:
        parts = []
        if plan.slots.bullets:
            parts.extend(f"• {bullet}" for bullet in plan.slots.bullets[:3])
        max_chars = max(0, plan.layout.max_ppt_body_chars)
        if max_chars <= 0:
            return ""
        expanded_body = truncate_for_slide_body(plan.slots.body, min(max_chars, max(300, capacity - 80)))
        if expanded_body:
            parts.append(expanded_body)
        return _sanitize_ppt_body_text("\n".join(parts))
    if plan.slots.bullets:
        return _sanitize_ppt_body_text("\n".join(f"• {bullet}" for bullet in plan.slots.bullets))
    return _sanitize_ppt_body_text(plan.slots.body)


def _should_suppress_body_with_table(plan: PagePlan) -> bool:
    if plan.layout.allow_body_with_table:
        return False
    if plan.slide_type in {"timeline", "equity_structure"}:
        return True
    title_text = f"{plan.title} {plan.slots.title} {plan.template_requirement}"
    if any(word in title_text for word in ["预期与实现", "预期与现实", "核心进展", "增量变化", "重大资产重组", "资产重大重组"]):
        return False
    table_only_keywords = ["资产负债表", "利润表", "现金流量表", "财务报表", "股权结构表", "员工构成"]
    if any(keyword in title_text for keyword in table_only_keywords):
        return True
    if plan.slots.extra_tables and not plan.slots.body.strip() and not plan.slots.bullets:
        return True
    return False


def _format_section_divider(slide, prs: Presentation, plan: PagePlan) -> None:
    visible_shapes = [shape for shape in slide.shapes if _is_visible_text_shape(shape, prs)]
    title_shape = _title_shape(slide, visible_shapes)
    for shape in visible_shapes:
        if shape == title_shape:
            continue
        shape.text_frame.clear()
    if title_shape and plan.slots.title:
        _set_text_fit(title_shape, plan.slots.title, bold=True, preferred_size=24, min_size=16)


def _format_cover(slide, prs: Presentation, plan: PagePlan) -> None:
    visible_shapes = [shape for shape in slide.shapes if _is_visible_text_shape(shape, prs)]
    candidates = [
        shape
        for shape in visible_shapes
        if not _looks_like_footer(_shape_text(shape)) and not _is_tiny_label_shape(shape)
    ]
    if not candidates:
        title_box = slide.shapes.add_textbox(
            int(0.85 * EMU_PER_INCH),
            int(2.0 * EMU_PER_INCH),
            int(prs.slide_width - 1.7 * EMU_PER_INCH),
            int(0.8 * EMU_PER_INCH),
        )
        candidates = [title_box]

    title_shape = max(candidates, key=lambda shape: int(shape.width) * int(shape.height))
    title_text = plan.slots.title or plan.title
    if title_text:
        _set_text_fit(title_shape, title_text, bold=True, preferred_size=26, min_size=16, allow_truncate=False)

    subtitle_text = plan.slots.subtitle or _cover_subtitle_text(plan)
    subtitle_candidates = [shape for shape in candidates if shape != title_shape]
    if subtitle_text and subtitle_candidates:
        subtitle_shape = max(subtitle_candidates, key=lambda shape: int(shape.width) * int(shape.height))
        _set_text_fit(subtitle_shape, subtitle_text, bold=False, preferred_size=14, min_size=9)


def _cover_subtitle_text(plan: PagePlan) -> str:
    if plan.slots.bullets:
        return plan.slots.bullets[0]
    clean_body = re.sub(r"\s+", " ", plan.slots.body).strip()
    return clean_body[:80]


def _fill_content_shapes(
    shapes: list,
    text: str,
    preferred_size: int,
    min_size: int,
    font_name: str | None = None,
    max_size: int | None = None,
) -> list:
    clean = _sanitize_text(text)
    if not clean:
        return []
    parts = _split_text_for_shapes(clean, shapes, preferred_size)
    written = []
    for shape, part in zip(shapes, parts):
        if part:
            _set_text_fit(
                shape,
                part,
                bold=False,
                preferred_size=preferred_size,
                min_size=min_size,
                allow_truncate=False,
                font_name=font_name,
                max_size=max_size,
            )
            written.append(shape)
    for shape in shapes[len(parts) :]:
        if _looks_like_prompt(_shape_text(shape)) or _looks_like_template_instruction(_shape_text(shape)):
            _remove_shape(shape)
    return written


def _split_text_for_shapes(text: str, shapes: list, font_size: int) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    chunks: list[str] = []
    line_idx = 0
    for shape in shapes:
        capacity = int(_capacity_chars(shape, font_size) * 0.92)
        current: list[str] = []
        used = 0
        while line_idx < len(lines):
            line = lines[line_idx]
            projected = used + len(line) + (1 if current else 0)
            if current and projected > capacity:
                break
            if len(line) > capacity and not current:
                shortened = _fit_sentence_to_capacity(line, capacity)
                current.append(shortened)
                line_idx += 1
                break
            current.append(line)
            used = projected
            line_idx += 1
        if current:
            chunks.append("\n".join(current))
        if line_idx >= len(lines):
            break
    return chunks


def _fit_sentence_to_capacity(text: str, capacity: int) -> str:
    if len(text) <= capacity:
        return text
    sentences = re.split(r"(?<=[。；;])", text)
    kept = ""
    for sentence in sentences:
        if len(kept) + len(sentence) > capacity:
            break
        kept += sentence
    return kept.strip() or text[:capacity].rstrip()


def _table_as_text(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(str(cell) for cell in row[:5]) for row in rows[:8])


def _slide_has_template_table(plan: PagePlan) -> bool:
    return bool(plan.table_blueprints)


def _slide_has_runtime_table(slide) -> bool:
    return any(getattr(shape, "has_table", False) for shape in slide.shapes)


def _fill_timeline(slide, plan: PagePlan) -> bool:
    nodes = _timeline_nodes(plan)
    if not nodes:
        return False
    circles = _timeline_circle_shapes(slide)
    if not circles:
        return False
    _clear_existing_timeline(slide, circles)
    _draw_dynamic_timeline(slide, nodes, circles)
    return True


def _timeline_circle_shapes(slide) -> list:
    candidates = []
    for shape in slide.shapes:
        if not getattr(shape, "has_text_frame", False):
            continue
        text = _shape_text(shape)
        near_square = abs(int(shape.width) - int(shape.height)) < int(0.2 * EMU_PER_INCH)
        date_like = bool(re.search(r"(?:19|20)\d{2}[./年]?\d{0,2}", text))
        large_enough = shape.width > int(0.55 * EMU_PER_INCH) and shape.height > int(0.55 * EMU_PER_INCH)
        if near_square and large_enough and (date_like or len(text) <= 20):
            candidates.append(shape)
    return sorted(candidates, key=lambda shape: shape.left)


def _timeline_nodes(plan: PagePlan) -> list[tuple[str, str]]:
    rows = plan.slots.table_rows
    nodes = _timeline_nodes_from_table(rows)
    for table in plan.slots.extra_tables:
        if str(table.get("title", "")) in {"完整历史沿革表", "history_events"}:
            extra_nodes = _timeline_nodes_from_table(table.get("rows") or [])
            if extra_nodes:
                nodes = _dedupe_sort_timeline_nodes([*nodes, *extra_nodes])
                break
    if nodes:
        return _dedupe_sort_timeline_nodes(nodes)
    text = "\n".join([*plan.slots.bullets, plan.slots.body])
    matches = re.findall(r"((?:19|20)\d{2}(?:[./年]\d{1,2})?)[:：、，\s-]*(.{2,40})", text)
    return _dedupe_sort_timeline_nodes([(date.replace("年", "."), event.strip("。；;，,")) for date, event in matches[:10]])


def _timeline_nodes_from_table(rows: list[list[str]]) -> list[tuple[str, str]]:
    if not rows:
        return []
    first_labels = [_normalize_label(row[0]) if row else "" for row in rows]
    if "时间" in first_labels and "事项" in first_labels:
        time_row = rows[first_labels.index("时间")]
        event_row = rows[first_labels.index("事项")]
        nodes = []
        for idx in range(1, min(len(time_row), len(event_row))):
            date = str(time_row[idx]).strip()
            event = str(event_row[idx]).strip()
            if date and event and not _looks_like_prompt(date) and not _looks_like_prompt(event) and not _is_low_value_timeline_event(event):
                nodes.append((_short_date(date), event))
        if nodes:
            return _dedupe_sort_timeline_nodes(nodes)
    nodes = []
    for row in rows:
        if len(row) >= 2:
            date = str(row[0]).strip()
            event = str(row[1]).strip()
            if _is_low_value_timeline_event(event) and len(row) >= 4:
                fallback_event = str(row[3]).strip()
                if not _is_low_value_timeline_event(fallback_event):
                    event = fallback_event
            if re.search(r"(?:19|20)\d{2}", date) and event and not _looks_like_prompt(date) and not _is_low_value_timeline_event(event):
                nodes.append((_short_date(date), event))
    return _merge_timeline_nodes_by_date(nodes)


def _is_low_value_timeline_event(event: str) -> bool:
    compact = re.sub(r"\s+", "", str(event)).strip()
    if not compact:
        return True
    if compact.startswith("-"):
        return True
    return compact in {"成立日期", "设立日期", "注册日期"}


def _dedupe_sort_timeline_nodes(nodes: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged = _merge_timeline_nodes_by_date(nodes)
    return sorted(merged, key=lambda item: _timeline_node_sort_key(item[0]))


def _timeline_node_sort_key(date: str) -> tuple[int, int]:
    match = re.search(r"((?:19|20)\d{2})(?:[.年/-](\d{1,2}))?", str(date))
    if not match:
        return (9999, 99)
    return (int(match.group(1)), int(match.group(2) or 1))


def _merge_timeline_nodes_by_date(nodes: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: dict[str, list[str]] = {}
    order: list[str] = []
    for date, event in nodes:
        date = _short_date(date)
        event = re.sub(r"\s+", "", str(event)).strip("，,。；;")
        if not date or not event:
            continue
        if date not in merged:
            merged[date] = []
            order.append(date)
        key = re.sub(r"\W+", "", event)[:24]
        if key and all(re.sub(r"\W+", "", old)[:24] != key for old in merged[date]):
            merged[date].append(event)
    return [(date, "；".join(events[:3])) for date in order if (events := merged.get(date))]


def _short_date(text: str) -> str:
    normalized_match = re.search(r"((?:19|20)\d{2})(?:[.\u5e74/-]\s*(\d{1,2}))?", str(text))
    if normalized_match:
        year = normalized_match.group(1)
        month = normalized_match.group(2)
        return f"{year}.{int(month)}" if month else year
    match = re.search(r"((?:19|20)\d{2})[年./-]?\s*(\d{1,2})?", str(text))
    if not match:
        return str(text)[:12]
    year = match.group(1)
    month = match.group(2)
    return f"{year}.{int(month)}" if month else year


def _add_timeline_caption(slide, circle, event: str, max_bottom: int | None = None) -> None:
    if not event:
        return
    left = int(circle.left - circle.width * 0.62)
    top = int(circle.top + circle.height + 0.08 * EMU_PER_INCH)
    width = int(circle.width * 2.24)
    height = int(1.08 * EMU_PER_INCH)
    if max_bottom:
        height = max(int(0.72 * EMU_PER_INCH), min(height, int(max_bottom - top)))
    box = slide.shapes.add_textbox(left, top, width, height)
    _set_text_fit(
        box,
        event,
        bold=False,
        preferred_size=min(TIMELINE_CAPTION_MAX_FONT_SIZE, TIMELINE_CAPTION_MIN_FONT_SIZE),
        min_size=TIMELINE_CAPTION_MIN_FONT_SIZE,
        allow_truncate=False,
        font_name=TIMELINE_CAPTION_FONT_NAME,
        max_size=TIMELINE_CAPTION_MAX_FONT_SIZE,
    )


def _clear_existing_timeline(slide, circles: list) -> None:
    min_left = min(shape.left for shape in circles) - int(0.9 * EMU_PER_INCH)
    max_right = max(shape.left + shape.width for shape in circles) + int(0.9 * EMU_PER_INCH)
    min_top = min(shape.top for shape in circles) - int(0.65 * EMU_PER_INCH)
    max_bottom = max(shape.top + shape.height for shape in circles) + int(1.15 * EMU_PER_INCH)
    circle_elements = {_shape_element(shape) for shape in circles}
    for shape in list(slide.shapes):
        if not _shape_overlaps_region(shape, min_left, min_top, max_right, max_bottom):
            continue
        if _shape_element(shape) in circle_elements or _is_timeline_artifact(shape):
            _remove_shape(shape)
            continue
        if getattr(shape, "has_text_frame", False):
            text = _shape_text(shape)
            if re.search(r"(?:19|20|XXXX|XX)", text) or len(text) <= 50:
                _remove_shape(shape)


def _draw_dynamic_timeline(slide, nodes: list[tuple[str, str]], template_circles: list) -> None:
    nodes = _dedupe_sort_timeline_nodes(nodes)[:12]
    if not nodes:
        return
    rows = 1 if len(nodes) <= 6 else 2
    per_row = (len(nodes) + rows - 1) // rows
    left = min(shape.left for shape in template_circles) - int(0.55 * EMU_PER_INCH)
    right = max(shape.left + shape.width for shape in template_circles) + int(0.55 * EMU_PER_INCH)
    top = min(shape.top for shape in template_circles)
    circle_size = int(0.76 * EMU_PER_INCH) if per_row >= 6 else int(0.9 * EMU_PER_INCH)
    row_gap = int(1.75 * EMU_PER_INCH)

    for row_idx in range(rows):
        row_nodes = nodes[row_idx * per_row : (row_idx + 1) * per_row]
        if not row_nodes:
            continue
        y = top + row_idx * row_gap
        center_y = y + int(circle_size / 2)
        start_x = left
        end_x = right
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, start_x, center_y, end_x, center_y)
        try:
            line.line.color.rgb = RGBColor(55, 64, 78)
            line.line.width = Pt(1.2)
        except Exception:
            pass
        step = (end_x - start_x) / max(len(row_nodes) - 1, 1)
        for idx, (date, event) in enumerate(row_nodes):
            cx = int(start_x + step * idx)
            circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, cx - int(circle_size / 2), y, circle_size, circle_size)
            _style_timeline_circle(circle)
            _set_text_fit(circle, date, bold=False, preferred_size=11, min_size=8)
            max_bottom = top + (row_idx + 1) * row_gap - int(0.06 * EMU_PER_INCH) if row_idx < rows - 1 else None
            _add_timeline_caption(slide, circle, event, max_bottom=max_bottom)


def _style_timeline_circle(shape) -> None:
    try:
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor(31, 78, 121)
        shape.line.color.rgb = RGBColor(31, 78, 121)
    except Exception:
        pass


def _try_draw_equity_chart(slide, prs: Presentation, plan: PagePlan) -> bool:
    return False
    shareholders = _extract_shareholders(plan)
    if len(shareholders) < 2:
        return False

    company = _company_name_from_plan(plan)
    left = int(0.55 * EMU_PER_INCH)
    right = int(prs.slide_width - 0.55 * EMU_PER_INCH)
    top = int(1.45 * EMU_PER_INCH)
    box_w = int(1.7 * EMU_PER_INCH)
    box_h = int(0.46 * EMU_PER_INCH)
    row_gap = int(0.78 * EMU_PER_INCH)
    per_row = min(4, max(3, (len(shareholders) + 1) // 2))
    rows = (len(shareholders) + per_row - 1) // per_row
    bottom_y = top + rows * row_gap + int(0.35 * EMU_PER_INCH)

    company_w = int(2.1 * EMU_PER_INCH)
    company_h = int(0.5 * EMU_PER_INCH)
    company_x = int((prs.slide_width - company_w) / 2)
    company_box = _add_equity_box(slide, company, company_x, bottom_y, company_w, company_h, bold=True)

    for row_idx in range(rows):
        row_items = shareholders[row_idx * per_row : (row_idx + 1) * per_row]
        if not row_items:
            continue
        gap = (right - left - len(row_items) * box_w) / max(len(row_items) - 1, 1)
        if len(row_items) == 1:
            xs = [int((prs.slide_width - box_w) / 2)]
        else:
            xs = [int(left + idx * (box_w + gap)) for idx in range(len(row_items))]
        y = top + row_idx * row_gap
        for x, (name, percent) in zip(xs, row_items):
            holder = _add_equity_box(slide, name, x, y, box_w, box_h)
            _add_equity_text(slide, f"({percent})", x, y + box_h + int(0.03 * EMU_PER_INCH), box_w, int(0.22 * EMU_PER_INCH), size=8)
            _add_connector(slide, x + int(box_w / 2), y + box_h, company_x + int(company_w / 2), bottom_y)

    return True


def _extract_shareholders(plan: PagePlan) -> list[tuple[str, str]]:
    rows = _shareholders_from_table_rows(plan.slots.table_rows)
    if rows:
        return rows
    lines = plan.slots.bullets if plan.slots.bullets else [line for line in plan.slots.body.splitlines() if line.strip()]
    patterns = [
        r"([^，。；;\n]{2,40}?)(?:，|,)?持股(?:比例)?(?:约)?(?:为)?([0-9]+(?:\.[0-9]+)?%)",
    ]
    candidates: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for line in lines:
        for pattern in patterns:
            for name, percent in re.findall(pattern, line):
                clean = _clean_shareholder_name(name)
                if not clean or clean in seen:
                    continue
                seen.add(clean)
                candidates.append((clean, percent, line))
    candidates = _choose_consistent_shareholder_candidates(candidates)
    return [(name, percent) for name, percent, _ in candidates[:10]]


def _shareholders_from_table_rows(rows: list[list[str]]) -> list[tuple[str, str]]:
    if not rows:
        return []
    result: list[tuple[str, str]] = []
    for row in rows[1:]:
        if len(row) < 2:
            continue
        name = str(row[0]).strip()
        percent = str(row[1]).strip()
        if name and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%", percent):
            result.append((name, percent))
    total = sum(_percent_value(percent) for _, percent in result)
    return result if len(result) >= 2 and 95 <= total <= 105 else []


def _has_inconsistent_shareholding(plan: PagePlan) -> bool:
    if _shareholders_from_table_rows(plan.slots.table_rows):
        return False
    lines = plan.slots.bullets if plan.slots.bullets else [line for line in plan.slots.body.splitlines() if line.strip()]
    candidates: list[tuple[str, str, str]] = []
    for line in lines:
        for name, percent in re.findall(r"([^，。；;\n]{2,40}?)(?:，|,)?持股(?:比例)?(?:约)?(?:为)?([0-9]+(?:\.[0-9]+)?%)", line):
            clean = _clean_shareholder_name(name)
            if clean:
                candidates.append((clean, percent, line))
    return len(candidates) >= 2 and _shareholding_sum(candidates) > 105


def _choose_consistent_shareholder_candidates(candidates: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    if _shareholding_sum(candidates) <= 105:
        return candidates
    direct = [
        item
        for item in candidates
        if not any(word in item[2] for word in ["实际控制人", "控股股东", "控制人为", "控制权"])
    ]
    if direct and _shareholding_sum(direct) <= 105:
        return direct
    without_control = [
        item
        for item in candidates
        if not any(word in item[2] for word in ["实际控制人", "控制人为", "控制权"])
    ]
    if without_control and _shareholding_sum(without_control) <= 105:
        return without_control
    return sorted(candidates, key=lambda item: _percent_value(item[1]), reverse=True)[:8]


def _shareholding_sum(items: list[tuple[str, str, str]]) -> float:
    return sum(_percent_value(percent) for _, percent, _ in items)


def _percent_value(percent: str) -> float:
    try:
        return float(str(percent).strip().rstrip("%"))
    except ValueError:
        return 0.0


def _clean_shareholder_name(name: str) -> str:
    text = re.sub(r"^(实际控制人为|控股股东为|主要股东包括|此外|以及|和|、)", "", str(name).strip())
    text = re.sub(r".*?包括", "", text)
    text = re.sub(r".*?为", "", text)
    text = text.strip(" ，,。；;：:")
    if len(text) < 2 or text in {"持股比例", "其他重要股东有", "持股"}:
        return ""
    return truncate_for_slide_body(text, 24)


def _company_name_from_plan(plan: PagePlan) -> str:
    title = plan.slots.title or plan.title
    match = re.search(r"([\u4e00-\u9fffA-Za-z0-9（）()]{4,40}有限公司)", title + "\n" + plan.slots.body)
    return match.group(1) if match else "拟投资标的企业"


def _add_equity_box(slide, text: str, left: int, top: int, width: int, height: int, bold: bool = False):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    box.fill.background()
    box.line.color.rgb = RGBColor(31, 78, 121)
    box.line.width = Pt(1.1)
    _add_equity_text(box, text, 0, 0, width, height, size=10, bold=bold)
    return box


def _add_equity_text(slide_or_shape, text: str, left: int, top: int, width: int, height: int, size: int = 9, bold: bool = False):
    if hasattr(slide_or_shape, "text_frame"):
        shape = slide_or_shape
    else:
        shape = slide_or_shape.shapes.add_textbox(left, top, width, height)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.alignment = 2
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    return shape


def _add_connector(slide, x1: int, y1: int, x2: int, y2: int) -> None:
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    line.line.color.rgb = RGBColor(31, 78, 121)
    line.line.width = Pt(0.8)


def _add_extra_tables(slide, prs: Presentation, plan: PagePlan) -> None:
    tables = [table for table in plan.slots.extra_tables if table.get("rows")]
    if not tables:
        return

    slide_w = int(prs.slide_width)
    slide_h = int(prs.slide_height)
    left = int(0.55 * EMU_PER_INCH)
    top = int(1.55 * EMU_PER_INCH)
    width = slide_w - int(1.1 * EMU_PER_INCH)
    available_h = slide_h - top - int(0.45 * EMU_PER_INCH)
    gap = int(0.18 * EMU_PER_INCH)
    table_h = int((available_h - gap * (len(tables) - 1)) / len(tables))

    for idx, block in enumerate(tables[:2]):
        rows = _normalize_rows_for_ppt(block.get("rows") or [], max_rows=44, max_cols=6)
        if not rows:
            continue
        table_top = top + idx * (table_h + gap)
        _add_table_title(slide, str(block.get("title", "")), left, table_top - int(0.22 * EMU_PER_INCH), width)
        _add_table(slide, rows, left, table_top, width, table_h)


def _should_add_generated_table(plan: PagePlan) -> bool:
    if _slide_has_template_table(plan) or not plan.slots.table_rows:
        return False
    if not _should_allow_new_generated_table(plan):
        return False
    if plan.slide_type == "timeline":
        return False
    if len(plan.slots.table_rows) >= 3 and max((len(row) for row in plan.slots.table_rows), default=0) >= 2:
        return True
    return False


def _should_allow_new_generated_table(plan: PagePlan) -> bool:
    if plan.slide_type in {"equity_structure", "qualification", "patent_ip"}:
        return True
    text = f"{plan.title}\n{plan.template_requirement}"
    return plan.slide_type in {"risk_checklist"} or any(word in text for word in ["自查表", "核对表", "附表"])


def _add_generated_table(slide, prs: Presentation, plan: PagePlan) -> None:
    rows = _normalize_rows_for_ppt(plan.slots.table_rows, max_rows=44, max_cols=6)
    if not rows:
        return
    left = int(0.62 * EMU_PER_INCH)
    top = int(1.38 * EMU_PER_INCH)
    width = int(prs.slide_width - 1.24 * EMU_PER_INCH)
    height = int(prs.slide_height - top - 0.45 * EMU_PER_INCH)
    _add_table(slide, rows, left, top, width, height)


def _replace_template_tables_with_extra(slide, plan: PagePlan) -> bool:
    table_shapes = [shape for shape in list(slide.shapes) if getattr(shape, "has_table", False)]
    tables = [table for table in plan.slots.extra_tables if table.get("rows")]
    if not table_shapes or not tables:
        return False

    applied = False
    for idx, shape in enumerate(table_shapes):
        block = tables[min(idx, len(tables) - 1)]
        rows = _normalize_rows_for_ppt(block.get("rows") or [], max_rows=44, max_cols=6)
        if not rows:
            continue
        left, top, width, height = int(shape.left), int(shape.top), int(shape.width), int(shape.height)
        style = _table_cell_style(shape.table, 0, 0)
        _remove_shape(shape)
        _add_table(slide, rows, left, top, width, height, default_style=style)
        applied = True
    return applied


def _add_table_title(slide, title: str, left: int, top: int, width: int) -> None:
    if not title:
        return
    box = slide.shapes.add_textbox(left, top, width, int(0.2 * EMU_PER_INCH))
    frame = box.text_frame
    frame.clear()
    run = frame.paragraphs[0].add_run()
    run.text = title
    run.font.name = TABLE_FONT_NAME
    run.font.size = Pt(TABLE_MIN_FONT_SIZE)
    run.font.bold = True


def _add_table(slide, rows: list[list[str]], left: int, top: int, width: int, height: int, default_style: dict | None = None) -> None:
    row_count = len(rows)
    col_count = max(len(row) for row in rows)
    shape = slide.shapes.add_table(row_count, col_count, left, top, width, height)
    table = shape.table
    for r, row in enumerate(rows):
        for c in range(col_count):
            value = row[c] if c < len(row) else ""
            cell = table.cell(r, c)
            size = max(TABLE_MIN_FONT_SIZE, 4.8 if row_count > 30 else (5.6 if row_count > 22 else (6.2 if row_count > 16 else 7.5)))
            style = {**(default_style or {}), "name": TABLE_FONT_NAME, "size": Pt(size), "bold": r == 0}
            _set_cell_text(cell, value, style)


def _normalize_rows_for_ppt(rows: list[list[str]], max_rows: int, max_cols: int) -> list[list[str]]:
    normalized = []
    for row in rows[:max_rows]:
        values = []
        for cell in row[:max_cols]:
            text = str(cell).strip()
            if _is_undisclosed(text):
                text = ""
            values.append(text)
        if any(values):
            normalized.append(values)
    return normalized


def _fill_tables(slide, plan: PagePlan) -> None:
    table_shapes = [shape for shape in list(slide.shapes) if getattr(shape, "has_table", False)]
    if not table_shapes:
        return

    table_candidates = _table_candidates(plan)
    used_candidates: set[int] = set()
    for table_idx, shape in enumerate(table_shapes):
        blueprint = plan.table_blueprints[table_idx] if table_idx < len(plan.table_blueprints) else _read_table(shape)
        table_generated = _select_generated_table_for_blueprint(table_candidates, blueprint, used_candidates, allow_reuse=len(table_shapes) == 1)
        if table_generated:
            used_candidates.add(id(table_generated))
        table_generated = _generated_for_template_table(table_generated, blueprint)
        if _should_rebuild_table_shape(table_generated, shape, plan) and not _key_value_table_has_extra_labels(table_generated, blueprint):
            _rebuild_table_shape(slide, shape, table_generated)
            continue
        _fill_one_table(shape, blueprint, table_generated)


def _table_candidates(plan: PagePlan) -> list[list[list[str]]]:
    candidates: list[list[list[str]]] = []
    if plan.slots.table_rows:
        candidates.append(plan.slots.table_rows)
        candidates.extend(_split_mixed_key_value_and_tabular_rows(plan.slots.table_rows))
    for table in plan.slots.extra_tables:
        rows = table.get("rows") or []
        if rows:
            candidates.append(rows)
            candidates.extend(_split_mixed_key_value_and_tabular_rows(rows))
    if len(candidates) > 1 and plan.slots.extra_tables:
        combined = _combined_extra_table_rows(plan.slots.extra_tables)
        if combined:
            candidates.append(combined)
    return candidates


def _split_mixed_key_value_and_tabular_rows(rows: list[list[str]]) -> list[list[list[str]]]:
    split: list[list[list[str]]] = []
    if not rows:
        return split
    for idx, row in enumerate(rows):
        if _looks_like_table_header(row) and idx > 0:
            kv = rows[:idx]
            tabular = rows[idx:]
            if kv:
                split.append(kv)
            if len(tabular) >= 2:
                split.append(tabular)
            break
    return split


def _looks_like_table_header(row: list[str]) -> bool:
    labels = [_normalize_label(str(cell)) for cell in row if str(cell).strip()]
    if len(labels) < 2:
        return False
    header_words = {
        "持股员工姓名",
        "职务",
        "出资金额",
        "出资比例",
        "姓名",
        "金额",
        "比例",
        "资质名称",
        "荣誉名称",
        "取得日期",
        "获奖日期",
        "颁奖部门",
    }
    return sum(1 for label in labels if any(word in label or label in word for word in header_words)) >= 2


def _select_generated_table_for_blueprint(
    candidates: list[list[list[str]]],
    blueprint: list[list[str]],
    used_candidates: set[int],
    allow_reuse: bool = False,
) -> list[list[str]]:
    if not candidates:
        return []
    scored = []
    for rows in candidates:
        if not allow_reuse and id(rows) in used_candidates:
            continue
        score = _table_blueprint_match_score(rows, blueprint)
        scored.append((score, rows))
    if not scored:
        return []
    score, rows = max(scored, key=lambda item: item[0])
    if len(candidates) > 1 and score <= 0:
        return []
    return rows


def _table_blueprint_match_score(rows: list[list[str]], blueprint: list[list[str]]) -> int:
    if not rows:
        return -1
    generated_labels = _table_label_set(rows)
    blueprint_labels = _table_label_set(blueprint)
    score = len(generated_labels & blueprint_labels) * 10
    generated_text = _normalize_label(" ".join(" ".join(str(cell) for cell in row) for row in rows[:4]))
    blueprint_text = _normalize_label(" ".join(" ".join(str(cell) for cell in row) for row in blueprint[:4]))
    for label in generated_labels:
        if label and label in blueprint_text:
            score += 3
    for label in blueprint_labels:
        if label and label in generated_text:
            score += 3
    return score


def _table_label_set(rows: list[list[str]]) -> set[str]:
    labels: set[str] = set()
    if not rows:
        return labels
    for cell in rows[0]:
        label = _normalize_label(str(cell))
        if len(label) >= 2:
            labels.add(label)
    for row in rows:
        if row:
            label = _normalize_label(str(row[0]))
            if len(label) >= 2:
                labels.add(label)
    return labels


def _combined_extra_table_rows(tables: list[dict]) -> list[list[str]]:
    combined: list[list[str]] = []
    for block in tables:
        title = str(block.get("title", "")).strip()
        rows = block.get("rows") or []
        if not rows:
            continue
        if title:
            combined.append([title])
        combined.extend(rows)
    return combined


def _fill_one_table(shape, blueprint: list[list[str]], generated: list[list[str]]) -> None:
    table = shape.table
    row_count = len(table.rows)
    col_count = len(table.columns)
    if not generated:
        return
    if _should_direct_replace_table(generated, row_count, col_count) and not _key_value_table_has_extra_labels(generated, blueprint):
        _replace_table_cells(shape, generated)
        return

    filled_count = 0
    target_count = 0
    for r in range(row_count):
        for c in range(col_count):
            cell = table.cell(r, c)
            existing = cell.text.strip()
            if not _should_fill_cell(r, c, existing, row_count, col_count):
                continue
            target_count += 1
            value = _lookup_table_value(generated, blueprint, r, c)
            if not value or _is_undisclosed(value) or _same_table_label(value, existing):
                if _looks_like_prompt(existing):
                    _clear_cell_text(cell)
                continue
            style = _table_cell_style(table, r, c)
            _set_cell_text(cell, value, style)
            filled_count += 1

    if _should_replace_table(generated, row_count, col_count, filled_count, target_count) and not _key_value_table_has_extra_labels(generated, blueprint):
        _replace_table_cells(shape, generated)


def _generated_for_template_table(generated: list[list[str]], blueprint: list[list[str]]) -> list[list[str]]:
    if not generated or not blueprint:
        return generated
    aligned = _align_key_value_table_to_header(generated, blueprint)
    if aligned:
        return aligned
    blueprint_text = "\n".join(" ".join(str(cell) for cell in row) for row in blueprint)
    generated_map = {str(row[0]).strip(): row for row in generated[1:] if row}

    def row_value(label: str) -> str:
        row = generated_map.get(label)
        if not row:
            return ""
        return str(row[-1]).strip()

    total = row_value("\u5458\u5de5\u603b\u6570")
    rd = row_value("\u7814\u53d1\u4eba\u5458")
    departments = row_value("\u90e8\u95e8/\u5c97\u4f4d")
    education = row_value("\u5b66\u5386\u7ed3\u6784")

    if "\u90e8\u95e8/\u5c97\u4f4d" in blueprint_text:
        rows = [["\u90e8\u95e8/\u5c97\u4f4d", "\u539f\u4eba\u6570", "\u73b0\u4eba\u6570"]]
        if total:
            rows.append(["\u5458\u5de5\u603b\u6570", "", total])
        if rd:
            rows.append(["\u7814\u53d1\u4eba\u5458", "", rd])
        if departments:
            rows.append(["\u4e3b\u8981\u90e8\u95e8", "", departments])
        return rows if len(rows) > 1 else generated
    if "\u5b66\u5386" in blueprint_text:
        rows = [["\u5b66\u5386", "\u539f\u4eba\u6570", "\u73b0\u4eba\u6570"]]
        rows.append([education or "\u8d44\u6599\u672a\u62ab\u9732", "", "\u8d44\u6599\u672a\u62ab\u9732\u5177\u4f53\u4eba\u6570"])
        return rows
    if "\u5e74\u9f84\u6bb5" in blueprint_text:
        return [["\u5e74\u9f84\u6bb5", "\u539f\u4eba\u6570", "\u73b0\u4eba\u6570"], ["\u8d44\u6599\u672a\u62ab\u9732", "", "\u8d44\u6599\u672a\u62ab\u9732"]]
    return generated


def _align_key_value_table_to_header(generated: list[list[str]], blueprint: list[list[str]]) -> list[list[str]]:
    if not _is_key_value_table(generated):
        return []
    header = _best_header_row(blueprint)
    if len(header) < 2:
        return []
    kv_rows = [row for row in generated if len(row) >= 2 and str(row[0]).strip() and str(row[1]).strip()]
    if len(kv_rows) < 2:
        return []
    value_by_key = {_normalize_label(str(row[0])): str(row[1]).strip() for row in kv_rows}
    values: list[str] = []
    matched = 0
    for label in header:
        key = _normalize_label(str(label))
        value = value_by_key.get(key, "")
        if not value:
            value = _fuzzy_table_value(value_by_key, key)
        if value:
            matched += 1
        values.append(value)
    if matched < 2:
        return []
    return [header, values]


def _best_header_row(blueprint: list[list[str]]) -> list[str]:
    best: list[str] = []
    best_count = 0
    for row in blueprint:
        labels = [str(cell).strip() for cell in row if str(cell).strip()]
        count = sum(1 for label in labels if not _looks_like_prompt(label))
        if count > best_count:
            best = [str(cell).strip() for cell in row]
            best_count = count
    return best


def _fuzzy_table_value(value_by_key: dict[str, str], key: str) -> str:
    for source_key, value in value_by_key.items():
        if key and source_key and (key in source_key or source_key in key):
            return value
    return ""


def _key_value_table_has_extra_labels(generated: list[list[str]], blueprint: list[list[str]]) -> bool:
    if not _is_key_value_table(generated):
        return False
    kv_rows = [row for row in generated if len(row) >= 2 and str(row[0]).strip()]
    if len(kv_rows) < 3:
        return False
    generated_labels = {_normalize_label(str(row[0])) for row in kv_rows if len(_normalize_label(str(row[0]))) >= 2}
    blueprint_labels = _table_label_set(blueprint)
    if not generated_labels or not blueprint_labels:
        return False
    extra_labels = generated_labels - blueprint_labels
    return bool(extra_labels) and bool(generated_labels & blueprint_labels)


def _is_key_value_table(rows: list[list[str]]) -> bool:
    nonempty_rows = [[str(cell).strip() for cell in row if str(cell).strip()] for row in rows if any(str(cell).strip() for cell in row)]
    if len(nonempty_rows) < 2:
        return False
    return max((len(row) for row in nonempty_rows), default=0) <= 2


def _should_replace_table(generated: list[list[str]], row_count: int, col_count: int, filled_count: int, target_count: int) -> bool:
    generated_cells = sum(1 for row in generated for cell in row if str(cell).strip() and not _is_undisclosed(str(cell)))
    if generated_cells < 4:
        return False
    if filled_count == 0:
        return True
    fill_ratio = filled_count / max(target_count, 1)
    shape_capacity = row_count * col_count
    generated_fits = len(generated) <= row_count and max((len(row) for row in generated), default=0) <= col_count
    return generated_fits and fill_ratio < 0.35


def _should_direct_replace_table(generated: list[list[str]], row_count: int, col_count: int) -> bool:
    if len(generated) < 2:
        return False
    generated_cols = max((len(row) for row in generated), default=0)
    if generated_cols < 2:
        return False
    if generated_cols > col_count:
        return False
    generated_cells = sum(1 for row in generated for cell in row if str(cell).strip() and not _is_undisclosed(str(cell)))
    if generated_cells < 4:
        return False
    if len(generated) <= row_count:
        return True
    return generated_cols == col_count and row_count >= 3


def _should_rebuild_table_shape(generated: list[list[str]], shape, plan: PagePlan | None = None) -> bool:
    if not generated or not getattr(shape, "has_table", False):
        return False
    if not plan:
        return False
    row_count = len(shape.table.rows)
    col_count = len(shape.table.columns)
    generated_cols = max((len(row) for row in generated), default=0)
    generated_cells = sum(1 for row in generated for cell in row if str(cell).strip() and not _is_undisclosed(str(cell)))
    if generated_cells < 4:
        return False
    if generated_cols > max(col_count, 3):
        return False
    if len(generated) <= row_count:
        return False
    if plan.slide_type in {"qualification", "patent_ip"}:
        return True
    return generated_cols == col_count and len(generated) <= 18


def _rebuild_table_shape(slide, shape, generated: list[list[str]]) -> None:
    rows = _normalize_rows_for_ppt(generated, max_rows=44, max_cols=max((len(row) for row in generated), default=2))
    if not rows:
        return
    left, top, width, height = int(shape.left), int(shape.top), int(shape.width), int(shape.height)
    style = _table_cell_style(shape.table, 0, 0)
    _remove_shape(shape)
    _add_table(slide, rows, left, top, width, height, default_style=style)


def _replace_table_cells(shape, generated: list[list[str]]) -> None:
    table = shape.table
    row_count = len(table.rows)
    col_count = len(table.columns)
    default_style = _table_cell_style(table, 0, 0)
    for r in range(row_count):
        for c in range(col_count):
            value = _cell_at(generated, r, c)
            if _is_undisclosed(value):
                value = ""
            style = _table_cell_style(table, r, c) or default_style
            _set_cell_text(table.cell(r, c), value, style)


def _should_fill_cell(r: int, c: int, existing: str, row_count: int, col_count: int) -> bool:
    if r == 0 and existing and col_count > 1:
        return False
    if c == 0 and existing and row_count > 1:
        return False
    if not existing:
        return True
    return _looks_like_prompt(existing)


def _lookup_table_value(generated: list[list[str]], blueprint: list[list[str]], r: int, c: int) -> str:
    direct = _cell_at(generated, r, c)
    row_label = _cell_at(blueprint, r, 0)
    col_label = _cell_at(blueprint, 0, c)
    left_label = _nearest_left_label(blueprint, r, c)
    above_label = _nearest_above_label(blueprint, r, c)

    if row_label or col_label or left_label or above_label:
        matched = _match_by_headers(generated, row_label or left_label, col_label or above_label)
        if matched:
            return matched
    return direct


def _nearest_left_label(rows: list[list[str]], r: int, c: int) -> str:
    for cc in range(c - 1, -1, -1):
        value = _cell_at(rows, r, cc)
        if value:
            return value
    return ""


def _nearest_above_label(rows: list[list[str]], r: int, c: int) -> str:
    for rr in range(r - 1, -1, -1):
        value = _cell_at(rows, rr, c)
        if value:
            return value
    return ""


def _match_by_headers(generated: list[list[str]], row_label: str, col_label: str) -> str:
    row_idx = _find_matching_row(generated, row_label)
    col_idx = _find_matching_col(generated, col_label)
    if row_idx is not None and col_idx is not None:
        return _cell_at(generated, row_idx, col_idx)
    if row_idx is not None and len(generated[row_idx]) >= 2:
        return generated[row_idx][1].strip()
    if col_idx is not None and len(generated) >= 2:
        return _cell_at(generated, 1, col_idx)
    return ""


def _find_matching_row(rows: list[list[str]], label: str) -> int | None:
    needle = _normalize_label(label)
    if not needle:
        return None
    for idx, row in enumerate(rows):
        first = _normalize_label(row[0] if row else "")
        if first and (first in needle or needle in first):
            return idx
    return None


def _find_matching_col(rows: list[list[str]], label: str) -> int | None:
    needle = _normalize_label(label)
    if not needle or not rows:
        return None
    for idx, value in enumerate(rows[0]):
        header = _normalize_label(value)
        if header and (header in needle or needle in header):
            return idx
    return None


def _cell_at(rows: list[list[str]], r: int, c: int) -> str:
    if r < 0 or c < 0 or r >= len(rows) or c >= len(rows[r]):
        return ""
    return str(rows[r][c]).strip()


def _read_table(shape) -> list[list[str]]:
    return [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]


def _table_cell_style(table, r: int, c: int) -> dict:
    for rr, cc in ((r, c), (0, c), (r, 0), (0, 0)):
        if rr < len(table.rows) and cc < len(table.columns):
            style = _first_run_style(table.cell(rr, cc))
            if style:
                return style
    return {}


def _first_run_style(cell) -> dict:
    for paragraph in cell.text_frame.paragraphs:
        for run in paragraph.runs:
            if run.text.strip():
                font = run.font
                style = {
                    "name": font.name,
                    "size": font.size,
                    "bold": font.bold,
                    "italic": font.italic,
                    "underline": font.underline,
                }
                try:
                    if font.color and font.color.rgb:
                        style["rgb"] = copy(font.color.rgb)
                except Exception:
                    pass
                return style
    return {}


def _set_cell_text(cell, text: str, style: dict) -> None:
    frame = cell.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = _sanitize_text(text)
    run.font.name = TABLE_FONT_NAME
    size = style.get("size") or Pt(TABLE_MIN_FONT_SIZE)
    if getattr(size, "pt", TABLE_MIN_FONT_SIZE) < TABLE_MIN_FONT_SIZE:
        size = Pt(TABLE_MIN_FONT_SIZE)
    if getattr(size, "pt", TABLE_MAX_FONT_SIZE) > TABLE_MAX_FONT_SIZE:
        size = Pt(TABLE_MAX_FONT_SIZE)
    run.font.size = size
    for attr in ("bold", "italic", "underline"):
        if style.get(attr) is not None:
            setattr(run.font, attr, style[attr])
    if style.get("rgb"):
        try:
            run.font.color.rgb = style["rgb"]
        except Exception:
            pass


def _clear_cell_text(cell) -> None:
    cell.text_frame.clear()


def _looks_like_prompt(text: str) -> bool:
    compact = _normalize_label(text)
    prompt_words = [
        "请填写",
        "请填入",
        "待填写",
        "待补充",
        "根据资料",
        "按照资料",
        "示例",
        "xxxx",
        "xxx",
        "xx",
        "填入",
        "补充",
    ]
    return any(word.lower() in compact for word in prompt_words)


def _same_table_label(value: str, existing: str) -> bool:
    if not value or not existing:
        return False
    return _normalize_label(value) == _normalize_label(existing)


def _is_undisclosed(text: str) -> bool:
    compact = _normalize_label(text)
    return compact in {"资料未披露", "未披露", "无", "暂无", "不适用", "na", "n/a"}


def _normalize_label(text: str) -> str:
    return re.sub(r"[\s:：|/\\\-_.，,。；;（）()\[\]【】]+", "", str(text).strip().lower())


def _is_visible_text_shape(shape, prs: Presentation) -> bool:
    if not getattr(shape, "has_text_frame", False):
        return False
    if shape.width <= 0 or shape.height <= 0:
        return False
    if shape.left < 0 or shape.top < 0:
        return False
    if shape.left + shape.width > prs.slide_width or shape.top + shape.height > prs.slide_height:
        return False
    if shape.height < 0.18 * EMU_PER_INCH:
        return False
    return True


def _title_shape(slide, shapes):
    if slide.shapes.title and slide.shapes.title in shapes:
        return slide.shapes.title
    top_shapes = sorted(shapes, key=lambda shape: (shape.top, -shape.width * shape.height))
    for shape in top_shapes:
        if shape.top < 1.8 * EMU_PER_INCH:
            return shape
    return top_shapes[0] if top_shapes else None


def _body_shape(shapes, title_shape):
    candidates = []
    for shape in shapes:
        if shape == title_shape:
            continue
        existing_text = _shape_text(shape)
        if _looks_like_footer(existing_text):
            continue
        area = int(shape.width) * int(shape.height)
        if area > 0:
            candidates.append((area, shape))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _content_shapes(shapes, title_shape, prs: Presentation, avoid_shapes: list | None = None, header_bottom: int | None = None) -> list:
    avoid_shapes = avoid_shapes or []
    content_top = (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.12 * EMU_PER_INCH)
    candidates = []
    for shape in shapes:
        if shape == title_shape:
            continue
        if int(shape.top) < content_top:
            continue
        if avoid_shapes and _overlaps_any(shape, avoid_shapes, tolerance=0.0):
            continue
        existing_text = _shape_text(shape)
        if _looks_like_footer(existing_text):
            continue
        if _is_preserved_template_label(shape, prs):
            continue
        if _is_tiny_label_shape(shape):
            continue
        area = int(shape.width) * int(shape.height)
        if area > 0:
            candidates.append((shape.top, shape.left, -area, shape))
    return [shape for _, _, _, shape in sorted(candidates)]


def _add_default_body_box(slide, prs: Presentation, with_visual: bool = False, header_bottom: int | None = None):
    left = int(0.65 * EMU_PER_INCH)
    top = max(int(1.35 * EMU_PER_INCH), (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.35 * EMU_PER_INCH))
    width = int(prs.slide_width - 1.3 * EMU_PER_INCH)
    if with_visual:
        width = int(prs.slide_width * 0.54)
    height = int(prs.slide_height - top - 0.45 * EMU_PER_INCH)
    return slide.shapes.add_textbox(left, top, width, height)


def _add_body_box_near_tables(slide, prs: Presentation, table_shapes: list, header_bottom: int | None = None):
    if not table_shapes:
        return None
    margin = int(0.35 * EMU_PER_INCH)
    min_height = int(0.9 * EMU_PER_INCH)
    min_width = int(2.0 * EMU_PER_INCH)
    content_top = (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.18 * EMU_PER_INCH)
    table_left = min(int(shape.left) for shape in table_shapes)
    table_right = max(int(shape.left) + int(shape.width) for shape in table_shapes)
    first_table_top = min(int(shape.top) for shape in table_shapes)
    last_table_bottom = max(int(shape.top) + int(shape.height) for shape in table_shapes)
    slide_bottom = int(prs.slide_height) - margin
    left = int(0.65 * EMU_PER_INCH)
    width = int(prs.slide_width - 1.3 * EMU_PER_INCH)

    side_top = max(content_top, first_table_top)
    side_height = min(slide_bottom, last_table_bottom) - side_top
    right_left = table_right + int(0.18 * EMU_PER_INCH)
    right_width = int(prs.slide_width) - margin - right_left
    if right_width >= min_width and side_height >= min_height:
        return slide.shapes.add_textbox(right_left, side_top, right_width, side_height)

    left_width = table_left - margin - left
    if left_width >= min_width and side_height >= min_height:
        return slide.shapes.add_textbox(left, side_top, left_width, side_height)

    top_space = first_table_top - content_top - int(0.12 * EMU_PER_INCH)
    if top_space >= min_height:
        return slide.shapes.add_textbox(left, content_top, width, top_space)

    bottom_top = last_table_bottom + int(0.15 * EMU_PER_INCH)
    bottom_space = slide_bottom - bottom_top
    if bottom_space >= min_height:
        return slide.shapes.add_textbox(left, bottom_top, width, bottom_space)
    return None


def _needs_default_body_box(shapes: list, text: str) -> bool:
    if not shapes:
        return True
    best_capacity = max((_capacity_chars(shape, 15) for shape in shapes), default=0)
    return best_capacity < 260 and len(text) > best_capacity * 0.75


def _is_tiny_label_shape(shape) -> bool:
    width_in = shape.width / EMU_PER_INCH
    height_in = shape.height / EMU_PER_INCH
    return width_in < 1.0 or height_in < 0.25


def _set_text_fit(
    shape,
    text: str,
    bold: bool,
    preferred_size: int,
    min_size: int,
    allow_truncate: bool = True,
    font_name: str | None = None,
    max_size: int | None = None,
) -> None:
    clean = _sanitize_text(text)
    if max_size is not None:
        preferred_size = min(preferred_size, max_size)
        min_size = min(min_size, max_size)
    font_size = _fit_font_size(shape, clean, preferred_size, min_size)
    if max_size is not None:
        font_size = min(font_size, max_size)
    if allow_truncate:
        clean = _truncate_to_capacity(shape, clean, font_size)
    style = _first_text_shape_style(shape)

    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Pt(4)
    frame.margin_right = Pt(4)
    frame.margin_top = Pt(3)
    frame.margin_bottom = Pt(3)

    lines = clean.splitlines() or [clean]
    for idx, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        paragraph.text = ""
        paragraph.space_after = Pt(4)
        if line.strip().startswith("•"):
            paragraph.level = 0
        run = paragraph.add_run()
        run.text = line
        _apply_run_style(run, style, fallback_size=font_size)
        if font_name:
            run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold if idx == 0 else (style.get("bold") if style.get("bold") is not None else False)


def _fit_font_size(shape, text: str, preferred_size: int, min_size: int) -> int:
    if len(text) <= _capacity_chars(shape, preferred_size):
        return preferred_size
    for size in range(preferred_size - 1, min_size - 1, -1):
        if len(text) <= _capacity_chars(shape, size):
            return size
    return min_size


def _truncate_to_capacity(shape, text: str, font_size: int) -> str:
    capacity = _capacity_chars(shape, font_size)
    if len(text) <= capacity:
        return text
    return text[: max(0, capacity - 8)].rstrip() + "\n..."


def _capacity_chars(shape, font_size: int) -> int:
    width_in = max(0.1, shape.width / EMU_PER_INCH)
    height_in = max(0.1, shape.height / EMU_PER_INCH)
    chars_per_line = max(8, int(width_in * 72 / max(font_size * 0.95, 1)))
    lines = max(1, int(height_in * 72 / max(font_size * 1.35, 1)))
    return max(20, int(chars_per_line * lines * 0.9))


def truncate_for_slide_body(text: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", str(text).strip())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(0, max_chars - 1)].rstrip() + "…"


def _first_text_shape_style(shape) -> dict:
    if not getattr(shape, "has_text_frame", False):
        return {}
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            if run.text.strip():
                font = run.font
                style = {
                    "name": font.name,
                    "size": font.size,
                    "bold": font.bold,
                    "italic": font.italic,
                    "underline": font.underline,
                }
                try:
                    if font.color and font.color.rgb:
                        style["rgb"] = copy(font.color.rgb)
                except Exception:
                    pass
                return style
    return {}


def _apply_run_style(run, style: dict, fallback_size: int) -> None:
    if style.get("name"):
        run.font.name = style["name"]
    run.font.size = style.get("size") or Pt(fallback_size)
    for attr in ("bold", "italic", "underline"):
        if style.get(attr) is not None:
            setattr(run.font, attr, style[attr])
    if style.get("rgb"):
        try:
            run.font.color.rgb = style["rgb"]
        except Exception:
            pass


def _counts_as_occupied(shape, prs: Presentation) -> bool:
    if shape.width <= 0 or shape.height <= 0:
        return False
    if shape.left < 0 or shape.top < 0:
        return False
    if shape.left + shape.width > prs.slide_width or shape.top + shape.height > prs.slide_height:
        return False
    area = int(shape.width) * int(shape.height)
    slide_area = int(prs.slide_width) * int(prs.slide_height)
    if area > slide_area * 0.75:
        return False
    return bool(getattr(shape, "has_text_frame", False) or getattr(shape, "has_table", False) or getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE)


def _should_add_side_visual(plan: PagePlan, runtime_tables: list) -> bool:
    if plan.slide_type == "equity_structure" and plan.slots.image_path:
        return True
    if _max_plan_table_rows(plan) > 5 or _max_runtime_table_rows(runtime_tables) > 5:
        return False
    if plan.slide_type in {"cover", "section_divider", "timeline", "financial_table"}:
        return False
    if not plan.slots.image_path:
        return False
    if _is_technology_content_plan(plan) and any(word in plan.slots.image_path for word in ["组织", "架构", "部门", "organization"]):
        return False
    body_len = len(plan.slots.body.strip()) + sum(len(item) for item in plan.slots.bullets)
    return body_len >= 100


def _max_plan_table_rows(plan: PagePlan) -> int:
    counts = [len(plan.slots.table_rows)] if plan.slots.table_rows else []
    counts.extend(len(table.get("rows") or []) for table in plan.slots.extra_tables)
    return max(counts, default=0)


def _max_runtime_table_rows(runtime_tables: list) -> int:
    counts: list[int] = []
    for shape in runtime_tables:
        try:
            counts.append(len(shape.table.rows))
        except Exception:
            continue
    return max(counts, default=0)


def _is_technology_content_plan(plan: PagePlan) -> bool:
    text = f"{plan.title} {plan.slots.title} {plan.template_requirement} {' '.join(plan.template_texts)}"
    if any(word in text for word in ["核心进展与增量变化", "预期与实现情况对比", "预期与现实情况对比"]):
        return False
    return any(word in text for word in ["技术研发突破", "技术研发", "技术突破", "产品与技术", "核心技术", "研发能力", "产品技术"])


def _is_major_restructuring_plan(plan: PagePlan) -> bool:
    heading_text = re.sub(r"\s+", "", f"{plan.title}{plan.slots.title}{' '.join(plan.template_texts[:3])}")
    requirement_text = re.sub(r"\s+", "", plan.template_requirement)
    if any(word in heading_text for word in ["新增重大资产重组", "重大资产重组（如有）", "资产重大重组（如有）"]):
        return True
    return "新增重大资产重组" in requirement_text and not any(word in requirement_text for word in ["发展历程", "里程碑", "历史沿革"])


def _technology_body_text(plan: PagePlan) -> str:
    tech_terms = ["AMB", "陶瓷", "覆铜", "氮化铝", "氮化硅", "AlN", "SiN", "工艺", "专利", "量产", "技术", "研发", "产线", "材料"]
    body = plan.slots.body.strip()
    if body and any(word in body for word in tech_terms):
        return _sanitize_ppt_body_text(body)
    blocked = ["组织架构", "组织结构", "董事会", "监事", "总经理", "管理层", "部门", "岗位", "员工", "人员", "注册资本", "股东", "持股"]
    parts = [item for item in plan.slots.bullets if item.strip() and not any(word in item for word in blocked)]
    if not parts:
        return ""
    return _sanitize_ppt_body_text("\n".join(f"• {part}" if not part.startswith("•") else part for part in parts[:6]))


def _major_restructuring_body_text(plan: PagePlan) -> str:
    blocked = ["资产负债表", "利润表", "现金流量表", "营业收入", "净利润", "财务费用", "流动资产", "流动负债", "资产规模", "负债规模"]
    bullets = [item for item in plan.slots.bullets if item.strip() and not any(word in item for word in blocked)]
    if not bullets:
        bullets = [
            "资料包未检索到项目企业新增重大资产重组、合并或分立事项的明确披露。",
            "本页应围绕交易整体方案、重要步骤、交易前后主要业务变化及交易合规性展开；如资料未披露，应明确说明未见相关事项。",
            "本页不放置资产负债表、利润表等普通财务报表，避免将财务情况误写为重大资产重组内容。",
        ]
    elif len(bullets) == 1:
        bullets.extend(
            [
                "本页不放置资产负债表、利润表等普通财务报表，避免将财务情况误写为重大资产重组内容。",
                "如后续补充交易方案、交易步骤、交易前后业务变化和合规性分析资料，再据此补充本页正文。",
            ]
        )
    return _sanitize_ppt_body_text("\n".join(f"• {item}" if not item.startswith("•") else item for item in bullets[:5]))


def _add_topic_icon(slide, prs: Presentation, plan: PagePlan, header_bottom: int | None = None):
    box = _preferred_visual_region(prs, [], header_bottom=header_bottom) or _BoxShape(
        {
            "left": int(prs.slide_width * 0.64),
            "top": max(int(1.7 * EMU_PER_INCH), (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.35 * EMU_PER_INCH)),
            "width": int(prs.slide_width * 0.28),
            "height": int(3.6 * EMU_PER_INCH),
        }
    )
    left, top, width, height = int(box.left), int(box.top), int(box.width), int(box.height)
    frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    frame.fill.solid()
    frame.fill.fore_color.rgb = RGBColor(245, 248, 252)
    frame.line.color.rgb = RGBColor(203, 213, 225)
    frame.line.width = Pt(0.8)

    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        left,
        top,
        int(0.09 * EMU_PER_INCH),
        height,
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor(31, 78, 121)
    accent.line.fill.background()

    icon_size = min(int(width * 0.34), int(1.05 * EMU_PER_INCH))
    icon_left = left + int((width - icon_size) / 2)
    icon_top = top + int(height * 0.2)
    icon = slide.shapes.add_shape(_topic_icon_shape(plan), icon_left, icon_top, icon_size, icon_size)
    icon.fill.solid()
    icon.fill.fore_color.rgb = RGBColor(31, 78, 121)
    icon.line.color.rgb = RGBColor(31, 78, 121)

    label = slide.shapes.add_textbox(left + int(0.22 * EMU_PER_INCH), icon_top + icon_size + int(0.25 * EMU_PER_INCH), width - int(0.44 * EMU_PER_INCH), int(0.65 * EMU_PER_INCH))
    label.text_frame.clear()
    paragraph = label.text_frame.paragraphs[0]
    paragraph.text = _topic_icon_label(plan)
    for run in paragraph.runs:
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = RGBColor(31, 78, 121)
    return [frame, accent, icon, label]


def _topic_icon_shape(plan: PagePlan):
    text = f"{plan.title}\n{plan.template_requirement}\n{plan.slide_type}"
    if any(word in text for word in ["\u4ea7\u54c1", "\u6280\u672f", "\u7814\u53d1", "\u4e13\u5229"]):
        return MSO_SHAPE.HEXAGON
    if any(word in text for word in ["\u5e02\u573a", "\u7528\u6237", "\u5ba2\u6237", "\u884c\u4e1a"]):
        return MSO_SHAPE.CHART_PLUS
    if any(word in text for word in ["\u56e2\u961f", "\u5458\u5de5", "\u7ec4\u7ec7"]):
        return MSO_SHAPE.SMILEY_FACE
    if any(word in text for word in ["\u98ce\u9669", "\u6838\u5bf9", "\u6cd5\u52a1"]):
        return MSO_SHAPE.PENTAGON
    return MSO_SHAPE.OVAL


def _topic_icon_label(plan: PagePlan) -> str:
    text = f"{plan.title}\n{plan.template_requirement}\n{plan.slide_type}"
    if any(word in text for word in ["\u4ea7\u54c1", "\u6280\u672f", "\u7814\u53d1", "\u4e13\u5229"]):
        return "\u6280\u672f\u8981\u70b9"
    if any(word in text for word in ["\u5e02\u573a", "\u7528\u6237", "\u5ba2\u6237", "\u884c\u4e1a"]):
        return "\u5e02\u573a\u4fe1\u606f"
    if any(word in text for word in ["\u56e2\u961f", "\u5458\u5de5", "\u7ec4\u7ec7"]):
        return "\u7ec4\u7ec7\u80fd\u529b"
    if any(word in text for word in ["\u98ce\u9669", "\u6838\u5bf9", "\u6cd5\u52a1"]):
        return "\u6838\u5bf9\u8981\u70b9"
    return "\u6838\u5fc3\u4fe1\u606f"


def _overlaps_any(shape, others: list, tolerance: float = 0.05) -> bool:
    box = _shape_box(shape)
    area = max(1, int(box["width"]) * int(box["height"]))
    return any(_intersection_area(box, _shape_box(other)) / area > tolerance for other in others)


def _shape_box(shape) -> dict:
    return {"left": int(shape.left), "top": int(shape.top), "width": int(shape.width), "height": int(shape.height)}


def _intersection_area(a: dict, b: dict) -> int:
    left = max(a["left"], b["left"])
    top = max(a["top"], b["top"])
    right = min(a["left"] + a["width"], b["left"] + b["width"])
    bottom = min(a["top"] + a["height"], b["top"] + b["height"])
    if right <= left or bottom <= top:
        return 0
    return int((right - left) * (bottom - top))


def _try_add_image(slide, prs: Presentation, extracted_dir: Path, plan: PagePlan, reserved_shapes: list, header_bottom: int | None = None):
    image_path = _resolve_image(extracted_dir, plan.slots.image_path)
    if not image_path:
        return None
    placement = _visual_placement(plan)
    target = (
        _preferred_visual_region(prs, reserved_shapes, header_bottom=header_bottom, placement=placement)
        or _image_target_shape(slide, prs, reserved_shapes, header_bottom=header_bottom)
        or _largest_blank_region(slide, prs, reserved_shapes, header_bottom=header_bottom)
    )
    if not target:
        return None
    try:
        left, top, width, height = _fit_image_box(image_path, target)
        return slide.shapes.add_picture(str(image_path), left, top, width=width, height=height)
    except Exception:
        return None


def _image_target_shape(slide, prs: Presentation, reserved_shapes: list, header_bottom: int | None = None):
    candidates = []
    content_top = (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.12 * EMU_PER_INCH)
    for shape in slide.shapes:
        if getattr(shape, "has_text_frame", False) or getattr(shape, "has_table", False):
            continue
        if shape.width <= 0 or shape.height <= 0:
            continue
        if shape.left < 0 or shape.top < 0:
            continue
        if int(shape.top) < content_top:
            continue
        if shape.left + shape.width > prs.slide_width or shape.top + shape.height > prs.slide_height:
            continue
        if int(shape.width) * int(shape.height) < int(0.55 * EMU_PER_INCH) * int(0.45 * EMU_PER_INCH):
            continue
        if _overlaps_any(shape, reserved_shapes, tolerance=0.15):
            continue
        if getattr(shape, "shape_type", None) in {MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.PLACEHOLDER, MSO_SHAPE_TYPE.AUTO_SHAPE}:
            candidates.append(shape)
    return max(candidates, key=lambda shape: int(shape.width) * int(shape.height), default=None)


def _largest_blank_region(slide, prs: Presentation, reserved_shapes: list, header_bottom: int | None = None):
    occupied = [shape for shape in slide.shapes if _counts_as_occupied(shape, prs)]
    regions = _candidate_regions(prs, header_bottom=header_bottom)
    scored = []
    for box in regions:
        overlap = sum(_intersection_area(box, _shape_box(shape)) for shape in occupied)
        area = int(box["width"]) * int(box["height"])
        if area <= 0:
            continue
        free_ratio = 1 - overlap / area
        if free_ratio >= 0.72:
            scored.append((area * free_ratio, box))
    return _BoxShape(max(scored, key=lambda item: item[0])[1]) if scored else None


def _candidate_regions(prs: Presentation, header_bottom: int | None = None) -> list[dict]:
    margin_x = int(0.45 * EMU_PER_INCH)
    top = max(int(1.35 * EMU_PER_INCH), (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.28 * EMU_PER_INCH))
    bottom_margin = int(0.35 * EMU_PER_INCH)
    usable_w = int(prs.slide_width) - margin_x * 2
    usable_h = int(prs.slide_height) - top - bottom_margin
    half_w = int(usable_w / 2) - int(0.12 * EMU_PER_INCH)
    return [
        {"left": margin_x + half_w + int(0.25 * EMU_PER_INCH), "top": top, "width": half_w, "height": usable_h},
        {"left": margin_x, "top": top, "width": half_w, "height": usable_h},
        {"left": margin_x, "top": top + int(usable_h * 0.55), "width": usable_w, "height": int(usable_h * 0.42)},
    ]


def _preferred_visual_region(prs: Presentation, reserved_shapes: list, header_bottom: int | None = None, placement: str = "right"):
    top = max(int(1.58 * EMU_PER_INCH), (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.32 * EMU_PER_INCH))
    if placement == "left":
        box = {
            "left": int(prs.slide_width * 0.07),
            "top": top,
            "width": int(prs.slide_width * 0.31),
            "height": int(prs.slide_height - top - 0.45 * EMU_PER_INCH),
        }
    elif placement == "bottom":
        box = {
            "left": int(prs.slide_width * 0.10),
            "top": int(prs.slide_height * 0.62),
            "width": int(prs.slide_width * 0.80),
            "height": int(prs.slide_height * 0.28),
        }
    elif placement == "full":
        box = {
            "left": int(prs.slide_width * 0.08),
            "top": top,
            "width": int(prs.slide_width * 0.84),
            "height": int(prs.slide_height - top - 0.45 * EMU_PER_INCH),
        }
    else:
        box = {
            "left": int(prs.slide_width * 0.62),
            "top": top,
            "width": int(prs.slide_width * 0.31),
            "height": int(prs.slide_height - top - 0.45 * EMU_PER_INCH),
        }
    if not reserved_shapes:
        return _BoxShape(box)
    overlap = sum(_intersection_area(box, _shape_box(shape)) for shape in reserved_shapes)
    area = max(1, int(box["width"]) * int(box["height"]))
    return _BoxShape(box) if overlap / area < 0.12 else None


def _visual_placement(plan: PagePlan) -> str:
    match = re.search(r"placement=(left|right|bottom|full)", str(plan.slots.image_caption), flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return "right"


class _BoxShape:
    def __init__(self, box: dict):
        self.left = box["left"]
        self.top = box["top"]
        self.width = box["width"]
        self.height = box["height"]


def _fit_image_box(image_path: Path, target) -> tuple[int, int, int, int]:
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            image_w, image_h = img.size
        if image_w <= 0 or image_h <= 0:
            raise ValueError
        scale = min(target.width / image_w, target.height / image_h)
        width = int(image_w * scale)
        height = int(image_h * scale)
        left = int(target.left + (target.width - width) / 2)
        top = int(target.top + (target.height - height) / 2)
        return left, top, width, height
    except Exception:
        return int(target.left), int(target.top), int(target.width), int(target.height)


def _resolve_image(extracted_dir: Path, image_path: str) -> Path | None:
    pdf_image = _resolve_pdf_page_image(extracted_dir, image_path)
    if pdf_image:
        return pdf_image
    wanted = image_path.replace("\\", "/").split("/")[-1].lower()
    if not wanted:
        return None
    for path in extracted_dir.rglob("*"):
        if path.is_file() and path.name.lower() == wanted and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            return path
    return None


def _resolve_pdf_page_image(extracted_dir: Path, image_path: str) -> Path | None:
    if ".pdf" not in image_path.lower():
        return None
    match = re.search(r"(.+?\.pdf)(?:#|$)", image_path, flags=re.IGNORECASE)
    if not match:
        return None
    pdf_ref = match.group(1).replace("\\", "/")
    page_match = re.search(r"第\s*(\d+)\s*页", image_path)
    page_number = int(page_match.group(1)) if page_match else 1
    pdf_name = Path(pdf_ref).name.lower()
    pdf_path = None
    for path in extracted_dir.rglob("*.pdf"):
        normalized = str(path.relative_to(extracted_dir)).replace("\\", "/").lower()
        if normalized == pdf_ref.lower() or path.name.lower() == pdf_name:
            pdf_path = path
            break
    if not pdf_path:
        return None
    out_dir = extracted_dir / "_generated_visuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{pdf_path.stem}_page_{page_number}.png"
    if output.exists():
        return output
    try:
        import fitz

        with fitz.open(pdf_path) as doc:
            page_index = max(0, min(page_number - 1, len(doc) - 1))
            pix = doc[page_index].get_pixmap(matrix=fitz.Matrix(1.7, 1.7), alpha=False)
            pix.save(output)
        return output
    except Exception:
        return None


def _shape_text(shape) -> str:
    if not getattr(shape, "has_text_frame", False):
        return ""
    return "\n".join(paragraph.text for paragraph in shape.text_frame.paragraphs).strip()


def _shape_element(shape):
    return getattr(shape, "_element", None) if shape is not None else None


def _remove_shape(shape) -> None:
    element = _shape_element(shape)
    if element is None:
        return
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def _shape_overlaps_region(shape, left: int, top: int, right: int, bottom: int) -> bool:
    shape_left = int(shape.left)
    shape_top = int(shape.top)
    shape_right = shape_left + int(shape.width)
    shape_bottom = shape_top + int(shape.height)
    return shape_right > left and shape_left < right and shape_bottom > top and shape_top < bottom


def _is_timeline_artifact(shape) -> bool:
    if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
        return True
    if getattr(shape, "has_table", False):
        return False
    if not getattr(shape, "has_text_frame", False):
        return True
    return not _shape_text(shape).strip()


def _looks_like_footer(text: str) -> bool:
    compact = text.strip()
    return bool(re.search(r"注[:：]|团队[:：]|xxxx年|xx月|资料来源|confidential", compact, flags=re.IGNORECASE))


def _sanitize_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", str(text).strip())


def _sanitize_ppt_body_text(text: str) -> str:
    lines: list[str] = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        compact = re.sub(r"\s+", "", line)
        if _looks_like_source_note(compact):
            continue
        line = re.sub(r"^(•\s*)?(?:根据)?(?:资料包|资料|候选资料|来源依据|依据|原始资料)(?:中)?(?:显示|表明|披露|可见|提到|记载)?[，,:：；;\s]*", r"\1", line)
        line = re.sub(r"(?:，|；|。)?(?:该信息)?(?:来自|来源于|取自)[^。；;\n]{2,60}(?:。|；|;)?$", "", line).strip()
        if line:
            lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def _looks_like_source_note(compact: str) -> bool:
    if not compact:
        return True
    source_markers = [
        "来源依据",
        "资料依据",
        "来源：",
        "来源:",
        "依据：",
        "依据:",
        "资料来源",
        "候选资料",
        "原始资料",
        "来自",
    ]
    if any(marker in compact for marker in source_markers) and len(compact) <= 90:
        return True
    if compact.startswith(("来源", "依据", "资料来源", "数据来源")):
        return True
    return False


def _cleanup_template_shapes(slide, prs: Presentation, plan: PagePlan, keep_elements: set, header_bottom: int | None = None) -> None:
    header_bottom = header_bottom or _header_bottom_emu(slide, prs)
    runtime_tables = [shape for shape in slide.shapes if getattr(shape, "has_table", False)]
    has_table_content = bool(plan.slots.table_rows or plan.slots.extra_tables)
    for shape in list(slide.shapes):
        if _shape_element(shape) in keep_elements:
            continue
        if _is_protected_header_shape(shape, prs, header_bottom):
            continue
        if getattr(shape, "has_table", False):
            if not has_table_content and _is_content_region_shape(shape, prs, header_bottom=header_bottom):
                _remove_shape(shape)
                continue
            # Keep table structures. Only clear explicit placeholders/instructions
            # inside cells; generated table replacement is handled earlier.
            for row in shape.table.rows:
                for cell in row.cells:
                    if (
                        _looks_like_prompt(cell.text)
                        or _looks_like_template_instruction(cell.text)
                    ):
                        _clear_cell_text(cell)
            continue
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
            if _is_removable_template_picture(shape, prs, plan, header_bottom=header_bottom):
                _remove_shape(shape)
            continue
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.CHART:
            if _is_content_region_shape(shape, prs, header_bottom=header_bottom):
                _remove_shape(shape)
            continue
        if _is_removable_body_artifact(shape, prs, plan, header_bottom=header_bottom):
            _remove_shape(shape)
            continue
        if _is_removable_empty_artifact(shape, prs, plan, header_bottom=header_bottom):
            _remove_shape(shape)
            continue
        if not getattr(shape, "has_text_frame", False):
            continue
        text = _shape_text(shape)
        if _looks_like_prompt(text) or _looks_like_template_instruction(text):
            _remove_shape(shape)
            continue
        if runtime_tables and _overlaps_any(shape, runtime_tables, tolerance=0.04) and not _is_preserved_template_label(shape, prs):
            _remove_shape(shape)
            continue
        if _is_stale_content_text_shape(shape, prs, header_bottom):
            _remove_shape(shape)
            continue
        if _looks_like_removable_template_body(shape, prs):
            _remove_shape(shape)


def _is_preserved_template_label(shape, prs: Presentation) -> bool:
    text = _shape_text(shape)
    if not text or _looks_like_footer(text):
        return True
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= 34 and shape.top < int(1.15 * EMU_PER_INCH):
        return True
    if len(compact) <= 24 and shape.left < int(1.2 * EMU_PER_INCH) and shape.top < int(1.8 * EMU_PER_INCH):
        return True
    if shape.width >= prs.slide_width * 0.55 and shape.top < int(1.35 * EMU_PER_INCH) and len(compact) <= 42:
        return True
    return False


def _looks_like_removable_template_body(shape, prs: Presentation) -> bool:
    text = _shape_text(shape)
    if not text.strip():
        return False
    if _is_preserved_template_label(shape, prs):
        return False
    if _is_tiny_label_shape(shape):
        return False
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 8:
        return False
    area = int(shape.width) * int(shape.height)
    slide_area = int(prs.slide_width) * int(prs.slide_height)
    sentence_like = bool(re.search(r"[。；;，,：:]", compact)) or "\n" in text or len(compact) >= 18
    return sentence_like and area >= slide_area * 0.008


def _is_stale_content_text_shape(shape, prs: Presentation, header_bottom: int) -> bool:
    if not getattr(shape, "has_text_frame", False):
        return False
    if _is_preserved_template_label(shape, prs):
        return False
    text = _shape_text(shape)
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False
    if not _is_content_region_shape(shape, prs, header_bottom=header_bottom):
        return False
    return len(compact) >= 2


def _is_removable_template_picture(shape, prs: Presentation, plan: PagePlan, header_bottom: int | None = None) -> bool:
    if _looks_like_logo_or_footer_picture(shape, prs):
        return False
    if _looks_like_background_picture(shape, prs):
        return False
    if _looks_like_decorative_picture(shape, prs) and not _is_content_region_picture(shape, prs, header_bottom=header_bottom):
        return False
    return _is_content_region_picture(shape, prs, header_bottom=header_bottom)


def _is_removable_body_artifact(shape, prs: Presentation, plan: PagePlan, header_bottom: int | None = None) -> bool:
    if plan.slide_type == "timeline":
        return False
    if not _page_has_generated_content(plan):
        return False
    if getattr(shape, "has_table", False):
        return False
    if getattr(shape, "has_text_frame", False) and _shape_text(shape).strip():
        return False
    if not _is_content_region_shape(shape, prs, header_bottom=header_bottom):
        return False
    if _looks_like_header_line(shape, prs):
        return False
    return True


def _header_bottom_emu(slide, prs: Presentation) -> int:
    candidates: list[int] = []
    for shape in slide.shapes:
        if _looks_like_header_line(shape, prs):
            candidates.append(int(shape.top + shape.height))
    if candidates:
        return max(candidates)
    return int(1.05 * EMU_PER_INCH)


def _is_protected_header_shape(shape, prs: Presentation, header_bottom: int) -> bool:
    if _looks_like_header_line(shape, prs):
        return True
    bottom = int(shape.top + shape.height)
    return bottom <= header_bottom + int(0.04 * EMU_PER_INCH)


def _is_removable_empty_artifact(shape, prs: Presentation, plan: PagePlan, header_bottom: int | None = None) -> bool:
    if plan.slide_type == "timeline":
        return False
    if getattr(shape, "has_table", False):
        return False
    if getattr(shape, "has_text_frame", False) and _shape_text(shape).strip():
        return False
    shape_type = getattr(shape, "shape_type", None)
    if shape_type not in {MSO_SHAPE_TYPE.AUTO_SHAPE, MSO_SHAPE_TYPE.FREEFORM, MSO_SHAPE_TYPE.LINE, MSO_SHAPE_TYPE.PLACEHOLDER}:
        return False
    if not _is_content_region_shape(shape, prs, header_bottom=header_bottom):
        return False
    if _looks_like_header_line(shape, prs):
        return False
    return True


def _looks_like_header_line(shape, prs: Presentation) -> bool:
    top = int(shape.top)
    height = max(1, int(shape.height))
    width = max(1, int(shape.width))
    if top > int(1.25 * EMU_PER_INCH):
        return False
    if width >= int(prs.slide_width * 0.60) and height <= int(0.14 * EMU_PER_INCH):
        return True
    return False


def _page_has_generated_content(plan: PagePlan) -> bool:
    return bool(
        plan.slots.bullets
        or plan.slots.body.strip()
        or plan.slots.table_rows
        or plan.slots.extra_tables
        or plan.slots.image_path
    )


def _looks_like_logo_or_footer_picture(shape, prs: Presentation) -> bool:
    area = int(shape.width) * int(shape.height)
    slide_area = int(prs.slide_width) * int(prs.slide_height)
    if area > slide_area * 0.035:
        return False
    near_top = shape.top < int(0.7 * EMU_PER_INCH)
    near_bottom = shape.top + shape.height > prs.slide_height - int(0.65 * EMU_PER_INCH)
    near_side = shape.left < int(0.9 * EMU_PER_INCH) or shape.left + shape.width > prs.slide_width - int(0.9 * EMU_PER_INCH)
    return near_top or near_bottom or (near_side and (near_top or near_bottom))


def _looks_like_background_picture(shape, prs: Presentation) -> bool:
    area = int(shape.width) * int(shape.height)
    slide_area = int(prs.slide_width) * int(prs.slide_height)
    covers_slide = area >= slide_area * 0.55
    starts_near_origin = shape.left <= int(0.15 * EMU_PER_INCH) and shape.top <= int(0.15 * EMU_PER_INCH)
    return covers_slide and starts_near_origin


def _looks_like_decorative_picture(shape, prs: Presentation) -> bool:
    width = max(1, int(shape.width))
    height = max(1, int(shape.height))
    very_thin = min(width, height) / max(width, height) < 0.08
    return very_thin


def _is_content_region_picture(shape, prs: Presentation, header_bottom: int | None = None) -> bool:
    content_top = (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.04 * EMU_PER_INCH)
    content_bottom = int(prs.slide_height - 0.75 * EMU_PER_INCH)
    center_y = int(shape.top + shape.height / 2)
    return content_top <= center_y <= content_bottom


def _is_content_region_shape(shape, prs: Presentation, header_bottom: int | None = None) -> bool:
    content_top = (header_bottom or int(1.05 * EMU_PER_INCH)) + int(0.04 * EMU_PER_INCH)
    content_bottom = int(prs.slide_height - 0.75 * EMU_PER_INCH)
    center_y = int(shape.top + shape.height / 2)
    return content_top <= center_y <= content_bottom


def _looks_like_template_instruction(text: str) -> bool:
    compact = str(text).strip()
    if not compact:
        return False
    instruction_words = [
        "简要说明",
        "总结说明",
        "列示",
        "披露",
        "包括但不限于",
        "如无请删除",
        "请补充说明",
        "注意：",
        "注：若",
        "注：",
        "参考《",
        "访谈对象应",
        "应列明",
        "结论：",
    ]
    return len(compact) >= 18 and any(word in compact for word in instruction_words)
