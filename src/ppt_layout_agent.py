from __future__ import annotations

from copy import deepcopy

from src.models import ContentPlan, PagePlan


class PptLayoutRuleAgent:
    """Deterministic PPT layout planner.

    It annotates each page with layout constraints before the PPT writer touches
    the template. The goal is to avoid text/table collisions without spending
    additional model tokens.
    """

    def prepare(self, content_plan: ContentPlan) -> ContentPlan:
        planned = deepcopy(content_plan)
        for slide in planned.slides:
            self._prepare_slide(slide)
        return planned

    def _prepare_slide(self, slide: PagePlan) -> None:
        layout = slide.layout
        if layout.preserve_template:
            layout.clear_template_examples = False
            layout.ppt_strategy = "preserve_template"
            return
        layout.clear_template_examples = True
        layout.preserve_header_above_line = True
        layout.editable_region = "below_header_line"

        if slide.slide_type == "cover" or (slide.slide_type == "section_divider" and not self._has_generated_content(slide)):
            layout.ppt_strategy = "title_only"
            layout.allow_body_with_table = False
            layout.max_ppt_body_chars = 0
            slide.slots.bullets = []
            slide.slots.body = ""
            slide.slots.table_rows = []
            slide.slots.extra_tables = []
            return

        has_template_table = bool(slide.table_blueprints)
        has_generated_table = bool(slide.slots.table_rows or slide.slots.extra_tables)
        if has_template_table and not has_generated_table:
            blueprints = [self._reviewable_blueprint(rows) for rows in slide.table_blueprints if rows]
            if blueprints:
                slide.slots.table_rows = blueprints[0]
                slide.slots.extra_tables = [
                    {"title": f"模板表格 {idx + 2}", "rows": rows}
                    for idx, rows in enumerate(blueprints[1:])
                ]
                has_generated_table = True
        row_count = self._largest_table_rows(slide)

        if slide.slide_type in {"financial_table", "equity_structure", "timeline", "patent_ip"}:
            layout.table_priority = has_generated_table or has_template_table
            layout.ppt_strategy = "visual_or_table_priority" if layout.table_priority else "content"
            layout.max_ppt_body_chars = 0 if layout.table_priority else 260
            layout.allow_body_with_table = False if layout.table_priority else True
            return

        if has_template_table and has_generated_table:
            layout.table_priority = True
            layout.ppt_strategy = "template_table_fill"
            layout.allow_body_with_table = row_count <= 5
            layout.max_ppt_body_chars = 180 if layout.allow_body_with_table else 0
            return

        if has_generated_table:
            layout.table_priority = row_count >= 6
            layout.ppt_strategy = "generated_table"
            layout.allow_body_with_table = row_count <= 5
            layout.max_ppt_body_chars = 220 if layout.allow_body_with_table else 0
            return

        layout.ppt_strategy = "content"
        layout.allow_body_with_table = True
        layout.max_ppt_body_chars = 420

    def _has_generated_content(self, slide: PagePlan) -> bool:
        return bool(
            slide.slots.body.strip()
            or slide.slots.bullets
            or slide.slots.table_rows
            or slide.slots.extra_tables
            or slide.slots.image_path
        )

    def _largest_table_rows(self, slide: PagePlan) -> int:
        counts = [len(slide.slots.table_rows)] if slide.slots.table_rows else []
        for table in slide.slots.extra_tables:
            rows = table.get("rows") or table.get("table_rows") or []
            counts.append(len(rows))
        return max(counts, default=0)

    def _reviewable_blueprint(self, rows: list[list[str]]) -> list[list[str]]:
        copied = [[str(cell).strip() for cell in row] for row in rows]
        if not copied:
            return copied
        for row_idx, row in enumerate(copied):
            for col_idx, value in enumerate(row):
                if value or row_idx == 0 or col_idx < 2:
                    continue
                row[col_idx] = "待补充"
        return copied
