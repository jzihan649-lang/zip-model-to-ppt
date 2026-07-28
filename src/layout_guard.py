from __future__ import annotations

import copy

from src.models import ContentPlan, PagePlan


class LayoutGuard:
    """Validate AI layout decisions before the PPT writer executes them."""

    def validate(self, layout_plan: dict, content_plan: ContentPlan) -> dict:
        guarded = copy.deepcopy(layout_plan or {})
        raw_slides = guarded.get("slides") or []
        by_number = {page.slide_number: page for page in content_plan.slides}
        slides = []
        for raw in raw_slides:
            slide_number = int(raw.get("slide_number", 0) or 0)
            page = by_number.get(slide_number)
            if not page:
                continue
            slides.append(self._guard_slide(page, raw))
        guarded["slides"] = slides
        guarded["guard"] = {
            "editable_region": "below_header_line",
            "preserve_header_above_line": True,
            "writer_enforces_bounds": True,
        }
        return guarded

    def _guard_slide(self, page: PagePlan, raw: dict) -> dict:
        fallback = self._fallback(page)
        layout = str(raw.get("layout") or fallback["layout"]).strip()

        if page.layout.preserve_template:
            layout = "preserve"
        elif page.slide_type == "cover":
            layout = "cover"
        elif page.slide_type == "section_divider":
            layout = "section"
        elif page.slide_type == "timeline":
            layout = "timeline"
        elif page.slots.extra_tables or page.slots.table_rows or page.table_blueprints:
            layout = "table"
        elif layout not in {"title_body", "two_column", "image_text", "table", "timeline", "cover", "section"}:
            layout = fallback["layout"]

        use_table = layout == "table"
        use_timeline = layout == "timeline"
        use_image = bool(raw.get("use_image")) and bool(page.slots.image_path) and layout == "image_text"

        return {
            "slide_number": page.slide_number,
            "layout": layout,
            "title": str(raw.get("title") or page.slots.title or page.title),
            "dense_level": str(raw.get("dense_level") or fallback["dense_level"]),
            "use_table": use_table,
            "use_timeline": use_timeline,
            "use_image": use_image,
            "editable_region": "below_header_line",
            "preserve_header_above_line": True,
            "notes": str(raw.get("notes") or fallback["notes"])[:160],
        }

    def _fallback(self, page: PagePlan) -> dict:
        layout = "title_body"
        if page.layout.preserve_template:
            layout = "preserve"
        elif page.slide_type == "cover":
            layout = "cover"
        elif page.slide_type == "section_divider":
            layout = "section"
        elif page.slide_type == "timeline":
            layout = "timeline"
        elif page.slots.extra_tables or page.slots.table_rows or page.table_blueprints:
            layout = "table"
        elif page.slots.image_path:
            layout = "image_text"
        elif len(page.slots.body) > 280 and len(page.slots.bullets) >= 3:
            layout = "two_column"
        return {"layout": layout, "dense_level": "medium", "notes": "guard fallback"}
