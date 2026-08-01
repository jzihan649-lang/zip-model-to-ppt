from __future__ import annotations

import re
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import fitz
from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI, RateLimitError
from PIL import Image, ImageDraw, ImageFont

from src.ai_client import build_openai_client, normalize_provider
from src.excel_visual import render_excel_drawing
from src.models import ContentPlan, PagePlan, ParsedChunk
from src.utils import truncate_text


VISUAL_TYPES = {"market_analysis", "market_user", "employee_composition", "organization", "photo_page", "normal_bullet", "qualification", "patent_ip", "equity_structure"}
NO_VISUAL_TYPES = {"cover", "toc", "declaration", "section_divider", "preserve_after_section", "timeline", "financial_table"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


class VisualAgent:
    """Attach relevant visual assets for pages with enough blank space.

    First version:
    1. Reuse relevant image files from the uploaded ZIP.
    2. Generate simple charts from numeric facts in the page content.
    3. Crop a relevant local region from PDF pages when searchable text exists.
    """

    def __init__(self, extracted_dir: Path, output_dir: Path, provider: str = "", model: str = "", request_delay: float = 1.5):
        self.extracted_dir = extracted_dir
        self.visual_dir = extracted_dir / "_generated_visuals"
        self.visual_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir
        self.provider = normalize_provider(provider)
        self.model = model
        self.request_delay = request_delay
        self.use_ai = os.getenv("VISUAL_PLANNER_USE_AI", "1") == "1" and bool(provider and model)
        self.max_retries = int(os.getenv("VISUAL_PLANNER_MAX_RETRIES", os.getenv("AI_MAX_RETRIES", "2")))
        self.timeout = float(os.getenv("VISUAL_PLANNER_TIMEOUT", os.getenv("AI_REQUEST_TIMEOUT", "180")))
        self.max_pages = int(os.getenv("VISUAL_PLANNER_MAX_PAGES", "40"))
        self.client = self._build_client() if self.use_ai else None

    def enhance(self, content_plan: ContentPlan, chunks: list[ParsedChunk]) -> tuple[ContentPlan, list[dict[str, Any]]]:
        enhanced = deepcopy(content_plan)
        self.target_company = self._infer_target_company(enhanced)
        report: list[dict[str, Any]] = []
        image_chunks = [chunk for chunk in chunks if chunk.kind == "image"]
        pdf_chunks = [chunk for chunk in chunks if chunk.kind == "pdf"]
        self._image_text_by_file = {
            chunk.file: f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}"
            for chunk in image_chunks
        }
        return self._enhance_with_planner(enhanced, report, image_chunks, pdf_chunks)

        for page in enhanced.slides:
            item: dict[str, Any] = {"slide_number": page.slide_number, "title": page.title, "status": "skipped"}
            if not self._eligible(page):
                report.append(item)
                continue
            if page.slots.image_path:
                if self._image_matches_page(page, page.slots.image_path):
                    item.update({"status": "existing_image", "image_path": page.slots.image_path})
                    report.append(item)
                    continue
                page.slots.image_path = ""
                page.slots.image_caption = ""

            image_path = self._choose_relevant_image(page, image_chunks)
            if image_path:
                self._set_visual(page, image_path, "资料图片")
                item.update({"status": "image", "image_path": image_path})
                report.append(item)
                continue

            chart_path = self._try_generate_chart(page)
            if chart_path:
                self._set_visual(page, chart_path, "根据资料数据生成的图表")
                item.update({"status": "chart", "image_path": chart_path})
                report.append(item)
                continue

            crop_path = self._try_crop_pdf(page, pdf_chunks)
            if crop_path:
                self._set_visual(page, crop_path, "资料局部截图")
                item.update({"status": "pdf_crop", "image_path": crop_path})
                report.append(item)
                continue

            report.append(item)
        self._dedupe_repeated_visuals(enhanced, report)
        return enhanced, report

    def _dedupe_repeated_visuals(self, enhanced: ContentPlan, report: list[dict[str, Any]]) -> None:
        by_path: dict[str, list[PagePlan]] = {}
        for page in enhanced.slides:
            if page.slots.image_path:
                by_path.setdefault(page.slots.image_path, []).append(page)
        for image_path, pages in by_path.items():
            if len(pages) < 2:
                continue
            keep = max(pages, key=lambda page: self._visual_fit_score(page, image_path))
            for page in pages:
                if page.slide_number == keep.slide_number:
                    continue
                page.warnings.append(f"重复配图已移除：同一图片仅保留在第 {keep.slide_number} 页。")
                page.slots.image_path = ""
                page.slots.image_caption = ""
                report.append(
                    {
                        "slide_number": page.slide_number,
                        "title": page.title,
                        "status": "duplicate_visual_removed",
                        "image_path": image_path,
                        "kept_on_slide": keep.slide_number,
                    }
                )

    def _visual_fit_score(self, page: PagePlan, image_path: str) -> int:
        page_category = self._page_visual_category(page)
        image_category = self._image_visual_category(self._image_text_for_path(image_path))
        score = 0
        if image_category == page_category:
            score += 30
        if page_category == "product" and image_category in {"product", "market"}:
            score += 8
        if page_category == "market" and image_category in {"market", "product"}:
            score += 8
        if page_category in {"organization", "employee", "funds", "strategy", "risk"} and image_category not in {page_category, "organization", "employee"}:
            score -= 30
        text = self._page_text(page)
        score += self._overlap_score(self._tokens(text), image_path)
        return score

    def _enhance_with_planner(
        self,
        enhanced: ContentPlan,
        report: list[dict[str, Any]],
        image_chunks: list[ParsedChunk],
        pdf_chunks: list[ParsedChunk],
    ) -> tuple[ContentPlan, list[dict[str, Any]]]:
        planned_pages = 0
        for page in enhanced.slides:
            item: dict[str, Any] = {"slide_number": page.slide_number, "title": page.title, "status": "skipped"}
            if not self._eligible(page):
                report.append(item)
                continue
            optional_notes = self._optional_visual_notes(page, image_chunks, pdf_chunks)
            if optional_notes:
                self._append_optional_visual_notes(page, optional_notes)
                item["optional_visuals"] = optional_notes
            if page.slots.image_path:
                if self._image_matches_page(page, page.slots.image_path):
                    item.update({"status": "existing_image", "image_path": page.slots.image_path})
                    report.append(item)
                    continue
                page.slots.image_path = ""
                page.slots.image_caption = ""

            if not self._can_place_visual_on_ppt(page):
                item.update({"status": "optional_only_table_too_large"})
                report.append(item)
                continue

            required_visual = self._required_source_visual(page, image_chunks, pdf_chunks)
            if required_visual:
                kind, image_path, caption = required_visual
                self._set_visual(page, image_path, caption, placement="right")
                item.update({"status": kind, "image_path": image_path})
                report.append(item)
                continue

            ai_plan: dict[str, Any] = {}
            if self.use_ai and planned_pages < self.max_pages:
                ai_plan = self._plan_visual_with_ai(page, image_chunks, pdf_chunks)
                planned_pages += 1
                item["ai_plan"] = ai_plan
                if ai_plan and not ai_plan.get("use_visual"):
                    item.update({"status": "ai_skip"})
                    report.append(item)
                    continue

            placement = str(ai_plan.get("placement") or "").strip().lower()
            visual_result = self._resolve_visual(page, image_chunks, pdf_chunks, ai_plan)
            if visual_result:
                kind, image_path, caption = visual_result
                self._set_visual(page, image_path, caption, placement=placement)
                item.update({"status": kind, "image_path": image_path})

            report.append(item)
        self._dedupe_repeated_visuals(enhanced, report)
        return enhanced, report

    def _required_source_visual(
        self,
        page: PagePlan,
        image_chunks: list[ParsedChunk],
        pdf_chunks: list[ParsedChunk],
    ) -> tuple[str, str, str] | None:
        page_category = self._page_visual_category(page)
        if page_category in {"organization", "employee"}:
            org_visual = self._try_render_org_workbook(page)
            if org_visual:
                return ("excel_drawing", org_visual, "组织架构图")
        if page_category == "equity":
            keywords = ["股权结构", "股权架构", "股东结构", "股东信息", "持股比例", "shareholding", "equity"]
            image_path = self._choose_relevant_image(page, image_chunks, query_tokens=keywords)
            if image_path:
                return ("image", image_path, "股权结构资料图")
            crop_path = self._try_crop_pdf(page, pdf_chunks, query_tokens=keywords)
            if crop_path:
                return ("pdf_crop", crop_path, "股权结构资料截图")
            return None
        if page_category != "organization":
            return None
        keywords = ["组织架构", "组织结构", "组织架构图", "部门", "总经理"]
        image_path = self._choose_relevant_image(page, image_chunks, query_tokens=keywords)
        if image_path:
            return ("image", image_path, "组织架构资料图")
        crop_path = self._try_crop_pdf(page, pdf_chunks, query_tokens=keywords)
        if crop_path:
            return ("pdf_crop", crop_path, "组织架构资料截图")
        return None

    def _try_render_org_workbook(self, page: PagePlan) -> str:
        candidates = sorted(
            path
            for path in self.extracted_dir.rglob("*.xlsx")
            if any(word in path.name for word in ["组织架构", "组织结构", "架构图"])
        )
        if not candidates:
            return ""
        output = self.visual_dir / f"slide_{page.slide_number:03d}_organization.png"
        rendered = render_excel_drawing(candidates[0], output)
        return str(rendered.relative_to(self.extracted_dir)) if rendered else ""

    def _can_place_visual_on_ppt(self, page: PagePlan) -> bool:
        if self._ppt_visual_blocked(page):
            return False
        max_rows = self._max_table_rows(page)
        if max_rows > 5:
            return False
        return True

    def _ppt_visual_blocked(self, page: PagePlan) -> bool:
        text = self._page_text(page)
        blocked = [
            "投资亮点",
            "投资逻辑",
            "项目战略性分析",
            "战略项目分析",
            "项目战略性分析",
            "战略项目分析",
            "投资资金实际用途",
            "资金实际用途",
            "资金用途",
            "执行不到位",
        ]
        return any(word in text for word in blocked)

    def _max_table_rows(self, page: PagePlan) -> int:
        counts = [len(page.slots.table_rows)] if page.slots.table_rows else []
        counts.extend(len(table.get("rows") or []) for table in page.slots.extra_tables)
        return max(counts, default=0)

    def _append_optional_visual_notes(self, page: PagePlan, notes: list[str]) -> None:
        existing = set(page.warnings)
        for note in notes:
            if note not in existing:
                page.warnings.append(note)
                existing.add(note)

    def _optional_visual_notes(
        self,
        page: PagePlan,
        image_chunks: list[ParsedChunk],
        pdf_chunks: list[ParsedChunk],
    ) -> list[str]:
        tokens = self._tokens(self._page_text(page))
        if self._ppt_visual_blocked(page):
            return []
        candidates: list[tuple[int, ParsedChunk]] = []
        for chunk in [*image_chunks, *pdf_chunks]:
            text = f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}"
            if not self._candidate_matches_target(page, text):
                continue
            score = self._overlap_score(tokens, text)
            if chunk.kind == "image" and self._visual_category_matches(page, text):
                score += 2
            if "image_tag:decorative" in text or "image_tag:tiny" in text:
                score -= 6
            if score >= 2:
                candidates.append((score, chunk))
        candidates.sort(key=lambda item: item[0], reverse=True)
        notes: list[str] = []
        for _, chunk in candidates[:3]:
            topic = self._image_visual_category(f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}") or "相关资料图"
            notes.append(f"可选配图：{chunk.file} {chunk.location}，主题为 {topic}")
        return notes

    def _resolve_visual(
        self,
        page: PagePlan,
        image_chunks: list[ParsedChunk],
        pdf_chunks: list[ParsedChunk],
        ai_plan: dict[str, Any],
    ) -> tuple[str, str, str] | None:
        if self.use_ai and not ai_plan:
            return None
        if ai_plan and not ai_plan.get("use_visual"):
            return None

        source_query = self._plan_query(ai_plan)

        image_path = self._choose_relevant_image(page, image_chunks, query_tokens=source_query)
        if image_path:
            return ("image", image_path, "source image")

        crop_path = self._try_crop_pdf(page, pdf_chunks, query_tokens=source_query)
        if crop_path:
            return ("pdf_crop", crop_path, "source crop")

        chart_path = self._try_generate_chart(page, chart_type=str(ai_plan.get("chart_type") or ""))
        if chart_path:
            return ("chart", chart_path, "generated chart")

        synthetic_path = self._try_generate_structure_visual(page, ai_plan)
        if synthetic_path:
            return ("structure", synthetic_path, "generated structure")

        return None

    def _build_client(self) -> OpenAI:
        try:
            if not self.model:
                return None
            return build_openai_client(self.provider, self.timeout)
        except RuntimeError:
            return None

    def _plan_visual_with_ai(
        self,
        page: PagePlan,
        image_chunks: list[ParsedChunk],
        pdf_chunks: list[ParsedChunk],
    ) -> dict[str, Any]:
        if not self.client:
            return {}
        messages = self._visual_planner_messages(page, image_chunks, pdf_chunks)
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_completion_tokens=int(os.getenv("VISUAL_PLANNER_MAX_COMPLETION_TOKENS", "700")),
                )
                data = json.loads(response.choices[0].message.content or "{}")
                plan = self._normalize_visual_plan(data)
                if self.request_delay > 0:
                    time.sleep(self.request_delay)
                return plan
            except (json.JSONDecodeError, BadRequestError):
                return {}
            except (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError):
                if attempt >= self.max_retries:
                    return {}
                time.sleep(4 + attempt * 3)
        return {}

    def _visual_planner_messages(
        self,
        page: PagePlan,
        image_chunks: list[ParsedChunk],
        pdf_chunks: list[ParsedChunk],
    ) -> list[dict[str, str]]:
        materials = self._candidate_visual_materials(page, image_chunks, pdf_chunks)
        payload = {
            "slide": {
                "slide_number": page.slide_number,
                "title": page.title,
                "slide_type": page.slide_type,
                "template_requirement": truncate_text(page.template_requirement, 500),
                "body": truncate_text(page.slots.body, 700),
                "bullets": page.slots.bullets[:5],
            },
            "available_materials": materials,
            "rules": {
                "decide_if_visual_is_needed": True,
                "visual_type_options": ["none", "image", "pdf_crop", "chart", "structure", "flowchart", "infographic"],
                "image_or_pdf_crop_must_match_slide_content": True,
                "execution_order": ["source image", "source PDF crop", "generated chart from real data", "generated structure/flow/info diagram from written facts", "none"],
                "do_not_use_placeholder_org_or_shareholder_diagrams": True,
                "placement_options": ["left", "right", "bottom", "full"],
                "tables_are_not_deleted_or_replaced_by_visuals": True,
            },
            "schema": {
                "use_visual": "boolean",
                "visual_type": "none|image|pdf_crop|chart|structure|flowchart|infographic",
                "placement": "left|right|bottom|full",
                "source_query": ["keywords to find source image/crop"],
                "chart_type": "bar|line|mindmap|none",
                "reason": "short reason",
            },
        }
        return [
            {
                "role": "system",
                "content": (
                    "You are a PPT visual planning agent. Return JSON only. "
                    "Decide whether this slide needs a visual, what type it should be, "
                    "whether it should come from source-material crop/image or generated chart, "
                    "and where it should be placed. Do not invent facts."
                ),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def _candidate_visual_materials(
        self,
        page: PagePlan,
        image_chunks: list[ParsedChunk],
        pdf_chunks: list[ParsedChunk],
    ) -> list[dict[str, str]]:
        tokens = self._tokens(self._page_text(page))
        candidates: list[tuple[int, ParsedChunk]] = []
        for chunk in [*image_chunks, *pdf_chunks]:
            text = f"{chunk.file} {chunk.location} {chunk.summary} {chunk.text}"
            score = self._overlap_score(tokens, text)
            if score >= 1 or chunk.kind == "image":
                candidates.append((score, chunk))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "kind": chunk.kind,
                "file": chunk.file,
                "location": chunk.location,
                "summary": truncate_text(chunk.summary or chunk.text, 180),
            }
            for _, chunk in candidates[:12]
        ]

    def _normalize_visual_plan(self, data: dict[str, Any]) -> dict[str, Any]:
        visual_type = str(data.get("visual_type") or "none").strip().lower()
        if visual_type not in {"none", "image", "pdf_crop", "crop", "chart", "structure", "flowchart", "infographic"}:
            visual_type = "none"
        placement = str(data.get("placement") or "right").strip().lower()
        if placement not in {"left", "right", "bottom", "full"}:
            placement = "right"
        source_query = data.get("source_query") or []
        if isinstance(source_query, str):
            source_query = [source_query]
        return {
            "use_visual": bool(data.get("use_visual")) and visual_type != "none",
            "visual_type": "pdf_crop" if visual_type == "crop" else visual_type,
            "placement": placement,
            "source_query": [str(item)[:24] for item in source_query[:8] if str(item).strip()],
            "chart_type": str(data.get("chart_type") or "").strip().lower(),
            "reason": truncate_text(str(data.get("reason") or ""), 120),
        }

    def _plan_query(self, plan: dict[str, Any]) -> list[str]:
        query = plan.get("source_query") if isinstance(plan, dict) else []
        if not isinstance(query, list):
            return []
        return [str(item) for item in query if str(item).strip()]

    def _eligible(self, page: PagePlan) -> bool:
        if page.layout.preserve_template or page.slide_type in NO_VISUAL_TYPES:
            return False
        if str(page.title).strip().startswith("示例"):
            return False
        text_len = len(page.slots.body.strip()) + sum(len(item) for item in page.slots.bullets)
        if text_len < 40:
            return False
        return True
        if page.slide_type in VISUAL_TYPES:
            return True
        page_text = self._page_text(page)
        return any(word in page_text for word in ["产品", "技术", "市场", "客户", "员工", "组织", "资质", "专利", "产能", "收入", "利润"])

    def _choose_relevant_image(self, page: PagePlan, image_chunks: list[ParsedChunk], query_tokens: list[str] | None = None) -> str:
        tokens = query_tokens or self._tokens(self._page_text(page))
        scored: list[tuple[int, ParsedChunk]] = []
        for chunk in image_chunks:
            path = self._resolve_path(chunk.file)
            if not path or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if self._is_low_value_image(path):
                continue
            text = f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}"
            if not self._candidate_matches_target(page, text):
                continue
            score = self._overlap_score(tokens, text)
            if any(word in text for word in ["组织架构", "产品", "设备", "工艺", "产线", "客户", "市场", "资质", "证书"]):
                score += 5
            page_category = self._page_visual_category(page)
            image_category = self._image_visual_category(text)
            if page_category == "organization" and image_category == "organization":
                score += 35
            if page_category == "market" and "市场与竞争情况" in text:
                score += 25
            if "image_tag:small_image" in text:
                score += 2
            if "image_tag:decorative" in text or "image_tag:tiny" in text:
                score -= 8
            if score >= 2 and self._visual_category_matches(page, text):
                scored.append((score, chunk))
        if not scored:
            return ""
        best = max(scored, key=lambda item: item[0])[1]
        return best.file

    def _image_matches_page(self, page: PagePlan, image_path: str) -> bool:
        path = self._resolve_path(image_path)
        if not path or self._is_low_value_image(path):
            return False
        return self._visual_category_matches(page, self._image_text_for_path(image_path))

    def _image_text_for_path(self, image_path: str) -> str:
        direct = getattr(self, "_image_text_by_file", {}).get(image_path)
        if direct:
            return direct
        wanted = image_path.replace("\\", "/").split("/")[-1].lower()
        for file, text in getattr(self, "_image_text_by_file", {}).items():
            if file.replace("\\", "/").split("/")[-1].lower() == wanted:
                return text
        path = self._resolve_path(image_path)
        parts = [image_path]
        name = Path(str(image_path)).stem
        for candidate in self.extracted_dir.rglob("*"):
            if candidate.is_file() and candidate.stem == name:
                parts.append(str(candidate))
                break
        return " ".join(parts)

    def _visual_category_matches(self, page: PagePlan, image_text: str) -> bool:
        page_category = self._page_visual_category(page)
        image_category = self._image_visual_category(image_text)
        if page_category in {"strategy", "funds", "risk"}:
            return False
        if page_category == "equity":
            return image_category == "equity"
        if page_category == "employee":
            return image_category == "employee"
        if page_category == "organization":
            return image_category == "organization"
        if page_category == "product" and image_category == "organization":
            return False
        if not image_category:
            return page_category in {"product", "market", "qualification"}
        if image_category == "decorative":
            return False
        if image_category == "organization":
            return page_category == "organization"
        if image_category == "qualification":
            return page_category in {"qualification", "patent"}
        if image_category == "product":
            return page_category in {"product", "market"}
        if image_category == "market":
            return page_category in {"market", "product"}
        if image_category == "employee":
            return page_category == "employee"
        if image_category == "equity":
            return page_category == "equity"
        return image_category == page_category

    def _page_visual_category(self, page: PagePlan) -> str:
        text = self._page_text(page)
        if page.slide_type == "equity_structure" or any(word in text for word in ["股权结构", "股权变化", "股东结构", "持股比例"]):
            return "equity"
        if any(word in text for word in ["项目战略性分析", "战略项目分析"]):
            return "strategy"
        if any(word in text for word in ["投资资金实际用途", "资金实际用途", "资金用途"]):
            return "funds"
        if any(word in text for word in ["执行不到位", "风险", "其他"]):
            return "risk"
        if page.slide_type == "employee_composition" or any(word in text for word in ["员工构成", "员工结构", "员工人数", "员工", "研发人员", "学历"]):
            return "employee"
        if any(word in text for word in ["技术研发突破", "技术研发", "技术突破", "产品与技术", "核心技术", "研发能力", "产品技术"]):
            return "product"
        if page.slide_type in {"organization"} or any(word in text for word in ["组织架构", "组织结构", "部门"]):
            return "organization"
        if page.slide_type in {"qualification", "patent_ip"} or any(word in text for word in ["荣誉", "资质", "证书", "认证", "专利"]):
            return "qualification" if "专利" not in text else "patent"
        if any(word in text for word in ["市场", "客户", "用户", "应用场景", "行业", "市占率"]):
            return "market"
        if any(word in text for word in ["产品", "技术", "工艺", "产线", "产能", "设备", "材料"]):
            return "product"
        return "generic"

    def _image_visual_category(self, text: str) -> str:
        if any(word in text for word in ["股权结构", "股权架构", "股东结构", "持股比例", "股东名称", "shareholding", "equity"]):
            return "equity"
        if any(word in text for word in ["image_tag:decorative", "image_tag:tiny", "页眉", "页脚"]):
            return "decorative"
        if any(word in text for word in ["组织架构", "组织结构", "部门", "架构图"]):
            return "organization"
        if any(word in text for word in ["员工", "人员", "花名册"]):
            return "employee"
        if any(word in text for word in ["荣誉", "资质", "证书", "认证", "高新", "专精特新"]):
            return "qualification"
        if any(word in text for word in ["产品", "技术", "工艺", "产线", "设备", "材料", "陶瓷", "基板", "AMB", "覆铜", "焊料层", "CU层", "铜层"]):
            return "product"
        if any(word in text for word in ["客户", "市场", "应用场景", "行业"]):
            return "market"
        return ""

    def _try_generate_chart(self, page: PagePlan, chart_type: str = "") -> str:
        if not self._chart_allowed(page):
            return ""
        series = self._extract_numeric_series(page)
        if len(series) < 2:
            return ""
        chart_type = chart_type if chart_type in {"bar", "line"} else ("line" if self._page_text(page).count("%") >= 2 else "bar")
        output = self.visual_dir / f"slide_{page.slide_number:03d}_{chart_type}.png"
        self._draw_chart(output, page.title or page.slots.title or "数据图", series[:8], chart_type)
        return str(output.relative_to(self.extracted_dir))

    def _extract_numeric_series(self, page: PagePlan) -> list[tuple[str, float, str]]:
        text = self._page_text(page)
        rows: list[tuple[str, float, str]] = []
        for year, value, unit in re.findall(r"((?:20|19)\d{2})[^。\n]{0,25}?([0-9]+(?:\.[0-9]+)?)\s*(亿元|万元|%|人|项|家)", text):
            try:
                rows.append((year, float(value), unit))
            except ValueError:
                continue
        if len(rows) >= 2:
            return self._sort_year_series(self._dedupe_series(rows))
        percent_rows = []
        for idx, value in enumerate(re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*%", text), start=1):
            try:
                percent_rows.append((f"指标{idx}", float(value), "%"))
            except ValueError:
                pass
        return percent_rows if len(percent_rows) >= 2 else []

    def _chart_allowed(self, page: PagePlan) -> bool:
        text = self._page_text(page)
        blocked = [
            "\u6295\u8d44\u8d44\u91d1\u5b9e\u9645\u7528\u9014",
            "\u8d44\u91d1\u5b9e\u9645\u7528\u9014",
            "\u8d44\u91d1\u7528\u9014",
            "\u52df\u96c6\u8d44\u91d1",
            "项目战略性分析",
            "战略项目分析",
            "执行不到位",
        ]
        if any(word in text for word in blocked):
            return False
        allowed = [
            "\u8425\u4e1a\u6536\u5165",
            "\u51c0\u5229\u6da6",
            "\u5229\u6da6",
            "\u5ba2\u6237",
            "\u5e02\u573a",
            "\u5458\u5de5",
            "\u4eba\u5458",
            "\u589e\u957f",
            "\u5360\u6bd4",
            "\u8d8b\u52bf",
        ]
        return any(word in text for word in allowed)

    def _try_generate_structure_visual(self, page: PagePlan, ai_plan: dict[str, Any]) -> str:
        if os.getenv("VISUAL_PLANNER_ALLOW_SYNTHETIC", "1") != "1":
            return ""
        if not self._structure_allowed(page, ai_plan):
            return ""
        items = self._structure_items(page)
        if len(items) < 2:
            return ""
        visual_type = str(ai_plan.get("visual_type") or "").strip().lower()
        output = self.visual_dir / f"slide_{page.slide_number:03d}_structure.png"
        self._draw_structure_visual(output, page.title or page.slots.title or "要点结构", items[:5], visual_type)
        return str(output.relative_to(self.extracted_dir))

    def _structure_allowed(self, page: PagePlan, ai_plan: dict[str, Any]) -> bool:
        text = self._page_text(page)
        blocked = [
            "\u8d22\u52a1",
            "\u51c0\u5229\u6da6",
            "\u5229\u6da6\u8868",
            "\u8d44\u4ea7\u8d1f\u503a",
            "\u6295\u8d44\u8d44\u91d1\u5b9e\u9645\u7528\u9014",
            "\u8d44\u91d1\u7528\u9014",
        ]
        if any(word in text for word in blocked):
            return False
        visual_type = str(ai_plan.get("visual_type") or "").strip().lower()
        if visual_type in {"structure", "flowchart", "infographic"}:
            return True
        relation_words = [
            "\u6d41\u7a0b",
            "\u903b\u8f91",
            "\u4f53\u7cfb",
            "\u67b6\u6784",
            "\u7ed3\u6784",
            "\u4ea7\u54c1",
            "\u6280\u672f",
            "\u5e02\u573a",
            "\u5ba2\u6237",
            "\u8fdb\u5c55",
            "\u7a81\u7834",
            "\u6218\u7565",
        ]
        return any(word in text for word in relation_words)

    def _structure_items(self, page: PagePlan) -> list[str]:
        items = [item.strip(" \t\r\n-•") for item in page.slots.bullets if item.strip()]
        if len(items) >= 2:
            return [truncate_text(item, 46) for item in items]
        text = re.sub(r"\s+", " ", page.slots.body).strip()
        sentences = [item.strip() for item in re.split(r"[。；;]", text) if len(item.strip()) >= 8]
        return [truncate_text(item, 46) for item in sentences[:5]]

    def _try_crop_pdf(self, page: PagePlan, pdf_chunks: list[ParsedChunk], query_tokens: list[str] | None = None) -> str:
        keywords = query_tokens or self._visual_keywords(page)
        if not keywords:
            return ""
        scored = sorted(
            (
                (self._overlap_score(keywords, f"{chunk.file} {chunk.location} {chunk.text}"), chunk)
                for chunk in pdf_chunks
                if self._candidate_matches_target(page, f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}")
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        for score, chunk in scored[:8]:
            if score < 2:
                continue
            crop = self._crop_pdf_chunk(page.slide_number, chunk, keywords)
            if crop:
                return crop
        return ""

    def _crop_pdf_chunk(self, slide_number: int, chunk: ParsedChunk, keywords: list[str]) -> str:
        pdf_path = self._resolve_path(chunk.file)
        if not pdf_path or pdf_path.suffix.lower() != ".pdf":
            return ""
        page_match = re.search(r"(\d+)", chunk.location)
        page_index = int(page_match.group(1)) - 1 if page_match else 0
        try:
            doc = fitz.open(pdf_path)
            if page_index < 0 or page_index >= len(doc):
                page_index = 0
            page = doc[page_index]
            rects = []
            for keyword in keywords[:8]:
                if len(keyword) >= 2:
                    rects.extend(page.search_for(keyword)[:2])
            if not rects:
                doc.close()
                return ""
            rect = rects[0]
            for item in rects[1:]:
                rect |= item
            margin_x = max(60, rect.width * 1.5)
            margin_y = max(80, rect.height * 3)
            clip = fitz.Rect(
                max(0, rect.x0 - margin_x),
                max(0, rect.y0 - margin_y),
                min(page.rect.x1, rect.x1 + margin_x),
                min(page.rect.y1, rect.y1 + margin_y),
            )
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
            output = self.visual_dir / f"slide_{slide_number:03d}_crop.png"
            pix.save(output)
            doc.close()
            return str(output.relative_to(self.extracted_dir))
        except Exception:
            return ""

    def _set_visual(self, page: PagePlan, image_path: str, caption: str, placement: str = "") -> None:
        page.slots.image_path = image_path
        if not page.slots.image_caption:
            page.slots.image_caption = caption
        if placement in {"left", "right", "bottom", "full"} and "placement=" not in page.slots.image_caption:
            page.slots.image_caption = f"{page.slots.image_caption};placement={placement}"

    def _page_text(self, page: PagePlan) -> str:
        return "\n".join(
            [
                page.title,
                page.template_requirement,
                page.slots.title,
                page.slots.subtitle,
                *page.slots.bullets,
                page.slots.body,
            ]
        )

    def _infer_target_company(self, content_plan: ContentPlan) -> str:
        counts: dict[str, int] = {}
        pattern = re.compile(r"[\u4e00-\u9fffA-Za-z0-9（）()]{2,42}?(?:股份有限公司|有限公司)")
        for page in content_plan.slides:
            text = self._page_text(page)
            for name in pattern.findall(text):
                counts[name] = counts.get(name, 0) + 1
        return max(counts, key=counts.get) if counts else ""

    def _candidate_matches_target(self, page: PagePlan, text: str) -> bool:
        target = getattr(self, "target_company", "")
        if not target or self._page_visual_category(page) not in {"equity", "organization", "employee"}:
            return True
        if target in text:
            return True
        pattern = re.compile(r"[\u4e00-\u9fffA-Za-z0-9（）()]{2,42}?(?:股份有限公司|有限公司)")
        return not bool(pattern.search(text))

    def _visual_keywords(self, page: PagePlan) -> list[str]:
        text = self._page_text(page)
        candidates = [
            token
            for token in self._tokens(text)
            if token not in {"公司", "项目", "资料", "情况", "分析", "说明", "投资", "业务"}
        ]
        preferred = [word for word in candidates if word in text and len(word) >= 2]
        return preferred[:10]

    def _tokens(self, text: str) -> list[str]:
        words = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,}", text)
        tokens: list[str] = []
        for word in words:
            if len(word) <= 12:
                tokens.append(word)
            elif re.search(r"[\u4e00-\u9fff]", word):
                tokens.extend(word[i : i + 2] for i in range(0, min(len(word), 20) - 1, 2))
        return tokens[:80]

    def _overlap_score(self, tokens: list[str], text: str) -> int:
        haystack = text.lower()
        return sum(1 for token in tokens if token.lower() in haystack)

    def _resolve_path(self, relative: str) -> Path | None:
        wanted = relative.replace("\\", "/")
        direct = self.extracted_dir / wanted
        if direct.exists():
            return direct
        name = Path(wanted).name.lower()
        for path in self.extracted_dir.rglob("*"):
            if path.is_file() and path.name.lower() == name:
                return path
        return None

    def _is_low_value_image(self, path: Path) -> bool:
        try:
            with Image.open(path) as img:
                width, height = img.size
            if width < 60 or height < 40:
                return True
            ratio = max(width / max(height, 1), height / max(width, 1))
            return ratio > 14
        except Exception:
            return True

    def _dedupe_series(self, rows: list[tuple[str, float, str]]) -> list[tuple[str, float, str]]:
        seen: set[str] = set()
        cleaned: list[tuple[str, float, str]] = []
        for label, value, unit in rows:
            key = f"{label}-{unit}"
            if key in seen:
                continue
            seen.add(key)
            cleaned.append((label, value, unit))
        return cleaned

    def _sort_year_series(self, rows: list[tuple[str, float, str]]) -> list[tuple[str, float, str]]:
        if not rows or not all(re.fullmatch(r"(?:19|20)\d{2}", str(label)) for label, _, _ in rows):
            return rows
        return sorted(rows, key=lambda item: int(item[0]))

    def _draw_chart(self, output: Path, title: str, series: list[tuple[str, float, str]], chart_type: str) -> None:
        width, height = 1000, 620
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        font_title = self._font(34)
        font = self._font(24)
        small = self._font(20)
        accent = (31, 78, 121)
        grid = (220, 226, 235)
        draw.text((55, 35), truncate_text(title, 28), fill=(20, 35, 55), font=font_title)
        left, top, right, bottom = 90, 115, 930, 515
        draw.line((left, bottom, right, bottom), fill=(80, 90, 105), width=2)
        draw.line((left, top, left, bottom), fill=(80, 90, 105), width=2)
        values = [value for _, value, _ in series]
        max_value = max(values) if values else 1
        max_value = max_value * 1.15 if max_value > 0 else 1
        for i in range(1, 5):
            y = bottom - int((bottom - top) * i / 4)
            draw.line((left, y, right, y), fill=grid, width=1)
        if chart_type == "line":
            points = []
            step = (right - left) / max(len(series) - 1, 1)
            for idx, (label, value, unit) in enumerate(series):
                x = int(left + step * idx)
                y = int(bottom - (value / max_value) * (bottom - top))
                points.append((x, y))
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=accent)
                draw.text((x - 28, bottom + 18), label, fill=(40, 50, 65), font=small)
                draw.text((x - 24, y - 34), f"{value:g}{unit}", fill=accent, font=small)
            if len(points) >= 2:
                draw.line(points, fill=accent, width=4)
        else:
            gap = 24
            bar_w = max(32, int((right - left - gap * (len(series) + 1)) / max(len(series), 1)))
            for idx, (label, value, unit) in enumerate(series):
                x0 = left + gap + idx * (bar_w + gap)
                y0 = int(bottom - (value / max_value) * (bottom - top))
                draw.rectangle((x0, y0, x0 + bar_w, bottom), fill=accent)
                draw.text((x0, bottom + 18), label, fill=(40, 50, 65), font=small)
                draw.text((x0, y0 - 30), f"{value:g}{unit}", fill=accent, font=small)
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)

    def _draw_structure_visual(self, output: Path, title: str, items: list[str], visual_type: str) -> None:
        width, height = 1000, 620
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        font_title = self._font(32)
        font = self._font(22)
        small = self._font(19)
        accent = (31, 78, 121)
        border = (88, 120, 160)
        fill = (245, 248, 252)
        text_color = (25, 35, 50)
        draw.text((55, 32), truncate_text(title, 30), fill=text_color, font=font_title)

        if visual_type == "flowchart":
            self._draw_flow_cards(draw, items, font, small, accent, border, fill, text_color)
        else:
            self._draw_hub_cards(draw, items, font, small, accent, border, fill, text_color)

        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)

    def _draw_flow_cards(self, draw: ImageDraw.ImageDraw, items: list[str], font, small, accent, border, fill, text_color) -> None:
        count = min(len(items), 5)
        card_w = int(820 / max(count, 1))
        card_h = 190
        y = 235
        start_x = 70
        for idx, item in enumerate(items[:count]):
            x = start_x + idx * card_w
            box = (x, y, x + card_w - 26, y + card_h)
            draw.rounded_rectangle(box, radius=10, fill=fill, outline=border, width=2)
            draw.text((x + 18, y + 18), f"{idx + 1}", fill=accent, font=font)
            self._draw_wrapped_text(draw, item, x + 18, y + 62, card_w - 62, small, text_color, max_lines=4)
            if idx < count - 1:
                line_y = y + int(card_h / 2)
                draw.line((x + card_w - 26, line_y, x + card_w - 2, line_y), fill=accent, width=3)
                draw.polygon([(x + card_w - 2, line_y), (x + card_w - 14, line_y - 8), (x + card_w - 14, line_y + 8)], fill=accent)

    def _draw_hub_cards(self, draw: ImageDraw.ImageDraw, items: list[str], font, small, accent, border, fill, text_color) -> None:
        center = (500, 310)
        draw.ellipse((390, 215, 610, 405), fill=accent, outline=accent)
        draw.text((430, 285), "核心要点", fill="white", font=font)
        positions = [
            (80, 120, 300, 220),
            (700, 120, 920, 220),
            (80, 405, 300, 505),
            (700, 405, 920, 505),
            (390, 455, 610, 555),
        ]
        for idx, item in enumerate(items[:5]):
            x0, y0, x1, y1 = positions[idx]
            draw.line((center[0], center[1], int((x0 + x1) / 2), int((y0 + y1) / 2)), fill=border, width=2)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=fill, outline=border, width=2)
            self._draw_wrapped_text(draw, item, x0 + 16, y0 + 18, x1 - x0 - 32, small, text_color, max_lines=3)

    def _draw_wrapped_text(self, draw: ImageDraw.ImageDraw, text: str, x: int, y: int, width: int, font, fill, max_lines: int = 4) -> None:
        chars_per_line = max(8, int(width / 22))
        lines = [text[idx : idx + chars_per_line] for idx in range(0, len(text), chars_per_line)]
        for line_idx, line in enumerate(lines[:max_lines]):
            if line_idx == max_lines - 1 and len(lines) > max_lines:
                line = line[: max(0, chars_per_line - 1)] + "…"
            draw.text((x, y + line_idx * 28), line, fill=fill, font=font)

    def _font(self, size: int):
        for font_path in [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc",
        ]:
            if Path(font_path).exists():
                return ImageFont.truetype(font_path, size)
        return ImageFont.load_default()
