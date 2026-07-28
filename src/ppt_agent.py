from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI, RateLimitError

from src.ai_client import build_openai_client, normalize_provider
from src.models import ContentPlan, PagePlan
from src.template_style import extract_template_style
from src.utils import truncate_text, write_json


ALLOWED_LAYOUTS = {
    "cover",
    "section",
    "title_body",
    "two_column",
    "table",
    "timeline",
    "image_text",
}


class PptDesignAgent:
    def __init__(self, provider: str, model: str, request_delay: float = 1.5):
        self.provider = normalize_provider(provider)
        self.model = model
        self.request_delay = request_delay
        self.max_retries = int(os.getenv("PPT_AGENT_MAX_RETRIES", os.getenv("AI_MAX_RETRIES", "3")))
        self.timeout = float(os.getenv("PPT_AGENT_TIMEOUT", os.getenv("AI_REQUEST_TIMEOUT", "180")))
        self.client = self._build_client()

    def build_render_plan(
        self,
        template_path: Path,
        content_plan: ContentPlan,
        output_path: Path | None = None,
        progress_callback=None,
    ) -> dict:
        return self.build_layout_plan(template_path, content_plan, output_path, progress_callback)

    def build_layout_plan(
        self,
        template_path: Path,
        content_plan: ContentPlan,
        output_path: Path | None = None,
        progress_callback=None,
    ) -> dict:
        style = extract_template_style(template_path)
        slides = []
        for idx, page in enumerate(content_plan.slides, start=1):
            if progress_callback:
                progress_callback(idx, len(content_plan.slides), page.title)
            slides.append(self._design_slide(page, style))
            if self.request_delay > 0:
                time.sleep(self.request_delay)
        render_plan = {"style": style, "slides": slides}
        if output_path:
            write_json(output_path, render_plan)
        return render_plan

    def _build_client(self) -> OpenAI:
        if not self.model:
            raise RuntimeError("缺少模型名 / 接入点 ID，请在网页或 .env 中配置。")
        return build_openai_client(self.provider, self.timeout)

    def _design_slide(self, page: PagePlan, style: dict) -> dict:
        fallback = self._fallback_slide_plan(page)
        messages = self._messages(page, style)
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                    max_completion_tokens=700,
                )
                data = self._parse_json(response.choices[0].message.content or "{}")
                return self._normalize_slide_plan(page, data, fallback)
            except BadRequestError:
                return fallback
            except (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError):
                if attempt >= self.max_retries:
                    return fallback
                time.sleep(5 + attempt * 4)
        return fallback

    def _messages(self, page: PagePlan, style: dict) -> list[dict]:
        payload = {
            "slide_number": page.slide_number,
            "slide_type": page.slide_type,
            "title": page.slots.title or page.title,
            "bullets": page.slots.bullets[:6],
            "body": truncate_text(page.slots.body, 700),
            "table_rows": page.slots.table_rows[:12],
            "extra_tables": page.slots.extra_tables[:2],
            "image_path": page.slots.image_path,
            "template_requirement": truncate_text(page.template_requirement, 500),
            "style": style,
            "hard_constraints": {
                "editable_region": "only below the blue/header line",
                "preserve": ["all shapes on or above the blue/header line", "logo", "header title", "header line"],
                "section_divider_pages": "keep as title-only section pages",
                "timeline_pages": "keep timeline layout",
            },
        }
        return [
            {
                "role": "system",
                "content": (
                    "你是擅长投融资 PPT 排版的设计 agent。请只输出 JSON。"
                    "你的任务不是写新内容，而是根据已有内容决定本页版式。"
                    "不要编造事实，不要改数字。"
                    "layout 只能是 cover、section、title_body、two_column、table、timeline、image_text 之一。"
                    "dense_level 可为 low、medium、high。"
                    "notes 写给 Python 执行器的简短排版说明。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "page": payload,
                        "required_schema": {
                            "layout": "one of allowed layouts",
                            "title": "slide title",
                            "dense_level": "low|medium|high",
                            "use_table": True,
                            "use_timeline": False,
                            "use_image": False,
                            "blocks": [{"type": "text|table|image|timeline", "position": "left|right|full|top|bottom"}],
                            "notes": "short layout instruction",
                        },
                    },
                    ensure_ascii=False,
                ),
            },
        ]

    def _fallback_slide_plan(self, page: PagePlan) -> dict:
        layout = "title_body"
        if page.slide_type == "cover":
            layout = "cover"
        elif page.slide_type == "section_divider":
            layout = "section"
        elif page.slide_type == "timeline" or _has_timeline_rows(page):
            layout = "timeline"
        elif page.slots.extra_tables or page.slots.table_rows:
            layout = "table"
        elif page.slots.image_path:
            layout = "image_text"
        elif len(page.slots.body) > 280 and len(page.slots.bullets) >= 3:
            layout = "two_column"
        return {
            "slide_number": page.slide_number,
            "layout": layout,
            "title": page.slots.title or page.title,
            "dense_level": "medium",
            "use_table": layout == "table",
            "use_timeline": layout == "timeline",
            "use_image": layout == "image_text",
            "blocks": self._fallback_blocks(layout),
            "notes": "本地规则生成的兜底版式。",
        }

    def _normalize_slide_plan(self, page: PagePlan, data: dict, fallback: dict) -> dict:
        layout = str(data.get("layout") or fallback["layout"]).strip()
        if page.layout.preserve_template:
            layout = "section"
        elif page.slide_type == "cover":
            layout = "cover"
        elif page.slide_type == "section_divider":
            layout = "section"
        elif page.slide_type == "timeline" or _has_timeline_rows(page):
            layout = "timeline"
        if layout not in ALLOWED_LAYOUTS:
            layout = fallback["layout"]
        return {
            "slide_number": page.slide_number,
            "layout": layout,
            "title": truncate_text(str(data.get("title") or fallback["title"]), 80),
            "dense_level": str(data.get("dense_level") or fallback["dense_level"]),
            "use_table": bool(data.get("use_table", fallback["use_table"])),
            "use_timeline": bool(data.get("use_timeline", fallback["use_timeline"])),
            "use_image": bool(data.get("use_image", fallback["use_image"])),
            "blocks": self._normalize_blocks(data.get("blocks") or fallback.get("blocks") or []),
            "notes": truncate_text(str(data.get("notes") or fallback["notes"]), 160),
        }

    def _fallback_blocks(self, layout: str) -> list[dict]:
        if layout == "table":
            return [{"type": "table", "position": "full"}]
        if layout == "timeline":
            return [{"type": "timeline", "position": "full"}]
        if layout == "image_text":
            return [{"type": "text", "position": "left"}, {"type": "image", "position": "right"}]
        if layout == "two_column":
            return [{"type": "text", "position": "left"}, {"type": "text", "position": "right"}]
        return [{"type": "text", "position": "full"}]

    def _normalize_blocks(self, blocks) -> list[dict]:
        if not isinstance(blocks, list):
            return []
        allowed_types = {"text", "table", "image", "timeline"}
        allowed_positions = {"left", "right", "full", "top", "bottom", "center"}
        normalized = []
        for block in blocks[:6]:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "").strip()
            position = str(block.get("position") or "full").strip()
            if block_type not in allowed_types:
                continue
            if position not in allowed_positions:
                position = "full"
            normalized.append({"type": block_type, "position": position})
        return normalized

    def _parse_json(self, raw: str) -> dict:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if match:
                return json.loads(match.group(0))
            raise


def _has_timeline_rows(page: PagePlan) -> bool:
    return any(row and re.search(r"(?:19|20)\d{2}", str(row[0])) for row in page.slots.table_rows)

