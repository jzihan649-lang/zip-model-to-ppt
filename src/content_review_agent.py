from __future__ import annotations

import json
import os
import re
import time
from copy import deepcopy
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI, RateLimitError

from src.ai_client import build_openai_client, default_model, normalize_provider
from src.content_store import select_relevant_chunks
from src.models import ContentPlan, PagePlan, ParsedChunk, SlideRequirement, SlideSlots
from src.utils import truncate_text


HIGH_RISK_TYPES = {
    "financial_table",
    "equity_structure",
    "qualification",
    "patent_ip",
    "employee_composition",
    "market_user",
    "timeline",
}


class ContentReviewAgent:
    """Review generated Word/PPT page content against retrieved evidence."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        request_delay: float | None = None,
    ):
        self.provider = normalize_provider(provider or os.getenv("AI_PROVIDER", "openai"))
        self.model = model or self._default_model()
        self.request_delay = request_delay if request_delay is not None else float(os.getenv("CONTENT_REVIEW_REQUEST_DELAY", os.getenv("AI_REQUEST_DELAY", "1.5")))
        self.enabled = os.getenv("CONTENT_REVIEW_ENABLED", "1").strip() != "0"
        self.use_ai = os.getenv("CONTENT_REVIEW_USE_AI", "1").strip() != "0"
        self.max_pages = int(os.getenv("CONTENT_REVIEW_MAX_PAGES", "18"))
        self.max_chunks = int(os.getenv("CONTENT_REVIEW_MAX_CHUNKS", "10"))
        self.max_chars_each = int(os.getenv("CONTENT_REVIEW_MAX_CHARS_EACH", "1200"))
        self.max_completion_tokens = int(os.getenv("CONTENT_REVIEW_MAX_COMPLETION_TOKENS", "1400"))
        self.max_retries = int(os.getenv("CONTENT_REVIEW_MAX_RETRIES", "2"))
        self.request_timeout = float(os.getenv("CONTENT_REVIEW_REQUEST_TIMEOUT", os.getenv("AI_REQUEST_TIMEOUT", "180")))
        self.client = self._build_client() if self.enabled and self.use_ai else None

    def _default_model(self) -> str:
        return default_model(self.provider)

    def _build_client(self) -> OpenAI:
        if not self.model:
            raise RuntimeError("缺少模型名 / 接入点 ID，请在网页或 .env 中配置。")
        return build_openai_client(self.provider, self.request_timeout)

    def review(
        self,
        content_plan: ContentPlan,
        chunks: list[ParsedChunk],
        progress_callback=None,
    ) -> tuple[ContentPlan, list[dict[str, Any]]]:
        checked = deepcopy(content_plan)
        if not self.enabled:
            return checked, [{"status": "disabled", "reason": "CONTENT_REVIEW_ENABLED=0"}]

        report: list[dict[str, Any]] = []
        targets = self._target_pages(checked)[: self.max_pages]
        total = max(len(targets), 1)
        for idx, page in enumerate(targets, start=1):
            if progress_callback:
                progress_callback(idx, total, page.title)
            evidence = self._evidence_for_page(page, chunks)
            warnings = self._rule_warnings(page, evidence)
            item: dict[str, Any] = {
                "slide_number": page.slide_number,
                "title": page.title,
                "slide_type": page.slide_type,
                "rule_warnings": warnings,
                "status": "pass" if not warnings else "needs_review",
            }
            if self.use_ai and self.client and evidence and self._needs_ai_review(page, warnings):
                ai_result = self._review_with_ai(page, evidence, warnings)
                item.update(ai_result)
                if ai_result.get("status") == "revised" and isinstance(ai_result.get("revised_slots"), dict):
                    self._apply_revised_slots(page, ai_result["revised_slots"])
                    page.warnings.append("ContentReviewAgent：已根据候选资料对本页内容做审阅修正，请人工复核关键数字和口径。")
                elif ai_result.get("warnings"):
                    page.warnings.extend([str(w) for w in ai_result.get("warnings", [])[:3]])
                if self.request_delay > 0:
                    time.sleep(self.request_delay)
            elif warnings:
                page.warnings.extend(warnings[:3])
            report.append(item)
        self._apply_sic_penetration_fact(checked, chunks)
        return checked, report

    def _target_pages(self, content_plan: ContentPlan) -> list[PagePlan]:
        pages: list[PagePlan] = []
        for page in content_plan.slides:
            if page.layout.preserve_template:
                continue
            if page.slide_type in HIGH_RISK_TYPES or self._looks_suspicious(page):
                pages.append(page)
        return pages

    def _looks_suspicious(self, page: PagePlan) -> bool:
        text = self._page_text(page)
        weak_words = ["未披露", "暂无", "资料未明确", "未提供", "需核查", "来源依据"]
        if any(word in text for word in weak_words):
            return True
        if len(re.sub(r"\s+", "", text)) < 120 and not page.slots.table_rows and not page.slots.extra_tables:
            return True
        return bool(page.warnings)

    def _evidence_for_page(self, page: PagePlan, chunks: list[ParsedChunk]) -> list[ParsedChunk]:
        req = SlideRequirement(
            slide_number=page.slide_number,
            title=page.title,
            requirement=page.template_requirement,
            slide_type=page.slide_type,
            template_texts=page.template_texts,
            table_blueprints=page.table_blueprints,
        )
        evidence = select_relevant_chunks(req, chunks, max_chunks=self.max_chunks, max_chars_each=self.max_chars_each)
        return sorted(evidence, key=self._source_priority, reverse=True)

    def _source_priority(self, chunk: ParsedChunk) -> int:
        text = f"{chunk.file} {chunk.location} {' '.join(chunk.tags)}"
        score = 0
        strong = ["审计", "财务报表", "股东名册", "工商", "登记", "证书", "资质", "荣誉", "专利清单", "员工", "花名册"]
        weak = ["尽调材料摘要", "摘要", "BP", "商业计划书", "访谈", "说明"]
        score += sum(14 for word in strong if word in text)
        score -= sum(4 for word in weak if word in text)
        if chunk.kind == "excel":
            score += 8
        if chunk.kind == "pdf":
            score += 4
        if "audit" in chunk.tags or "financial" in chunk.tags:
            score += 8
        return score

    def _rule_warnings(self, page: PagePlan, evidence: list[ParsedChunk]) -> list[str]:
        warnings: list[str] = []
        page_text = self._page_text(page)
        evidence_text = "\n".join(f"{chunk.file} {chunk.location}\n{chunk.text}" for chunk in evidence)
        unsupported = self._unsupported_hard_facts(page_text, evidence_text)
        if unsupported:
            warnings.append(f"内容中存在候选资料未直接支持的数字/日期/比例：{', '.join(unsupported[:8])}")
        if page.slide_type == "equity_structure":
            percent_sum = self._percentage_sum(page)
            if percent_sum and percent_sum > 105:
                warnings.append(f"股权比例合计约为 {percent_sum:.2f}%，疑似混入不同口径或历史股东。")
        if page.slide_type in {"financial_table", "equity_structure"} and self._has_weak_source_only(evidence):
            warnings.append("当前页候选资料主要来自摘要/说明类弱来源，关键数字建议回到强来源复核。")
        if self._content_mismatch(page):
            warnings.append("当前页内容可能没有充分回答模板页标题或页面要求。")
        if self._has_repetition(page_text):
            warnings.append("当前页存在疑似重复表述，建议压缩并改写。")
        return warnings

    def _unsupported_hard_facts(self, page_text: str, evidence_text: str) -> list[str]:
        facts = self._hard_facts(page_text)
        evidence_compact = self._normalize_number_text(evidence_text)
        unsupported: list[str] = []
        for fact in facts:
            compact = self._normalize_number_text(fact)
            if compact and compact not in evidence_compact:
                unsupported.append(fact)
        return unsupported

    def _hard_facts(self, text: str) -> list[str]:
        patterns = [
            r"20\d{2}(?:[\u5e74./-]\d{1,2})?(?:[\u6708./-]\d{1,2})?\u65e5?",
            r"\d+(?:\.\d+)?%",
            r"\d{1,3}(?:,\d{3})+(?:\.\d+)?",
            r"\d+(?:\.\d+)?\s*(?:\u4e07\u5143|\u4ebf\u5143|\u4e07\u7247|\u5428|\u4eba)",
        ]
        facts: list[str] = []
        for pattern in patterns:
            facts.extend(re.findall(pattern, text))
        return list(dict.fromkeys(facts))

    def _normalize_number_text(self, text: str) -> str:
        return re.sub(r"[\s,\uFF0C]", "", str(text))

    def _percentage_sum(self, page: PagePlan) -> float | None:
        text = self._page_text(page)
        values = []
        for value in re.findall(r"(\d+(?:\.\d+)?)%", text):
            try:
                values.append(float(value))
            except ValueError:
                pass
        return sum(values) if values else None

    def _has_weak_source_only(self, evidence: list[ParsedChunk]) -> bool:
        if not evidence:
            return False
        strong_words = ["审计", "财务报表", "股东名册", "工商", "证书", "专利清单", "花名册"]
        return not any(any(word in f"{chunk.file} {chunk.location}" for word in strong_words) for chunk in evidence[:5])

    def _content_mismatch(self, page: PagePlan) -> bool:
        title = re.sub(r"\s+", "", page.title)
        text = re.sub(r"\s+", "", self._page_text(page))
        if not title or not text:
            return False
        keywords = [word for word in re.split(r"[、/及与和情况分析说明]", title) if len(word) >= 2]
        if not keywords:
            return False
        return not any(word in text for word in keywords[:4])

    def _has_repetition(self, text: str) -> bool:
        parts = [p.strip() for p in re.split(r"[。；;\n]", text) if len(p.strip()) > 12]
        seen: set[str] = set()
        for part in parts:
            key = re.sub(r"\W+", "", part)[:24]
            if key in seen:
                return True
            seen.add(key)
        return False

    def _needs_ai_review(self, page: PagePlan, warnings: list[str]) -> bool:
        return bool(warnings) or page.slide_type in HIGH_RISK_TYPES

    def _review_with_ai(self, page: PagePlan, evidence: list[ParsedChunk], rule_warnings: list[str]) -> dict[str, Any]:
        messages = self._messages(page, evidence, rule_warnings)
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_completion_tokens=self.max_completion_tokens,
                )
                data = self._parse_json_response(response.choices[0].message.content or "{}")
                return data if isinstance(data, dict) else {"status": "checked"}
            except json.JSONDecodeError as exc:
                if attempt >= self.max_retries:
                    return {
                        "status": "failed",
                        "warnings": [f"内容审阅 AI 返回的 JSON 不完整，已跳过本页 AI 审阅：{truncate_text(str(exc), 120)}"],
                    }
                time.sleep(3 + attempt * 3)
            except BadRequestError as exc:
                return {"status": "failed", "warnings": [f"内容审阅 JSON 失败：{truncate_text(str(exc), 120)}"]}
            except (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError) as exc:
                if attempt >= self.max_retries:
                    return {"status": "failed", "warnings": [f"内容审阅 AI 请求失败：{truncate_text(str(exc), 120)}"]}
                time.sleep(6 + attempt * 5)
        return {"status": "checked"}

    def _parse_json_response(self, raw: str) -> dict[str, Any]:
        text = str(raw or "").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start : end + 1])
            raise

    def _compact_messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if len(messages) < 2:
            return messages
        compacted = [dict(message) for message in messages]
        try:
            payload = json.loads(str(compacted[1]["content"]))
        except json.JSONDecodeError:
            return compacted

        page = payload.get("page", {})
        if isinstance(page, dict):
            page["template_requirement"] = truncate_text(str(page.get("template_requirement", "")), 350)
            slots = page.get("slots", {})
            if isinstance(slots, dict):
                slots["body"] = truncate_text(str(slots.get("body", "")), 700)
                slots["bullets"] = [truncate_text(str(item), 160) for item in slots.get("bullets", [])[:5]]
                slots["table_rows"] = slots.get("table_rows", [])[:12]
                slots["extra_tables"] = [
                    {
                        **table,
                        "rows": table.get("rows", [])[:12],
                    }
                    for table in slots.get("extra_tables", [])[:2]
                    if isinstance(table, dict)
                ]
        payload["evidence"] = [
            {
                **item,
                "text": truncate_text(str(item.get("text", "")), 600),
            }
            for item in payload.get("evidence", [])[:5]
            if isinstance(item, dict)
        ]
        compacted[1]["content"] = json.dumps(payload, ensure_ascii=False)
        return compacted

    def _messages(self, page: PagePlan, evidence: list[ParsedChunk], rule_warnings: list[str]) -> list[dict[str, str]]:
        payload = {
            "page": {
                "slide_number": page.slide_number,
                "title": page.title,
                "slide_type": page.slide_type,
                "template_requirement": truncate_text(page.template_requirement, 700),
                "slots": page.slots.model_dump(),
            },
            "rule_warnings": rule_warnings,
            "evidence": [
                {
                    "file": chunk.file,
                    "location": chunk.location,
                    "kind": chunk.kind,
                    "text": truncate_text(chunk.text, self.max_chars_each),
                }
                for chunk in evidence[: self.max_chunks]
            ],
            "schema": {
                "status": "pass|revised|needs_review",
                "revised_slots": "optional slots object",
                "warnings": ["remaining issues"],
            },
        }
        return [
            {
                "role": "system",
                "content": (
                    "你是投融资材料内容审阅 agent。只根据 evidence 校验和修订 page.slots，不能编造资料中没有的事实。"
                    "重点检查数字、日期、金额、股权比例、来源口径、重复内容，以及是否回答模板要求。"
                    "如需要修订，输出 status='revised' 和 revised_slots；否则输出 pass 或 needs_review。只输出 JSON。"
                ),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def _apply_revised_slots(self, page: PagePlan, slots_data: dict[str, Any]) -> None:
        current = page.slots.model_dump()
        current.update({key: value for key, value in slots_data.items() if key in current})
        page.slots = SlideSlots(**current)

    def _apply_sic_penetration_fact(self, content_plan: ContentPlan, chunks: list[ParsedChunk]) -> None:
        fact = self._sic_penetration_fact(chunks)
        if not fact:
            return

        def fix_text(text: str) -> str:
            if not text or ("SiC" not in text and "渗透率" not in text):
                return text
            text = re.sub(r"预计?2028年[^。；;\n]{0,40}?50%", "预计2029年SiC器件渗透率达到60%", text)
            text = re.sub(r"2028年SiC器件渗透率[^。；;\n]{0,30}?50%", "2029年SiC器件渗透率达到60%", text)
            text = re.sub(r"2028年[^。；;\n]{0,20}?SiC[^。；;\n]{0,30}?50%", "2029年SiC器件渗透率达到60%", text)
            text = re.sub(r"2026年[^。；;\n]{0,20}?SiC[^。；;\n]{0,30}?50%", "2029年SiC器件渗透率达到60%", text)
            if "SiC" in text and "渗透率" in text and "2029" not in text and "60%" not in text:
                text = text.rstrip("。") + f"。{fact}。"
            return text

        for page in content_plan.slides:
            combined = self._page_text(page)
            if "SiC" not in combined and "渗透率" not in combined:
                continue
            page.slots.body = fix_text(page.slots.body)
            page.slots.bullets = [fix_text(item) for item in page.slots.bullets]

    def _sic_penetration_fact(self, chunks: list[ParsedChunk]) -> str:
        for chunk in chunks:
            text = re.sub(r"\s+", " ", f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}")
            if "SiC" not in text or "渗透率" not in text:
                continue
            if all(item in text for item in ["2025", "2029", "15%", "60%"]):
                return "SiC器件渗透率预计由2025年的15%提升至2029年的60%，800V平台占比提升将带动AMB材料需求增长"
        return ""

    def _page_text(self, page: PagePlan) -> str:
        parts = [page.title, page.slots.title, page.slots.subtitle, *page.slots.bullets, page.slots.body]
        for row in page.slots.table_rows:
            parts.extend(str(cell) for cell in row)
        for table in page.slots.extra_tables:
            parts.append(str(table.get("title", "")))
            for row in table.get("rows", []):
                parts.extend(str(cell) for cell in row)
        return "\n".join(str(part) for part in parts if str(part).strip())
