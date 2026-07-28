from __future__ import annotations

import re
from copy import deepcopy

from src.models import ContentPlan, ParsedChunk, SlideSlots
from src.utils import truncate_text


class FactCheckAgent:
    """Rule-based fact checker for high-risk omissions.

    This agent does not call an LLM. It checks whether a page says the material is
    missing while the parsed source package contains obvious evidence.
    """

    GROUPS: dict[str, list[str]] = {
        "qualification": ["荣誉", "资质", "证书", "认证", "高新技术", "专精特新", "ISO", "IATF"],
        "patent_ip": ["专利", "授权专利", "发明专利", "知识产权", "软件著作权", "软著"],
        "equity_structure": ["股东", "持股", "股权", "融资", "注册资本", "实际控制人", "控股股东"],
        "timeline": ["历史沿革", "发展历程", "成立", "设立", "变更", "增资", "股权转让", "投产", "量产"],
        "financial_table": ["资产负债表", "利润表", "营业收入", "净利润", "资产总计", "负债合计", "所有者权益"],
    }

    MISSING_WORDS = ["未披露", "暂无", "未提供", "资料缺失", "资料未明确", "无相关披露"]

    def review(self, content_plan: ContentPlan, chunks: list[ParsedChunk]) -> ContentPlan:
        checked = deepcopy(content_plan)
        for slide in checked.slides:
            if slide.layout.preserve_template:
                continue
            keywords = self._keywords_for_slide(slide.slide_type, slide.title, slide.template_requirement)
            if not keywords:
                continue
            evidence = self._evidence(chunks, keywords, limit=8)
            if not evidence:
                continue
            if self._has_structured_content(slide.slots):
                continue
            current_text = self._slide_text(slide.slots)
            if self._looks_missing(current_text) or self._is_too_thin(slide.slots):
                self._patch_slide(slide.slots, slide.slide_type, evidence)
                slide.warnings.append("事实校验 Agent：资料中检索到相关依据，已补充/校正该页候选内容，需人工复核。")
            elif any(word in current_text for word in self.MISSING_WORDS):
                slide.warnings.append("事实校验 Agent：正文中仍含“未披露/暂无”等表述，但资料中存在相关候选依据，请复核口径。")
        return checked

    def _keywords_for_slide(self, slide_type: str, title: str, requirement: str) -> list[str]:
        if slide_type in self.GROUPS:
            return self.GROUPS[slide_type]
        text = f"{title}\n{requirement}"
        strong_routes = {
            "qualification": ["荣誉", "资质", "证书", "认证", "高新技术", "专精特新"],
            "patent_ip": ["专利清单", "授权专利", "专利情况", "知识产权", "软件著作权", "软著", "发明专利"],
            "equity_structure": ["股权结构", "股权架构", "股东结构", "主要股东", "实际控制人", "控股股东", "关联方"],
            "timeline": ["历史沿革", "发展历程", "公司历程"],
            "financial_table": ["资产负债表", "利润表", "财务报表"],
        }
        for group, triggers in strong_routes.items():
            if any(word in text for word in triggers):
                return self.GROUPS[group]
        return []

    def _evidence(self, chunks: list[ParsedChunk], keywords: list[str], limit: int) -> list[tuple[ParsedChunk, str]]:
        rows: list[tuple[int, ParsedChunk, str]] = []
        for idx, chunk in enumerate(chunks):
            text = f"{chunk.file} {chunk.location}\n{chunk.text}"
            score = sum(1 for word in keywords if word.lower() in text.lower())
            if score <= 0:
                continue
            snippet = self._best_snippet(chunk.text, keywords)
            if snippet:
                rows.append((score * 1000 - idx, chunk, snippet))
        return [(chunk, snippet) for _, chunk, snippet in sorted(rows, key=lambda item: item[0], reverse=True)[:limit]]

    def _best_snippet(self, text: str, keywords: list[str]) -> str:
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
        for line in lines:
            if 4 <= len(line) <= 180 and any(word.lower() in line.lower() for word in keywords):
                return line
        compact = re.sub(r"\s+", " ", text).strip()
        for word in keywords:
            idx = compact.lower().find(word.lower())
            if idx >= 0:
                start = max(0, idx - 60)
                return compact[start : start + 180]
        return ""

    def _slide_text(self, slots: SlideSlots) -> str:
        table_text = "\n".join(" ".join(map(str, row)) for row in slots.table_rows)
        extra_text = "\n".join(str(table.get("title", "")) for table in slots.extra_tables)
        return "\n".join([slots.title, slots.subtitle, *slots.bullets, slots.body, table_text, extra_text])

    def _looks_missing(self, text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        return any(word in compact for word in self.MISSING_WORDS)

    def _is_too_thin(self, slots: SlideSlots) -> bool:
        content_len = len("".join(slots.bullets)) + len(slots.body)
        return content_len < 80 and not slots.table_rows and not slots.extra_tables

    def _has_structured_content(self, slots: SlideSlots) -> bool:
        if slots.extra_tables:
            return True
        if not slots.table_rows or len(slots.table_rows) <= 1:
            return False
        data_rows = slots.table_rows[1:]
        return any(any(str(cell).strip() for cell in row) for row in data_rows)

    def _patch_slide(self, slots: SlideSlots, slide_type: str, evidence: list[tuple[ParsedChunk, str]]) -> None:
        bullets = [self._evidence_bullet(chunk, snippet, slide_type) for chunk, snippet in evidence[:6]]
        if bullets:
            slots.bullets = self._merge_unique(slots.bullets, bullets, limit=8)
        if slide_type == "qualification":
            rows = [["荣誉/资质/证书", "内容摘要"]]
            for chunk, snippet in evidence[:10]:
                rows.append([self._label_from_snippet(snippet), truncate_text(snippet, 120)])
            slots.table_rows = rows
        if not slots.body or self._looks_missing(slots.body):
            detail = "；".join(truncate_text(snippet, 90) for _, snippet in evidence[:5])
            slots.body = f"事实校验 Agent 在资料包中检索到与本页主题相关的依据：{detail}。建议在审阅稿中以资料原文为准继续核对完整口径。"

    def _merge_unique(self, existing: list[str], new_items: list[str], limit: int) -> list[str]:
        seen: set[str] = set()
        merged: list[str] = []
        for item in [*existing, *new_items]:
            key = re.sub(r"\s+", "", item)
            if key and key not in seen:
                seen.add(key)
                merged.append(item)
        return merged[:limit]

    def _evidence_bullet(self, chunk: ParsedChunk, snippet: str, slide_type: str) -> str:
        if slide_type == "qualification":
            return truncate_text(f"资料中可识别到相关荣誉或资质信息：{snippet}。建议在本页按资质名称、有效期/取得时间、证书或认定内容进行结构化披露。", 150)
        location = f"{chunk.file} {chunk.location}".strip()
        return truncate_text(f"资料依据显示：{snippet}。该信息来自{location}，建议结合本页模板要求进一步核对字段口径后写入。", 150)

    def _label_from_snippet(self, snippet: str) -> str:
        clean = re.sub(r"\s+", " ", snippet).strip()
        for word in self.GROUPS["qualification"]:
            if word.lower() in clean.lower():
                return truncate_text(clean, 42)
        return truncate_text(clean, 42)
