from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from src.models import ParsedChunk, SlideRequirement
from src.structured_facts import build_structured_facts
from src.utils import truncate_text


FACT_GROUPS: dict[str, list[str]] = {
    "company": ["公司名称", "统一社会信用代码", "成立", "设立", "主营业务", "公司简介"],
    "business": ["主营业务", "产品", "技术", "材料", "工艺", "量产", "投产", "达产", "产能"],
    "products": ["产品", "AMB", "DBC", "陶瓷", "基板", "衬底", "覆铜", "氮化硅", "氧化铝"],
    "customers": ["客户", "前五大客户", "销售", "终端", "供货", "定点", "中车", "比亚迪", "小米", "ABB"],
    "financing": ["融资", "投资方", "投资人", "出资额", "估值", "增资"],
    "shareholders": ["股东", "持股", "股权结构", "实际控制人", "控股股东"],
    "financial": ["资产负债表", "利润表", "营业收入", "净利润", "资产总计", "负债合计", "所有者权益"],
    "qualification": ["荣誉", "资质", "证书", "认证", "高新技术", "专精特新", "企业研究院", "研发中心"],
    "patent_ip": ["专利", "发明专利", "实用新型", "软件著作权", "知识产权"],
    "employees": ["员工", "人员", "研发人员", "学历", "社保", "花名册"],
    "market": ["市场", "行业", "应用场景", "市占率", "竞争", "新能源", "光伏", "风电", "储能"],
    "timeline": ["公司历程", "发展历程", "历史沿革", "产品上市", "验证通过", "投产", "达产", "供货"],
}


SOURCE_STRENGTH = {
    "audit": 28,
    "financial": 24,
    "excel": 16,
    "pdf": 10,
    "docx": 8,
    "image": 6,
}


def build_evidence_memory(chunks: list[ParsedChunk]) -> dict[str, Any]:
    entries = []
    for idx, chunk in enumerate(chunks, start=1):
        entries.append(
            {
                "id": f"E{idx:05d}",
                "file": chunk.file,
                "location": chunk.location,
                "kind": chunk.kind,
                "tags": chunk.tags,
                "source_strength": _source_strength(chunk),
                "summary": truncate_text(chunk.summary or chunk.text, 360),
                "text_preview": truncate_text(chunk.text, 900),
            }
        )
    return {
        "description": "检索式 memory：保留原始资料切片、OCR文本、表格与图片位置，按页生成时再检索证据。",
        "entry_count": len(entries),
        "entries": entries,
    }


def build_facts_memory(chunks: list[ParsedChunk], max_items_per_group: int = 40) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    structured = build_structured_facts(chunks)
    for chunk in chunks:
        text = f"{chunk.file} {chunk.location}\n{chunk.text}"
        for group, keywords in FACT_GROUPS.items():
            if not _contains_any(text, keywords):
                continue
            for line in _candidate_lines(chunk.text, keywords):
                key = (group, re.sub(r"\W+", "", line.lower())[:80])
                if key in seen:
                    continue
                seen.add(key)
                grouped[group].append(
                    {
                        "fact": truncate_text(line, 220),
                        "file": chunk.file,
                        "location": chunk.location,
                        "source_strength": _source_strength(chunk),
                        "kind": chunk.kind,
                        "tags": chunk.tags,
                    }
                )
                if len(grouped[group]) >= max_items_per_group:
                    break
    return {
        "description": "长期事实库 memory：把资料整理为公司、业务、产品、客户、融资、股东、财务、荣誉等结构化候选事实；硬事实仍需回到 evidence memory 核验。",
        "groups": {group: _sort_facts(items) for group, items in grouped.items()},
        "structured_facts": structured,
    }


def build_template_memory(requirements: list[SlideRequirement]) -> dict[str, Any]:
    pages = []
    type_counts: dict[str, int] = defaultdict(int)
    for req in requirements:
        type_counts[req.slide_type] += 1
        pages.append(
            {
                "slide_number": req.slide_number,
                "title": req.title,
                "slide_type": req.slide_type,
                "requirement": truncate_text(req.requirement, 600),
                "has_table": bool(req.table_blueprints),
                "table_count": len(req.table_blueprints),
                "template_texts": [truncate_text(text, 180) for text in req.template_texts[:8]],
            }
        )
    return {
        "description": "模板 memory：记录每页标题、页面类型、表格结构和模板要求。PPT生成时保留蓝色横线及以上区域，大标题页保留原模板。",
        "page_count": len(pages),
        "slide_type_counts": dict(type_counts),
        "protected_rules": [
            "蓝色横线及以上区域保留",
            "logo、左上角标题、页眉横线保留",
            "大标题页保留原模板风格，只替换必要标题/日期等封面信息",
            "正文区域中的示例文字和示例图片可清理",
            "模板表格若是待填表格则保留结构并填充",
        ],
        "pages": pages,
    }


def memory_chunks(facts_memory: dict[str, Any], template_memory: dict[str, Any]) -> list[ParsedChunk]:
    chunks: list[ParsedChunk] = []
    structured = facts_memory.get("structured_facts", {})
    for group, facts in structured.items():
        if group == "description" or not facts:
            continue
        text = _structured_facts_text(group, facts)
        chunks.append(
            ParsedChunk(
                file=f"memory://structured_facts/{group}",
                kind="memory",
                location=group,
                text=text,
                summary=truncate_text(text, 700),
                tags=["memory", "structured_facts", group],
            )
        )
    for group, facts in facts_memory.get("groups", {}).items():
        if not facts:
            continue
        text = "\n".join(f"- {item.get('fact', '')}" for item in facts[:30])
        chunks.append(
            ParsedChunk(
                file=f"memory://facts/{group}",
                kind="memory",
                location=group,
                text=text,
                summary=truncate_text(text, 500),
                tags=["memory", "facts", group],
            )
        )
    template_text = "\n".join(
        f"{page.get('slide_number')}. {page.get('title')} [{page.get('slide_type')}] {page.get('requirement')}"
        for page in template_memory.get("pages", [])
    )
    chunks.append(
        ParsedChunk(
            file="memory://template",
            kind="memory",
            location="template",
            text=template_text,
            summary=truncate_text(template_text, 800),
            tags=["memory", "template"],
        )
    )
    return chunks


def _structured_facts_text(group: str, facts: list[dict[str, Any]]) -> str:
    lines = []
    for item in facts[:80]:
        if group == "qualification_facts":
            lines.append(
                " | ".join(
                    [
                        f"type={item.get('type', '')}",
                        f"name={item.get('name', '')}",
                        f"level={item.get('level', '')}",
                        f"subject={item.get('subject', '')}",
                        f"obtained_date={item.get('obtained_date', '')}",
                        f"valid_until={item.get('valid_until', '')}",
                        f"certificate_no={item.get('certificate_no', '')}",
                        f"source={item.get('source_file', '')} {item.get('source_location', '')}",
                    ]
                )
            )
        elif group == "timeline_events":
            lines.append(
                " | ".join(
                    [
                        f"year={item.get('year', '')}",
                        f"event={item.get('event', '')}",
                        f"category={item.get('category', '')}",
                        f"source={item.get('source_file', '')} {item.get('source_location', '')}",
                    ]
                )
            )
        else:
            lines.append(" | ".join(f"{key}={value}" for key, value in item.items()))
    return "\n".join(lines)


def build_agent_run_plan() -> dict[str, Any]:
    return {
        "mode": "first_version_zip_and_template_together",
        "inputs": ["materials.zip", "template.pptx"],
        "agents": [
            {"name": "MainAgent", "role": "任务调度"},
            {"name": "EvidenceAgent", "role": "按页找证据"},
            {"name": "StructuredFactsAgent", "role": "抽取资质、时间轴、股东和财务等结构化事实"},
            {"name": "VisualEvidenceAgent", "role": "结构化理解图片/PDF截图、图表、流程图和结构图证据"},
            {"name": "ReviewAgent", "role": "审 Word / page_plan"},
            {"name": "TemplateAgent", "role": "理解模板"},
            {"name": "PPTAgent", "role": "排版生成"},
            {"name": "LayoutGuard", "role": "规则校验"},
        ],
        "skills": [
            "资料解析与 OCR",
            "结构化事实抽取",
            "资料检索与事实库",
            "Word 审阅稿生成",
            "内容校验/事实校验",
            "模板理解",
            "PPT 生成/排版",
        ],
        "ppt_strategy": {
            "section_pages": "保留原模板",
            "table_pages": "优先替换模板表格",
            "timeline_pages": "按模板时间轴风格重绘",
            "normal_pages": "清空正文区域后重新排版",
        },
    }


def _candidate_lines(text: str, keywords: list[str]) -> list[str]:
    lines = []
    for raw in re.split(r"[\n\r]+|(?<=。)|(?<=；)", text):
        line = re.sub(r"\s+", " ", raw).strip(" \t|-:：;；,，。")
        if not 4 <= len(line) <= 260:
            continue
        if _contains_any(line, keywords):
            lines.append(line)
    return lines[:18]


def _contains_any(text: str, words: list[str]) -> bool:
    lower = text.lower()
    return any(word.lower() in lower for word in words)


def _source_strength(chunk: ParsedChunk) -> int:
    score = 0
    for tag in chunk.tags:
        score += SOURCE_STRENGTH.get(tag, 0)
    score += SOURCE_STRENGTH.get(chunk.kind, 0)
    text = f"{chunk.file} {chunk.location}"
    if any(word in text for word in ["审计", "财务报表", "股东名册", "工商", "证书", "荣誉", "资质"]):
        score += 16
    if any(word in text for word in ["尽调材料摘要", "摘要", "BP", "商业计划书", "访谈"]):
        score -= 4
    return score


def _sort_facts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda item: int(item.get("source_strength", 0)), reverse=True)
