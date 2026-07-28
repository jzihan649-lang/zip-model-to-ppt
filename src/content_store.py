from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from src.models import ParsedChunk, SlideRequirement
from src.utils import truncate_text


SLIDE_TYPE_KEYWORDS: dict[str, list[str]] = {
    "cover": ["投资建议书", "第x轮", "xxxx年xx月", "xx公司"],
    "declaration": ["声明", "郑重承诺", "投资经理", "保证做到"],
    "toc": ["目录", "目  录", "contents"],
    "photo_page": ["照片", "现场", "尽调照片", "访谈照片"],
    "section_divider": ["一、", "二、", "三、", "四、", "五、", "六、", "基本情况", "财务情况"],
    "financial_table": ["财务", "收入", "利润", "现金流", "资产负债", "报表", "审计", "成本", "毛利"],
    "equity_structure": ["股权", "股东", "持股", "融资", "估值", "注册资本", "实际控制人", "控股股东", "关联方"],
    "timeline": ["历程", "沿革", "发展历程", "历史沿革", "公司历程"],
    "team": ["团队", "人员", "简历", "核心管理", "技术人员", "董监高"],
    "market_analysis": ["行业", "市场", "竞争", "格局", "趋势", "空间"],
    "risk_checklist": ["核对表", "风险", "附件", "投资方案要素"],
    "organization": ["组织", "架构", "部门"],
    "esg": ["ESG", "环保", "安全", "社会责任"],
}

TYPE_TAG_WEIGHTS: dict[str, dict[str, int]] = {
    "cover": {"pdf": 2},
    "declaration": {"pdf": 1, "docx": 1},
    "financial_table": {"excel": 12, "financial": 12, "audit": 8, "pdf": 2},
    "equity_structure": {"equity": 18, "excel": 14, "registration": 8, "pdf": 2},
    "photo_page": {"image": 16, "photo": 10},
    "organization": {"image": 10, "organization": 12},
    "timeline": {"history": 10, "registration": 6, "pdf": 3},
    "team": {"team": 10, "interview": 6, "pdf": 3, "docx": 2},
    "market_analysis": {"market": 10, "interview": 6, "pdf": 3, "docx": 3},
    "esg": {"esg": 10, "employee": 4, "pdf": 2},
    "risk_checklist": {"equity": 4, "financial": 4, "pdf": 2, "excel": 2},
}

SLIDE_TYPE_KEYWORDS["qualification"] = [
    "荣誉",
    "资质",
    "证书",
    "认证",
    "高新技术",
    "专精特新",
    "ISO",
    "知识产权",
    "专利",
]
TYPE_TAG_WEIGHTS["qualification"] = {"qualification": 18, "pdf": 4, "docx": 4, "image": 3, "excel": 2}
SLIDE_TYPE_KEYWORDS["patent_ip"] = [
    "\u4e13\u5229\u6e05\u5355",
    "\u6388\u6743\u4e13\u5229",
    "\u4e13\u5229\u60c5\u51b5",
    "\u77e5\u8bc6\u4ea7\u6743",
    "\u8f6f\u4ef6\u8457\u4f5c\u6743",
    "\u8f6f\u8457",
    "\u53d1\u660e\u4e13\u5229",
]
TYPE_TAG_WEIGHTS["patent_ip"] = {"qualification": 10, "excel": 10, "pdf": 4, "docx": 3}
SLIDE_TYPE_KEYWORDS["equity_structure"] = [
    "\u80a1\u6743\u7ed3\u6784",
    "\u80a1\u6743\u67b6\u6784",
    "\u80a1\u4e1c\u7ed3\u6784",
    "\u80a1\u6743\u7ed3\u6784\u53d8\u5316",
    "\u4e3b\u8981\u80a1\u4e1c",
    "\u5b9e\u9645\u63a7\u5236\u4eba",
    "\u63a7\u80a1\u80a1\u4e1c",
    "\u5173\u8054\u65b9",
]
SLIDE_TYPE_KEYWORDS["qualification"] = [
    "\u8363\u8a89",
    "\u8d44\u8d28",
    "\u8bc1\u4e66",
    "\u8ba4\u8bc1",
    "\u9ad8\u65b0\u6280\u672f",
    "\u4e13\u7cbe\u7279\u65b0",
    "\u4f01\u4e1a\u7814\u53d1\u4e2d\u5fc3",
    "\u521b\u65b0\u6210\u679c",
    "ISO",
]


def enrich_chunks(chunks: list[ParsedChunk]) -> list[ParsedChunk]:
    enriched: list[ParsedChunk] = []
    for chunk in chunks:
        tags = sorted(set(chunk.tags) | set(_infer_tags(chunk)))
        enriched.append(
            ParsedChunk(
                file=chunk.file,
                kind=chunk.kind,
                location=chunk.location,
                text=chunk.text,
                sources=chunk.sources,
                tags=tags,
                summary=_make_summary(chunk.text),
            )
        )
    return enriched


def classify_slide(title: str, requirement: str, placeholders: list[str] | None = None) -> str:
    text = f"{title}\n{requirement}\n{' '.join(placeholders or [])}".lower()
    normalized = re.sub(r"\s+", "", text)

    if _is_cover_like(title, requirement):
        return "cover"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["declaration"]):
        return "declaration"
    # Only treat a page as TOC when the title/text is actually a directory page.
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["toc"]):
        return "toc"
    if _is_section_divider_like(title, requirement):
        return "section_divider"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["photo_page"]):
        return "photo_page"
    if _is_major_restructuring_page(title, requirement, placeholders):
        return "normal_bullet"
    if _is_technology_content_page(normalized):
        return "normal_bullet"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["financial_table"]):
        return "financial_table"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["timeline"]):
        return "timeline"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["risk_checklist"]):
        return "risk_checklist"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["equity_structure"]):
        return "equity_structure"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["patent_ip"]):
        return "patent_ip"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["qualification"]):
        return "qualification"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["organization"]) and not _is_technology_content_page(normalized):
        return "organization"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["team"]):
        return "team"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["market_analysis"]):
        return "market_analysis"
    if _contains_any(normalized, SLIDE_TYPE_KEYWORDS["esg"]):
        return "esg"
    return "normal_bullet"


def _is_major_restructuring_page(title: str, requirement: str, placeholders: list[str] | None = None) -> bool:
    heading_text = re.sub(r"\s+", "", f"{title}{' '.join(placeholders or [])}")
    requirement_text = re.sub(r"\s+", "", requirement)
    if any(word in heading_text for word in ["新增重大资产重组", "重大资产重组（如有）", "资产重大重组（如有）"]):
        return True
    return "新增重大资产重组" in requirement_text and not any(word in requirement_text for word in ["发展历程", "里程碑", "历史沿革"])


def _is_technology_content_page(normalized: str) -> bool:
    positive = ["技术研发突破", "技术研发", "技术突破", "核心技术", "研发能力", "产品技术", "产品与技术"]
    if not any(word in normalized for word in positive):
        return False
    return not any(word in normalized for word in ["组织架构变化", "组织结构变化", "组织架构图"])


def select_relevant_chunks(
    requirement: SlideRequirement,
    chunks: list[ParsedChunk],
    max_chunks: int = 12,
    max_chars_each: int = 1600,
) -> list[ParsedChunk]:
    if requirement.slide_type == "toc":
        max_chunks = min(max_chunks, 2)

    query = f"{requirement.title}\n{requirement.requirement}"
    tokens = _tokens(query)
    type_weights = TYPE_TAG_WEIGHTS.get(requirement.slide_type, {})

    scored: list[tuple[int, int, ParsedChunk]] = []
    for idx, chunk in enumerate(chunks):
        score = _text_score(tokens, chunk)
        score += sum(type_weights.get(tag, 0) for tag in chunk.tags)
        score += _filename_score(requirement, chunk)
        score += _special_route_score(requirement, chunk)
        if requirement.title and requirement.title in chunk.text:
            score += 5
        scored.append((score, -idx, chunk))

    selected = [chunk for score, _, chunk in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True) if score > 0]
    if len(selected) < max_chunks:
        seen = {(c.file, c.location) for c in selected}
        selected.extend(c for _, _, c in scored if (c.file, c.location) not in seen)

    return [_compact_chunk(chunk, max_chars_each) for chunk in selected[:max_chunks]]


def _compact_chunk(chunk: ParsedChunk, max_chars_each: int) -> ParsedChunk:
    is_table = chunk.kind == "excel" or "excel" in chunk.tags
    is_structured_history = "history" in chunk.tags and any(
        word in chunk.text for word in ["公司历程", "发展历程", "产品价值阶段", "企业价值阶段", "资本价值阶段"]
    )
    source_text = chunk.text if is_table or is_structured_history else (chunk.summary or chunk.text)
    if (is_table or is_structured_history) and len(source_text) > max_chars_each:
        source_text = source_text[: max_chars_each - 3].rstrip() + "..."
    elif not (is_table or is_structured_history):
        source_text = truncate_text(source_text, max_chars_each)
    return ParsedChunk(
        file=chunk.file,
        kind=chunk.kind,
        location=chunk.location,
        text=source_text,
        sources=chunk.sources,
        tags=chunk.tags,
        summary=chunk.summary,
    )


def _infer_tags(chunk: ParsedChunk) -> list[str]:
    file_text = f"{chunk.file} {chunk.location} {chunk.text[:500]}".lower()
    path = Path(chunk.file)
    tags = [chunk.kind, path.suffix.lower().lstrip(".")]
    rules = {
        "financial": ["财务", "审计", "报表", "收入", "利润", "现金流", "资产负债", "毛利", "成本"],
        "audit": ["审计", "合并报表"],
        "equity": ["股权", "股东", "持股", "融资", "估值", "注册资本", "股权沿革", "主要股东", "实际控制人", "控股股东", "关联方", "股东名册", "历史融资"],
        "registration": ["工商", "登记", "章程", "营业执照"],
        "organization": ["组织", "架构", "部门"],
        "photo": ["照片", "现场", "访谈"],
        "history": ["历史", "沿革", "历程", "成立", "变更"],
        "team": ["团队", "人员", "简历", "董事", "总经理", "技术人员", "董监高"],
        "market": ["市场", "行业", "竞争", "客户", "供应商", "趋势"],
        "interview": ["访谈", "调研"],
        "employee": ["员工", "人力", "劳动"],
        "esg": ["环保", "安全", "ehs", "esg"],
    }
    rules["qualification"] = ["荣誉", "资质", "证书", "认证", "高新技术", "专精特新", "ISO", "知识产权", "专利", "质量管理体系", "IATF", "著作权"]
    for tag, words in rules.items():
        if any(word.lower() in file_text for word in words):
            tags.append(tag)
    return tags


def _make_summary(text: str, max_chars: int = 700) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return truncate_text(compact, max_chars)


def _text_score(tokens: list[str], chunk: ParsedChunk) -> int:
    if not tokens:
        return 0
    text_tokens = Counter(_tokens(f"{chunk.file} {chunk.location} {chunk.text[:1500]}"))
    return sum(text_tokens.get(token, 0) for token in tokens)


def _filename_score(requirement: SlideRequirement, chunk: ParsedChunk) -> int:
    haystack = f"{chunk.file} {chunk.location}".lower()
    score = 0
    for word in _tokens(requirement.title.lower()):
        if word in haystack:
            score += 4
    if requirement.slide_type == "qualification":
        preferred = ["荣誉", "资质", "证书", "认证", "高新技术企业", "专精特新", "知识产权", "专利", "ISO", "IATF", "质量管理体系"]
        score += sum(22 for word in preferred if word.lower() in haystack)
        if chunk.kind == "image":
            score += 8
        if any(word in haystack for word in ["资料清单", "销售合同", "采购合同", "财务报表", "股东名册"]):
            score -= 18
    return score


def _special_route_score(requirement: SlideRequirement, chunk: ParsedChunk) -> int:
    haystack = f"{chunk.file} {chunk.location} {chunk.text[:1000]}".lower()
    score = 0
    if requirement.slide_type == "equity_structure":
        preferred = ["股东名册", "历史融资", "股权沿革", "主要股东", "实际控制人", "控股股东", "关联方"]
        score += sum(18 for word in preferred if word.lower() in haystack)
        strong_preferred = ["股东名册", "历史融资情况", "股权沿革"]
        score += sum(28 for word in strong_preferred if word.lower() in haystack)
        if chunk.kind == "excel":
            score += 10
        if "资料清单" in haystack:
            score -= 40
        if "对外投资和担保" in haystack and "股东名册" not in haystack:
            score -= 12
        noisy_contract_words = ["销售合同", "采购合同", "物料框架", "诚信自律", "质量保证期", "订单"]
        if any(word in haystack for word in noisy_contract_words):
            score -= 30
    elif requirement.slide_type == "timeline":
        preferred = [
            "历史沿革",
            "历史融资情况",
            "发展历程",
            "公司历程",
            "产品价值阶段",
            "企业价值阶段",
            "资本价值阶段",
            "融资",
            "投资方",
            "产品上市",
            "验证通过",
            "小批量供货",
            "爬坡供货",
            "工厂建成",
            "工厂投产",
            "工厂达产",
            "专精特新",
            "高新技术企业",
            "专利",
        ]
        score += sum(20 for word in preferred if word.lower() in haystack)
        if any(word in haystack for word in ["bp", "商业计划书", "公司历程", "发展历程", "产品上市", "验证通过", "投产", "达产", "客户", "产能"]):
            score += 45
        if "历史融资情况" in haystack:
            score += 12
        if any(word in haystack for word in ["股权沿革", "股权转让", "股权变更", "股东名册"]):
            score -= 25
        if "资料清单" in haystack:
            score -= 35
    elif requirement.slide_type == "cover":
        if any(word in haystack for word in ["商业计划书", "bp", "投资建议书", "公司简介", "项目简介"]):
            score += 8
    elif requirement.slide_type == "declaration":
        if any(word in haystack for word in ["投资经理", "声明", "承诺"]):
            score += 8
    elif requirement.slide_type == "financial_table":
        preferred = ["合并资产负债表", "资产负债表", "合并利润表", "利润表", "审计报告", "财务合并报表"]
        score += sum(24 for word in preferred if word.lower() in haystack)
        annual_reports = ["财务合并报表202312", "财务合并报表202412", "财务合并报表202512"]
        score += sum(36 for word in annual_reports if word.lower() in haystack)
        if "财务合并报表202602" in haystack:
            score += 6
        if any(word in haystack for word in ["应收账款账龄", "应付账款账龄", "其他应付款对手方", "销售前五大", "采购前五大"]):
            score -= 24
        if any(word in haystack for word in ["工商登记档案", "股东名册", "销售合同", "采购合同"]):
            score -= 35
    return score


def _is_cover_like(title: str, requirement: str) -> bool:
    text = re.sub(r"\s+", "", f"{title}\n{requirement}".lower())
    has_cover_word = "投资建议书" in text or "第x轮" in text or "xxxx年xx月" in text
    short_page = len(text) <= 80
    return has_cover_word and short_page


def _is_section_divider_like(title: str, requirement: str) -> bool:
    compact_title = re.sub(r"\s+", "", title.strip())
    if re.fullmatch(r"[一二三四五六七八九十]+[、.．].{1,12}", compact_title):
        return True
    compact_requirement = re.sub(r"\s+", "", requirement.strip())
    return compact_title in {"一、基本情况", "二、上轮投资预期与实现情况", "三、产品与技术", "四、行业与市场", "五、财务情况", "六、其他", "七、投资方案及风险分析"} and compact_requirement.startswith(compact_title)


def _contains_any(text: str, words: list[str]) -> bool:
    return any(word.lower().replace(" ", "") in text for word in words)


def _tokens(text: str) -> list[str]:
    parts = re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z0-9_.%-]{2,}", text.lower())
    return [part for part in parts if len(part) >= 2]
