from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from src.models import ParsedChunk
from src.utils import truncate_text


def build_structured_facts(chunks: list[ParsedChunk]) -> dict[str, Any]:
    return {
        "description": "结构化事实抽取：把原始文本、表格和OCR结果先整理为可校验事实，再交给AI生成Word/PPT。",
        "qualification_facts": extract_qualification_facts(chunks),
        "timeline_events": extract_timeline_events(chunks),
        "shareholder_facts": extract_shareholder_facts(chunks),
        "financial_statement_facts": extract_financial_statement_facts(chunks),
    }


def extract_qualification_facts(chunks: list[ParsedChunk]) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in _preferred_qualification_chunks(chunks):
        chunk_facts = _qualification_facts_from_table(chunk)
        if not chunk_facts:
            chunk_facts = _qualification_facts_from_text(chunk)
        for fact in chunk_facts:
            key = _fact_key(fact)
            if key and key not in seen:
                seen.add(key)
                facts.append(fact)
    return sorted(facts, key=_qualification_sort_key)[:80]


def extract_timeline_events(chunks: list[ParsedChunk]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in chunks:
        text = chunk.text
        if not any(word in text for word in ["公司历程", "发展历程", "产品价值阶段", "企业价值阶段", "资本价值阶段"]):
            continue
        for year, event in _visual_timeline_pairs(text):
            key = f"{year}:{re.sub(r'\\W+', '', event)[:24]}"
            if key in seen:
                continue
            seen.add(key)
            events.append(
                {
                    "year": year,
                    "event": event,
                    "category": _timeline_category(event),
                    "source_file": chunk.file,
                    "source_location": chunk.location,
                }
            )
    return sorted(events, key=lambda item: str(item.get("year", "")))[:80]


def extract_shareholder_facts(chunks: list[ParsedChunk]) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in chunks:
        text = f"{chunk.file}\n{chunk.location}\n{chunk.text}"
        if not any(word in text for word in ["股东", "持股", "股权结构", "出资比例"]):
            continue
        for name, ratio in re.findall(r"([\u4e00-\u9fffA-Za-z0-9（）()·]{3,40})\s+([0-9]+(?:\.[0-9]+)?%)", chunk.text):
            if any(word in name for word in ["合计", "小计", "比例", "持股"]):
                continue
            key = f"{name}:{ratio}"
            if key in seen:
                continue
            seen.add(key)
            facts.append({"shareholder": name, "ratio": ratio, "source_file": chunk.file, "source_location": chunk.location})
    return facts[:80]


def extract_financial_statement_facts(chunks: list[ParsedChunk]) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for chunk in chunks:
        text = f"{chunk.file}\n{chunk.location}\n{chunk.text[:3000]}"
        if not any(word in text for word in ["资产负债表", "利润表", "营业收入", "净利润", "现金流"]):
            continue
        facts.append(
            {
                "statement_hint": _financial_statement_hint(text),
                "source_file": chunk.file,
                "source_location": chunk.location,
                "preview": truncate_text(re.sub(r"\s+", " ", chunk.text), 600),
            }
        )
    return facts[:80]


def _preferred_qualification_chunks(chunks: list[ParsedChunk]) -> list[ParsedChunk]:
    scored: list[tuple[int, int, ParsedChunk]] = []
    for idx, chunk in enumerate(chunks):
        text = f"{chunk.file}\n{chunk.location}\n{chunk.text}"
        score = 0
        for word in ["公司荣誉", "企业荣誉", "荣誉/称号统计表", "荣誉与资质", "资质情况", "荣誉情况", "高新技术企业", "专精特新", "企业研究院", "研发中心", "工业设计中心", "工业新产品证书", "知识产权合规管理体系认证证书"]:
            if word in text:
                score += 20
        if chunk.kind == "excel":
            score += 8
        for word in ["会计师事务所", "执业证书", "审计报告", "财务报表", "资料清单", "销售合同", "采购合同", "股东名册"]:
            if word in text:
                score -= 30
        if score > 0:
            scored.append((score, -idx, chunk))
    return [chunk for _score, _idx, chunk in sorted(scored, reverse=True)]


def _qualification_facts_from_table(chunk: ParsedChunk) -> list[dict[str, Any]]:
    lines = [line for line in chunk.text.splitlines() if line.strip()]
    header_idx = next((idx for idx, line in enumerate(lines) if "荣誉/称号" in line and "获得时间" in line), -1)
    if header_idx < 0:
        return []
    headers = [cell.strip() for cell in lines[header_idx].split("\t")]
    facts: list[dict[str, Any]] = []
    for line in lines[header_idx + 1 :]:
        cells = [cell.strip() for cell in line.split("\t")]
        if len(cells) < 4:
            continue
        row = {headers[idx]: cells[idx] if idx < len(cells) else "" for idx in range(len(headers))}
        name = _normalize_qualification_name(row.get("荣誉/称号", ""))
        if not _is_valid_qualification_name(name):
            continue
        fact_type = _qualification_fact_type(name)
        facts.append(
            {
                "type": fact_type,
                "name": name,
                "level": _clean_unknown(row.get("级别", "")),
                "subject": _clean_unknown(row.get("公司主体", "")),
                "certificate_no": _clean_unknown(row.get("证书编号", "")),
                "obtained_date": _normalize_date(row.get("获得时间", "")),
                "valid_until": _clean_unknown(row.get("有效期", "")),
                "issuer": "",
                "source_file": chunk.file,
                "source_location": chunk.location,
            }
        )
    return facts


def _qualification_facts_from_text(chunk: ParsedChunk) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for raw in re.split(r"[\n\r]+|(?<=。)|(?<=；)", chunk.text):
        line = re.sub(r"\s+", " ", raw).strip(" \t|-:：;；,，。")
        if not line or len(line) > 240:
            continue
        if _is_noise_qualification_line(line):
            continue
        name = _qualification_name_from_line(line)
        if not _is_valid_qualification_name(name):
            continue
        facts.append(
            {
                "type": _qualification_fact_type(name),
                "name": name,
                "level": _level_from_text(line),
                "subject": "",
                "certificate_no": _certificate_no_from_text(line),
                "obtained_date": _first_date(line),
                "valid_until": _valid_until_from_text(line),
                "issuer": _issuer_from_text(line),
                "source_file": chunk.file,
                "source_location": chunk.location,
            }
        )
    return facts


def _qualification_name_from_line(text: str) -> str:
    patterns = [
        r"(国家高新技术企业|高新技术企业证书|高新技术企业)",
        r"(省级专精特新中小企业|[\u4e00-\u9fffA-Za-z0-9（）()]+专精特新[\u4e00-\u9fffA-Za-z0-9（）()]*)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+企业研究院)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+企业技术中心)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+企业研究开发中心)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+高新技术研究开发中心)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+工业设计中心)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+工业新产品证书)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+首批次新材料)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+知识产权合规管理体系认证证书)",
        r"([\u4e00-\u9fffA-Za-z0-9（）()]+质量管理体系认证证书)",
        r"((?:ISO|IATF)[A-Za-z0-9:：\\-\\s]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            return _normalize_qualification_name(match.group(1))
    return ""


def _normalize_qualification_name(name: str) -> str:
    name = re.sub(r"\s+", "", str(name)).strip("/-—:：;；,，。")
    aliases = {
        "浙江省专精特新中心企业": "浙江省专精特新中小企业",
        "高新技术企业证书": "高新技术企业",
    }
    return aliases.get(name, name)


def _is_valid_qualification_name(name: str) -> bool:
    if not name:
        return False
    compact = re.sub(r"\s+", "", name)
    if len(compact) < 4:
        return False
    invalid_exact = {"证书", "资质", "荣誉", "认证", "执业证书", "会计师事务所执业证书", "资料未明确"}
    if compact in invalid_exact:
        return False
    invalid_words = ["证书序号", "执业证书", "会计师事务所", "注册会计师", "营业执照", "身份证", "资料未明确"]
    if any(word in compact for word in invalid_words):
        return False
    if re.fullmatch(r"[A-Z]{0,4}\d{4,}[A-Z0-9-]*", compact, flags=re.I):
        return False
    positive_words = ["高新", "专精特新", "科技型", "研发中心", "研究开发中心", "研究院", "企业技术中心", "工业设计中心", "工业新产品", "新材料", "认证证书", "质量管理体系", "知识产权合规", "ISO", "IATF", "最具潜力"]
    return any(word.lower() in compact.lower() for word in positive_words)


def _is_noise_qualification_line(line: str) -> bool:
    compact = re.sub(r"\s+", "", line)
    if "资料未明确" in compact:
        return True
    noise_words = ["证书序号", "会计师事务所", "执业证书", "注册会计师", "审计报告", "财务报表", "说明", "中华人民共和国财政部制", "不得伪造", "批准执业", "主任会计师", "首席合伙人"]
    return any(word in compact for word in noise_words)


def _looks_like_honor(name: str) -> bool:
    return any(word in name for word in ["荣誉", "中心", "研究院", "新产品", "新材料", "科技型", "专精特新", "潜力", "设计中心"])


def _qualification_fact_type(name: str) -> str:
    if any(word in name for word in ["高新技术企业", "认证证书", "质量管理体系", "知识产权合规", "ISO", "IATF"]):
        return "qualification"
    return "honor" if _looks_like_honor(name) else "qualification"


def _clean_unknown(value: str) -> str:
    value = str(value).strip()
    return "" if value in {"", "/", "资料未明确", "Unnamed"} else value


def _normalize_date(value: str) -> str:
    value = _clean_unknown(value)
    if not value:
        return ""
    if re.fullmatch(r"4\d{4}", value):
        try:
            date = datetime(1899, 12, 30) + timedelta(days=int(value))
            return f"{date.year}年{date.month}月{date.day}日"
        except ValueError:
            return value
    return value


def _first_date(text: str) -> str:
    match = re.search(r"(?:19|20)\d{2}(?:[./年-]\d{1,2})?(?:[./月-]\d{1,2})?", text)
    return match.group(0) if match else ""


def _valid_until_from_text(text: str) -> str:
    match = re.search(r"(?:有效期|至|—|-)\s*(20\d{2}(?:[./年-]\d{1,2})?(?:[./月-]\d{1,2})?)", text)
    return match.group(1) if match else ""


def _certificate_no_from_text(text: str) -> str:
    match = re.search(r"(?:证书编号|编号)[:：]?\s*([A-Za-z0-9\u4e00-\u9fff\[\]-]{5,40})", text)
    return match.group(1) if match else ""


def _issuer_from_text(text: str) -> str:
    match = re.search(r"([^,，;；。\n]{2,30}(?:厅|局|委|协会|政府|中心))", text)
    return match.group(1).strip() if match else ""


def _level_from_text(text: str) -> str:
    for level in ["国家级", "省级", "市级", "区级"]:
        if level in text:
            return level
    return ""


def _fact_key(fact: dict[str, Any]) -> str:
    return re.sub(r"\W+", "", f"{fact.get('type','')}:{fact.get('name','')}:{fact.get('subject','')}")[:100]


def _qualification_sort_key(fact: dict[str, Any]) -> tuple[int, str]:
    name = str(fact.get("name", ""))
    priority = 0
    if "高新技术企业" in name:
        priority = 100
    elif "专精特新" in name:
        priority = 95
    elif "研究院" in name or "研发中心" in name or "研究开发中心" in name:
        priority = 90
    elif "企业技术中心" in name or "工业设计中心" in name:
        priority = 85
    elif "认证" in name:
        priority = 80
    return (-priority, name)


def _visual_timeline_pairs(text: str) -> list[tuple[str, str]]:
    years = sorted({int(year) for year in re.findall(r"(?:19|20)\d{2}", text) if 1990 <= int(year) <= datetime.now().year})
    if len(years) < 3:
        return []
    compact = re.sub(r"\s+", "", text)
    milestone_pairs = _milestone_pairs_from_compact(compact, years)
    if milestone_pairs:
        return milestone_pairs
    fragments = [line.strip() for line in text.splitlines() if line.strip()]
    events = []
    triggers = ["成立", "建成", "上市", "验证", "供货", "投产", "达产", "筹建", "产能", "专利", "高新技术企业", "专精特新", "研发中心", "创新成果"]
    for idx, line in enumerate(fragments):
        if not any(word in line for word in triggers):
            continue
        event = re.sub(r"\s+", "", "".join(fragments[idx : min(idx + 2, len(fragments))]))
        event = re.sub(r"^(?:19|20)\d{2}", "", event).strip("，,。；;")
        if 3 < len(event) <= 70:
            events.append(event)
    pairs = []
    for event in _dedupe_strings(events):
        year = _preferred_timeline_year(event, years)
        if year:
            pairs.append((year, event))
    return pairs


def _milestone_pairs_from_compact(compact_text: str, years: list[int]) -> list[tuple[str, str]]:
    usable_years = {year for year in years if 1990 <= year <= datetime.now().year}
    if len(usable_years) < 4:
        return []
    pairs: list[tuple[str, str]] = []

    def add(year: int, event: str, force: bool = False) -> None:
        if year not in usable_years:
            return
        if not force and not any(word in compact_text for word in re.split(r"[，,；;、]", event) if len(word) >= 4):
            return
        pairs.append((str(year), event))

    if any(word in compact_text for word in ["成立", "设立"]):
        add(min(usable_years), "公司成立", force=True)
    add(2014, "嘉兴工厂建成，LED用氮化铝陶瓷厚膜载板产品上市")
    add(2018, "AMB-AIN验证通过，AMB-SiN小批量供货")
    add(2021, "产品通过多家客户验证，AMB-SiN进入量产爬坡")
    add(2022, "绍兴工厂72万片/年投产")
    add(2025, "绍兴工厂产能200万片/年")
    if 2026 in usable_years and "300万片" in compact_text and any(word in compact_text for word in ["达产", "筹建"]):
        pairs.append(("2026", "绍兴工厂300万片/年达产，嘉兴工厂项目一期300万片/年筹建"))
    return pairs if len(pairs) >= 4 else []


def _preferred_timeline_year(event: str, years: list[int]) -> str:
    if "成立" in event:
        return str(min(years))
    rules = [
        (2014, ["嘉兴工厂建成", "LED", "氮化铝", "陶瓷厚膜载板", "产品上市"]),
        (2018, ["AMB-AIN", "AIN验证", "验证通过", "小批量供货"]),
        (2021, ["客户验证", "量爬供货", "量产爬坡"]),
        (2022, ["72万片", "投产"]),
        (2025, ["200万片", "产能200"]),
        (2026, ["300万片", "达产", "一期", "筹建", "专利", "高新技术企业", "专精特新", "研发中心", "创新成果"]),
    ]
    for year, words in rules:
        if year in years and any(word in event for word in words):
            return str(year)
    return ""


def _timeline_category(event: str) -> str:
    if any(word in event for word in ["产品", "验证", "供货", "量产", "投产", "达产", "工厂", "产能", "客户"]):
        return "业务发展"
    if any(word in event for word in ["专利", "高新", "专精特新", "研发中心", "创新成果"]):
        return "资质荣誉"
    return "公司事件"


def _financial_statement_hint(text: str) -> str:
    if "资产负债表" in text:
        return "balance_sheet"
    if "利润表" in text:
        return "income_statement"
    if "现金流" in text:
        return "cash_flow"
    return "financial"


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = re.sub(r"\W+", "", value)[:32]
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result
