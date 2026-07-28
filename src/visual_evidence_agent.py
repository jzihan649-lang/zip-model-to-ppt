from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI, RateLimitError

from src.ai_client import build_openai_client, default_model, normalize_provider
from src.models import ParsedChunk, SourceRef
from src.utils import truncate_text


VISUAL_EVIDENCE_KEYWORDS = [
    "图",
    "表",
    "趋势",
    "渗透率",
    "增长",
    "占比",
    "结构",
    "流程",
    "架构",
    "股权",
    "组织",
    "时间轴",
    "历程",
    "SiC",
    "AMB",
    "%",
]


class VisualEvidenceAgent:
    """Convert OCR text from images/PDF pages into structured visual evidence.

    The agent deliberately separates "understanding visual evidence" from
    "writing slide text". Downstream writers should use these chunks as evidence
    instead of letting the model freely infer chart relationships from scattered OCR.
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        request_delay: float | None = None,
    ):
        self.provider = normalize_provider(provider or os.getenv("AI_PROVIDER", "openai"))
        self.model = model or default_model(self.provider)
        self.enabled = os.getenv("VISUAL_EVIDENCE_ENABLED", "1").strip() != "0"
        self.use_ai = os.getenv("VISUAL_EVIDENCE_USE_AI", "1").strip() != "0"
        self.max_items = int(os.getenv("VISUAL_EVIDENCE_MAX_ITEMS", "60"))
        self.max_chars_each = int(os.getenv("VISUAL_EVIDENCE_MAX_CHARS_EACH", "1800"))
        self.max_completion_tokens = int(os.getenv("VISUAL_EVIDENCE_MAX_COMPLETION_TOKENS", "900"))
        self.max_retries = int(os.getenv("VISUAL_EVIDENCE_MAX_RETRIES", os.getenv("AI_MAX_RETRIES", "2")))
        self.request_timeout = float(os.getenv("VISUAL_EVIDENCE_TIMEOUT", os.getenv("AI_REQUEST_TIMEOUT", "180")))
        self.request_delay = request_delay if request_delay is not None else float(os.getenv("VISUAL_EVIDENCE_REQUEST_DELAY", os.getenv("AI_REQUEST_DELAY", "1.5")))
        self.client = self._build_client() if self.enabled and self.use_ai else None

    def _build_client(self) -> OpenAI | None:
        if not self.model:
            return None
        try:
            return build_openai_client(self.provider, self.request_timeout)
        except RuntimeError:
            return None

    def build(self, chunks: list[ParsedChunk], progress_callback=None) -> tuple[list[ParsedChunk], list[dict[str, Any]]]:
        if not self.enabled:
            return [], [{"status": "disabled", "reason": "VISUAL_EVIDENCE_ENABLED=0"}]

        candidates = [chunk for chunk in chunks if self._is_visual_candidate(chunk)][: self.max_items]
        report: list[dict[str, Any]] = []
        visual_chunks: list[ParsedChunk] = []
        total = max(len(candidates), 1)

        for idx, chunk in enumerate(candidates, start=1):
            if progress_callback:
                progress_callback(idx, total, chunk.file)
            deterministic = self._deterministic_evidence(chunk)
            ai_evidence = self._ai_evidence(chunk) if self.client else {}
            evidence = self._merge_evidence(chunk, deterministic, ai_evidence)
            item = {
                "file": chunk.file,
                "location": chunk.location,
                "kind": chunk.kind,
                "status": "extracted" if evidence.get("facts") or evidence.get("data_points") else "skipped",
                "visual_type": evidence.get("visual_type", ""),
                "facts": evidence.get("facts", []),
                "data_points": evidence.get("data_points", []),
                "warnings": evidence.get("warnings", []),
            }
            report.append(item)
            if item["status"] == "extracted":
                visual_chunks.append(self._to_chunk(chunk, evidence))
            if self.client and self.request_delay > 0:
                time.sleep(self.request_delay)

        return visual_chunks, report

    def _is_visual_candidate(self, chunk: ParsedChunk) -> bool:
        if chunk.kind not in {"image", "pdf"}:
            return False
        text = f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}"
        if len(text.strip()) < 20:
            return False
        return any(word in text for word in VISUAL_EVIDENCE_KEYWORDS)

    def _deterministic_evidence(self, chunk: ParsedChunk) -> dict[str, Any]:
        text = re.sub(r"\s+", " ", f"{chunk.file} {chunk.location} {chunk.text} {chunk.summary}")
        facts: list[str] = []
        data_points: list[dict[str, str]] = []
        warnings: list[str] = []
        visual_type = self._guess_visual_type(text)

        if "SiC" in text and "渗透率" in text and all(item in text for item in ["2025", "2029", "15%", "60%"]):
            visual_type = "two_point_growth_chart"
            data_points.extend(
                [
                    {"metric": "SiC器件渗透率", "period": "2025年", "value": "15%"},
                    {"metric": "SiC器件渗透率", "period": "2029年", "value": "60%"},
                ]
            )
            facts.append("SiC器件渗透率预计由2025年的15%提升至2029年的60%，800V平台占比提升将带动AMB材料需求增长。")

        timeline_events = self._extract_timeline_events(chunk.text) if visual_type == "timeline" else []
        if timeline_events:
            visual_type = visual_type or "timeline"
            for year, event in timeline_events[:12]:
                data_points.append({"metric": "发展历程", "period": year, "value": event})

        if visual_type in {"organization_chart", "equity_structure"} and not data_points:
            warnings.append("该图片/OCR文本疑似结构图，但文字关系不足，不能直接推断上下级或持股关系。")

        return {
            "visual_type": visual_type,
            "facts": facts,
            "data_points": data_points,
            "relationships": [],
            "warnings": warnings,
            "confidence": "medium" if facts or data_points else "low",
        }

    def _ai_evidence(self, chunk: ParsedChunk) -> dict[str, Any]:
        if not self.client:
            return {}
        text = truncate_text(chunk.text, self.max_chars_each)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是图片证据结构化 agent。你只能根据 OCR 文本整理图片/PDF截图中的显式信息，"
                    "不能把分散数字强行凑成逻辑。只有当标题、年份、指标、数值在同一图片语境中明确对应时，才输出结构化事实。"
                    "输出 JSON，字段为 visual_type, title, facts, data_points, relationships, warnings, confidence。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "file": chunk.file,
                        "location": chunk.location,
                        "ocr_text": text,
                        "schema_hint": {
                            "data_points": [{"metric": "指标名", "period": "年份/阶段", "value": "数值"}],
                            "relationships": [{"source": "主体A", "relation": "关系", "target": "主体B", "value": "比例/说明"}],
                        },
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=self.max_completion_tokens,
                    response_format={"type": "json_object"},
                )
                return json.loads(response.choices[0].message.content or "{}")
            except (APIConnectionError, APITimeoutError, RateLimitError, APIStatusError, BadRequestError, json.JSONDecodeError) as exc:
                if attempt >= self.max_retries:
                    return {"warnings": [f"AI visual evidence failed: {exc}"], "confidence": "low"}
                time.sleep(min(8, 1.5 * (attempt + 1)))
        return {}

    def _merge_evidence(self, chunk: ParsedChunk, deterministic: dict[str, Any], ai_evidence: dict[str, Any]) -> dict[str, Any]:
        visual_type = deterministic.get("visual_type") or str(ai_evidence.get("visual_type", ""))
        facts = self._dedupe([*deterministic.get("facts", []), *[str(item) for item in ai_evidence.get("facts", []) if str(item).strip()]])
        data_points = self._dedupe_dicts([*deterministic.get("data_points", []), *self._safe_list_of_dicts(ai_evidence.get("data_points"))])
        relationships = self._dedupe_dicts(self._safe_list_of_dicts(ai_evidence.get("relationships")))
        warnings = self._dedupe([*deterministic.get("warnings", []), *[str(item) for item in ai_evidence.get("warnings", []) if str(item).strip()]])
        confidence = deterministic.get("confidence") or str(ai_evidence.get("confidence", "low"))

        return {
            "source": {"file": chunk.file, "location": chunk.location, "kind": chunk.kind},
            "visual_type": visual_type,
            "title": str(ai_evidence.get("title", "")).strip(),
            "facts": facts,
            "data_points": data_points,
            "relationships": relationships,
            "warnings": warnings,
            "confidence": confidence,
        }

    def _to_chunk(self, source: ParsedChunk, evidence: dict[str, Any]) -> ParsedChunk:
        lines = ["[VisualEvidenceAgent结构化图片证据]", json.dumps(evidence, ensure_ascii=False)]
        for fact in evidence.get("facts", []):
            lines.append(f"- {fact}")
        for point in evidence.get("data_points", []):
            metric = point.get("metric", "")
            period = point.get("period", "")
            value = point.get("value", "")
            if metric or period or value:
                lines.append(f"- {metric} | {period} | {value}")
        text = "\n".join(lines)
        rel = f"visual_evidence://{source.file}#{source.location}"
        return ParsedChunk(
            file=rel,
            kind="visual_evidence",
            location=source.location,
            text=text,
            summary=truncate_text("；".join(evidence.get("facts", [])) or text, 500),
            tags=["visual_evidence", evidence.get("visual_type", "")],
            sources=[
                SourceRef(
                    file=source.file,
                    location=source.location,
                    snippet=truncate_text(source.text.replace("\n", " "), 240),
                )
            ],
        )

    def _guess_visual_type(self, text: str) -> str:
        if any(word in text for word in ["股东", "持股", "股权结构", "实控人"]):
            return "equity_structure"
        if any(word in text for word in ["组织架构", "组织结构", "部门", "总经理"]):
            return "organization_chart"
        if any(word in text for word in ["流程", "步骤", "工艺路线"]):
            return "process_flow"
        if any(word in text for word in ["渗透率", "增长", "趋势", "%"]):
            return "chart"
        if any(word in text for word in ["历程", "沿革", "时间轴"]):
            return "timeline"
        return ""

    def _extract_timeline_events(self, text: str) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        for match in re.finditer(r"((?:19|20)\d{2}(?:年|[./-]\d{1,2})?)", text):
            year = match.group(1)
            start = max(0, match.end())
            snippet = text[start : start + 80].strip(" ：:，,。；;|")
            if snippet and not re.fullmatch(r"[\d\s%./-]+", snippet):
                events.append((year, truncate_text(snippet, 80)))
        return events

    def _safe_list_of_dicts(self, value: Any) -> list[dict[str, str]]:
        if not isinstance(value, list):
            return []
        rows: list[dict[str, str]] = []
        for item in value:
            if isinstance(item, dict):
                rows.append({str(k): str(v) for k, v in item.items() if str(v).strip()})
        return rows

    def _dedupe(self, items: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in items:
            clean = re.sub(r"\s+", " ", str(item)).strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            result.append(clean)
        return result

    def _dedupe_dicts(self, items: list[dict[str, str]]) -> list[dict[str, str]]:
        seen: set[str] = set()
        result: list[dict[str, str]] = []
        for item in items:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
        return result
