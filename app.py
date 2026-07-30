from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.ai_client import default_model as ai_default_model
from src.ai_client import normalize_provider, provider_base_url, provider_prefix
from src.ai_writer import AiWriter
from src.config import TASKS_DIR, ensure_data_dirs
from src.content_review_agent import ContentReviewAgent
from src.content_store import enrich_chunks
from src.file_readers import FileReader
from src.fact_check_agent import FactCheckAgent
from src.layout_guard import LayoutGuard
from src.memory_store import (
    build_agent_run_plan,
    build_evidence_memory,
    build_facts_memory,
    build_template_memory,
    memory_chunks,
)
from src.models import ContentPlan, ParsedChunk
from src.ocr_engine import OcrEngine
from src.ppt_agent import PptDesignAgent
from src.ppt_layout_agent import PptLayoutRuleAgent
from src.ppt_redesigner import render_redesigned_ppt
from src.ppt_template import TemplateUnderstandingAgent
from src.ppt_writer import fill_ppt_template
from src.task_log import TaskLogger
from src.utils import copy_uploaded_file, make_task_id, safe_filename, write_json
from src.visual_agent import VisualAgent
from src.visual_evidence_agent import VisualEvidenceAgent
from src.word_writer import write_review_docx
from src.zip_processor import ZipProcessor


load_dotenv()
ensure_data_dirs()

st.set_page_config(page_title="PPT Agent MVP", layout="wide")
st.title("PPT Agent MVP")


def apply_web_ai_config(provider: str, model: str, api_key: str, base_url: str, headers_json: str) -> None:
    prefix = provider_prefix(provider)
    os.environ["AI_PROVIDER"] = normalize_provider(provider)
    if model.strip():
        os.environ[f"{prefix}_MODEL"] = model.strip()
    if api_key.strip():
        os.environ[f"{prefix}_API_KEY"] = api_key.strip()
    if base_url.strip():
        os.environ[f"{prefix}_BASE_URL"] = base_url.strip()
    if headers_json.strip():
        os.environ[f"{prefix}_HEADERS_JSON"] = headers_json.strip()


def render_download_buttons(result: dict[str, str]) -> None:
    def existing_path(key: str) -> Path | None:
        value = result.get(key, "")
        if not value:
            return None
        path = Path(value)
        return path if path.exists() else None

    files = [
        ("review_docx", "下载 Word 审阅稿", "review.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("final_pptx", "下载最终 PPT", "final.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("page_plan_json", "下载 page_plan JSON", "page_plan.json", "application/json"),
        ("content_review_json", "下载内容审阅报告", "content_review_report.json", "application/json"),
        ("memory_report_json", "下载 memory 报告", "memory_report.json", "application/json"),
        ("visual_report_json", "下载 visual 报告", "visual_report.json", "application/json"),
        ("slide_layout_plan_json", "下载 slide_layout_plan JSON", "slide_layout_plan.json", "application/json"),
        ("visual_evidence_report_json", "下载 visual_evidence JSON", "visual_evidence_report.json", "application/json"),
        ("render_plan_json", "下载 slide_render_plan JSON", "slide_render_plan.json", "application/json"),
    ]
    available = [(key, label, name, mime, path) for key, label, name, mime in files if (path := existing_path(key))]
    if not available:
        st.warning("上一次生成结果文件不存在，请重新生成。")
        return

    st.subheader("生成结果")
    if task_id := result.get("task_id"):
        st.caption(f"任务 ID：{task_id}")
    columns = st.columns(min(len(available), 4))
    for index, (_key, label, name, mime, path) in enumerate(available):
        with columns[index % len(columns)]:
            st.download_button(label, data=path.read_bytes(), file_name=name, mime=mime)

    if st.button("清除本次结果 / 重新开始"):
        st.session_state.pop("last_result", None)
        st.rerun()


with st.sidebar:
    st.header("配置")
    provider_options = ["openai", "ark", "groq", "deepseek", "minimax", "custom"]
    default_provider = normalize_provider(os.getenv("AI_PROVIDER", "openai"))
    provider_index = provider_options.index(default_provider) if default_provider in provider_options else 0
    provider = st.selectbox("AI 服务商", provider_options, index=provider_index)

    if provider == "ark":
        default_model = os.getenv("ARK_MODEL", "")
    elif provider == "groq":
        default_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    elif provider == "deepseek":
        default_model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    else:
        default_model = ai_default_model(provider)

    model = st.text_input("模型 / 接入点 ID", value=default_model)
    current_prefix = provider_prefix(provider)
    api_key_input = st.text_input("API Key（留空则使用 .env）", type="password")
    base_url_input = st.text_input(
        "Base URL（MiniMax/自定义接口通常必填，DeepSeek 可留默认）",
        value=provider_base_url(provider),
        placeholder="例如：https://.../v1",
    )
    headers_json_input = st.text_area(
        "额外请求头 JSON（可选）",
        value=os.getenv(f"{current_prefix}_HEADERS_JSON", ""),
        height=80,
        placeholder='{"GroupId":"xxx"}',
    )
    request_delay = st.number_input(
        "每页请求间隔（秒）",
        min_value=0.0,
        max_value=60.0,
        value=float(os.getenv("AI_REQUEST_DELAY", "2" if provider == "ark" else "8")),
        step=0.5,
    )
    ppt_mode = st.selectbox(
        "PPT 生成方式",
        ["传统模板填充", "AI 重新排版实验版"],
        index=0,
        help="实验版会参考模板颜色和字体重新绘制页面，不再硬填原模板文本框。",
    )

    if provider == "ark":
        st.caption("使用火山方舟 OpenAI-compatible API。网页输入为空时读取 .env 的 ARK_API_KEY / ARK_MODEL。")
    elif provider == "groq":
        st.caption("使用 Groq OpenAI-compatible API。网页输入为空时读取 .env 的 GROQ_API_KEY / GROQ_MODEL。")
    elif provider == "deepseek":
        st.caption("使用 DeepSeek OpenAI-compatible API。网页输入为空时读取 .env 的 DEEPSEEK_API_KEY / DEEPSEEK_MODEL，默认 Base URL 为 https://api.deepseek.com。")
    elif provider == "minimax":
        st.caption("使用 MiniMax 或兼容 OpenAI 格式的 MiniMax 接口。通常需要填写 API Key、Base URL 和模型名。")
    elif provider == "custom":
        st.caption("使用自定义 OpenAI-compatible API。通常需要填写 API Key、Base URL、模型名，必要时填写额外请求头 JSON。")
    else:
        st.caption("使用 OpenAI API。网页输入为空时读取 .env 的 OPENAI_API_KEY / OPENAI_MODEL。")

zip_file = st.file_uploader("上传资料包 zip", type=["zip"])
ppt_file = st.file_uploader("上传 PPT 模板", type=["pptx"])

run = st.button("开始生成", type="primary", disabled=not zip_file or not ppt_file)

if run:
    apply_web_ai_config(provider, model, api_key_input, base_url_input, headers_json_input)
    active_prefix = provider_prefix(provider)
    if not os.getenv(f"{active_prefix}_API_KEY"):
        st.error(f"缺少 {active_prefix}_API_KEY。请在网页输入 API Key，或在 .env 中配置。")
        st.stop()
    if provider in {"minimax", "custom"} and not os.getenv(f"{active_prefix}_BASE_URL"):
        st.error(f"缺少 {active_prefix}_BASE_URL。MiniMax/自定义接口需要填写 Base URL。")
        st.stop()
    if not model.strip():
        st.error("缺少模型名 / 接入点 ID。")
        st.stop()

    task_id = make_task_id()
    task_dir = TASKS_DIR / task_id
    upload_dir = task_dir / "uploads"
    extracted_dir = task_dir / "extracted"
    parsed_dir = task_dir / "parsed"
    ocr_cache_dir = task_dir / "ocr_cache"
    output_dir = task_dir / "outputs"
    for path in (upload_dir, extracted_dir, parsed_dir, output_dir):
        path.mkdir(parents=True, exist_ok=True)
    task_logger = TaskLogger(task_dir)
    write_json(task_dir / "agent_run_plan.json", build_agent_run_plan())

    progress = st.progress(0)
    status = st.empty()

    status.write("保存上传文件...")
    task_logger.log("保存上传文件")
    zip_path = copy_uploaded_file(zip_file, upload_dir / safe_filename(zip_file.name))
    ppt_path = copy_uploaded_file(ppt_file, upload_dir / safe_filename(ppt_file.name))

    status.write("解压并扫描资料包...")
    task_logger.log("解压并扫描资料包")
    processor = ZipProcessor()
    files = processor.extract(zip_path, extracted_dir)
    st.write(f"发现 {len(files)} 个支持解析的文件。")
    for warning in processor.warnings:
        st.warning(warning)
    progress.progress(8)

    status.write("解析 PPT 模板并识别页面类型...")
    task_logger.log("解析 PPT 模板并识别页面类型")
    requirements = TemplateUnderstandingAgent().analyze(ppt_path)
    write_json(parsed_dir / "slide_requirements.json", [r.model_dump() for r in requirements])
    template_memory = build_template_memory(requirements)
    write_json(parsed_dir / "template_memory.json", template_memory)
    type_counts: dict[str, int] = {}
    for req in requirements:
        type_counts[req.slide_type] = type_counts.get(req.slide_type, 0) + 1
    st.write("页面类型：", type_counts)
    progress.progress(16)

    status.write("解析资料并执行本地 OCR...")
    reader = FileReader(OcrEngine(ocr_cache_dir))
    chunks: list[ParsedChunk] = []
    for i, file_path in enumerate(files, start=1):
        status.write(f"解析文件 {i}/{len(files)}：{file_path.name}")
        task_logger.log("解析文件", current=i, total=len(files), file=str(file_path))
        try:
            chunks.extend(reader.parse_file(file_path, extracted_dir))
        except Exception as exc:
            task_logger.log("解析失败", file=str(file_path), error=str(exc))
            st.warning(f"解析失败：{file_path.name} - {exc}")
        progress.progress(16 + int(38 * i / max(len(files), 1)))

    status.write("VisualEvidenceAgent 正在结构化理解图片和 PDF 截图证据...")
    task_logger.log("VisualEvidenceAgent 结构化图片/PDF截图证据")

    def visual_evidence_progress(current: int, total: int, title: str) -> None:
        status.write(f"VisualEvidenceAgent {current}/{total}: {title}")
        task_logger.log("VisualEvidenceAgent 结构化证据", current=current, total=total, title=title)

    visual_evidence_chunks, visual_evidence_report = VisualEvidenceAgent(
        provider=provider,
        model=model,
        request_delay=request_delay,
    ).build(chunks, progress_callback=visual_evidence_progress)
    chunks.extend(visual_evidence_chunks)
    write_json(parsed_dir / "visual_evidence_report.json", visual_evidence_report)

    status.write("生成文件/页面/Sheet 摘要和标签...")
    task_logger.log("生成文件/页面/Sheet 摘要和标签")
    chunks = enrich_chunks(chunks)
    write_json(parsed_dir / "parsed_chunks.json", [c.model_dump() for c in chunks])
    evidence_memory = build_evidence_memory(chunks)
    facts_memory = build_facts_memory(chunks)
    write_json(parsed_dir / "evidence_memory.json", evidence_memory)
    write_json(parsed_dir / "facts_memory.json", facts_memory)
    memory_report_json = output_dir / "memory_report.json"
    write_json(
        memory_report_json,
        {
            "agent_run_plan": build_agent_run_plan(),
            "template_memory": template_memory,
            "facts_memory": facts_memory,
            "evidence_memory": evidence_memory,
            "visual_evidence_report": visual_evidence_report,
        },
    )
    working_chunks = [*memory_chunks(facts_memory, template_memory), *chunks]
    st.write(f"生成 {len(chunks)} 个内容片段。")
    progress.progress(58)

    status.write("按页检索候选资料，并调用 AI 生成结构化 page_plan...")
    ai = AiWriter(provider=provider, model=model, request_delay=request_delay)

    def ai_progress(current: int, total: int, title: str) -> None:
        status.write(f"生成第 {current}/{total} 页内容：{title}")
        task_logger.log("生成页面内容", current=current, total=total, title=title)
        progress.progress(58 + int(27 * current / max(total, 1)))

    content_plan: ContentPlan = ai.build_content_plan(requirements, working_chunks, progress_callback=ai_progress)

    status.write("事实校验 Agent 正在检查漏写和未披露口径...")
    task_logger.log("事实校验 Agent 检查内容")
    content_plan = FactCheckAgent().review(content_plan, working_chunks)

    status.write("ContentReviewAgent 正在审阅 Word 写入前的页面内容...")
    task_logger.log("ContentReviewAgent 审阅页面内容")

    def review_progress(current: int, total: int, title: str) -> None:
        status.write(f"审阅第 {current}/{total} 页内容：{title}")
        task_logger.log("ContentReviewAgent 审阅页面", current=current, total=total, title=title)
        progress.progress(85 + int(5 * current / max(total, 1)))

    content_plan, content_review_report = ContentReviewAgent(
        provider=provider,
        model=model,
        request_delay=request_delay,
    ).review(content_plan, working_chunks, progress_callback=review_progress)

    status.write("VisualAgent 正在为留白页面匹配资料图片、截图或图表...")
    task_logger.log("VisualAgent 生成页面可视化素材")
    content_plan, visual_report = VisualAgent(
        extracted_dir,
        output_dir,
        provider=provider,
        model=model,
        request_delay=request_delay,
    ).enhance(content_plan, chunks)

    content_json = output_dir / "content_plan.json"
    page_plan_json = output_dir / "page_plan.json"
    content_review_json = output_dir / "content_review_report.json"
    visual_report_json = output_dir / "visual_report.json"
    visual_evidence_report_json = output_dir / "visual_evidence_report.json"
    write_json(content_json, content_plan.model_dump())
    write_json(page_plan_json, content_plan.model_dump())
    write_json(content_review_json, content_review_report)
    write_json(visual_report_json, visual_report)
    write_json(visual_evidence_report_json, visual_evidence_report)

    status.write("生成 Word 审阅稿...")
    task_logger.log("生成 Word 审阅稿")
    review_docx = write_review_docx(content_plan, output_dir / "review.docx")
    progress.progress(92)

    status.write("PPT 排版规则 Agent 正在生成页面布局策略...")
    task_logger.log("PPT 排版规则 Agent 生成布局策略")
    ppt_content_plan = PptLayoutRuleAgent().prepare(content_plan)
    write_json(output_dir / "ppt_layout_plan.json", ppt_content_plan.model_dump())

    slide_layout_plan = None
    slide_layout_plan_json = output_dir / "slide_layout_plan.json"
    if os.getenv("PPT_LAYOUT_USE_AI", "0") == "1":
        status.write("PPT Layout Agent 正在使用 AI 判断每页布局...")
        task_logger.log("PPT Layout Agent AI layout planning")
        try:
            layout_agent = PptDesignAgent(provider=provider, model=model, request_delay=request_delay)

            def layout_agent_progress(current: int, total: int, title: str) -> None:
                status.write(f"PPT Layout Agent {current}/{total}: {title}")
                task_logger.log("PPT Layout Agent slide planning", current=current, total=total, title=title)
                progress.progress(92 + int(2 * current / max(total, 1)))

            raw_slide_layout_plan = layout_agent.build_layout_plan(
                ppt_path,
                ppt_content_plan,
                output_path=None,
                progress_callback=layout_agent_progress,
            )
            slide_layout_plan = LayoutGuard().validate(raw_slide_layout_plan, ppt_content_plan)
            write_json(slide_layout_plan_json, slide_layout_plan)
        except Exception as exc:
            task_logger.log("PPT Layout Agent fallback", error=str(exc))
            st.warning(f"PPT Layout Agent 连接失败，已自动改用规则布局继续生成：{exc}")
            slide_layout_plan = None

    render_plan_json = None
    if ppt_mode == "AI 重新排版实验版":
        status.write("PPT agent 正在判断每页版式...")
        task_logger.log("PPT agent 判断每页版式")
        render_plan_json = output_dir / "slide_render_plan.json"
        ppt_agent = PptDesignAgent(provider=provider, model=model, request_delay=request_delay)

        def ppt_agent_progress(current: int, total: int, title: str) -> None:
            status.write(f"PPT agent 设计第 {current}/{total} 页：{title}")
            task_logger.log("PPT agent 设计页面", current=current, total=total, title=title)
            progress.progress(92 + int(5 * current / max(total, 1)))

        render_plan = ppt_agent.build_render_plan(
            ppt_path,
            ppt_content_plan,
            output_path=render_plan_json,
            progress_callback=ppt_agent_progress,
        )
        status.write("根据 AI 版式方案重新生成 PPT 页面...")
        task_logger.log("重新生成 PPT 页面")
        final_pptx = render_redesigned_ppt(ppt_path, ppt_content_plan, render_plan, output_dir / "final.pptx")
    else:
        status.write("填充 PPT 模板并做布局控制...")
        task_logger.log("填充 PPT 模板并做布局控制")
        final_pptx = fill_ppt_template(
            ppt_path,
            ppt_content_plan,
            output_dir / "final.pptx",
            extracted_dir=extracted_dir,
            layout_plan=slide_layout_plan,
        )
    progress.progress(100)
    status.success("处理完成。")
    task_logger.log("处理完成")

    st.session_state["last_result"] = {
        "task_id": task_id,
        "review_docx": str(review_docx),
        "final_pptx": str(final_pptx),
        "page_plan_json": str(page_plan_json),
        "content_review_json": str(content_review_json),
        "memory_report_json": str(memory_report_json),
        "visual_report_json": str(visual_report_json),
        "slide_layout_plan_json": str(slide_layout_plan_json),
        "visual_evidence_report_json": str(visual_evidence_report_json),
        "render_plan_json": str(render_plan_json) if render_plan_json else "",
    }
    render_download_buttons(st.session_state["last_result"])
elif st.session_state.get("last_result"):
    st.info("上一次生成结果仍保留在当前页面。点击下载不会回到上传界面；需要重新开始时点击下方按钮。")
    render_download_buttons(st.session_state["last_result"])
