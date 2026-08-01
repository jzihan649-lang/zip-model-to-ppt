from __future__ import annotations

from pathlib import Path

from docx import Document

from src.models import ContentPlan


def write_review_docx(content_plan: ContentPlan, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading("PPT内容审阅稿", level=0)

    for slide in content_plan.slides:
        doc.add_heading(f"第 {slide.slide_number} 页：{slide.title}", level=1)
        doc.add_paragraph(f"页面类型：{slide.slide_type}")

        doc.add_heading("模板读取内容", level=2)
        if slide.template_requirement:
            doc.add_paragraph("页面要求 / 备注：")
            doc.add_paragraph(slide.template_requirement)
        if slide.template_texts:
            doc.add_paragraph("模板页原始文本：")
            for text in slide.template_texts:
                if text.strip():
                    doc.add_paragraph(text.strip(), style="List Bullet")
        if not slide.template_requirement and not slide.template_texts:
            doc.add_paragraph("未从模板中读取到明确文字要求。")

        doc.add_heading("AI建议填入内容", level=2)
        if slide.layout.preserve_template:
            doc.add_paragraph("该页默认保留模板内容，不自动填充正文。")
        else:
            if slide.slots.title:
                doc.add_heading(slide.slots.title, level=3)
            if slide.slots.subtitle:
                doc.add_paragraph(slide.slots.subtitle)

            if slide.slots.bullets:
                doc.add_paragraph("PPT要点：")
                for bullet in slide.slots.bullets:
                    doc.add_paragraph(bullet, style="List Bullet")

            review_rows = slide.slots.table_rows
            if not review_rows and slide.table_blueprints:
                review_rows = slide.table_blueprints[0]
            if review_rows:
                doc.add_paragraph("表格草稿：")
                table = doc.add_table(rows=0, cols=max(len(row) for row in review_rows))
                for row in review_rows:
                    cells = table.add_row().cells
                    for idx, value in enumerate(row):
                        cells[idx].text = str(value) if str(value).strip() else "待补充"

            if slide.slots.extra_tables:
                for block in slide.slots.extra_tables:
                    rows = block.get("rows") or []
                    if not rows:
                        continue
                    doc.add_paragraph(str(block.get("title", "补充表格")))
                    table = doc.add_table(rows=0, cols=max(len(row) for row in rows))
                    for row in rows:
                        cells = table.add_row().cells
                        for idx, value in enumerate(row):
                            cells[idx].text = str(value)

            if slide.slots.body:
                doc.add_paragraph("审阅稿详细正文：")
                doc.add_paragraph(slide.slots.body)

            if slide.slots.image_path:
                doc.add_paragraph(f"建议图片：{slide.slots.image_path}")
            if slide.slots.image_caption:
                doc.add_paragraph(f"图片说明：{slide.slots.image_caption}")

        optional_visuals = [warning for warning in slide.warnings if str(warning).startswith("可选配图：")]
        if optional_visuals:
            doc.add_heading("可选配图候选", level=2)
            for warning in optional_visuals:
                doc.add_paragraph(warning, style="List Bullet")

        if slide.sources:
            doc.add_heading("来源依据", level=2)
            for source in slide.sources:
                label = f"{source.file} {source.location}".strip()
                if source.snippet:
                    label = f"{label}: {source.snippet}"
                doc.add_paragraph(label, style="List Bullet")

        warnings = [warning for warning in slide.warnings if not str(warning).startswith("可选配图：")]
        if warnings:
            doc.add_heading("注意事项", level=2)
            for warning in warnings:
                doc.add_paragraph(warning, style="List Bullet")

    doc.save(output_path)
    return output_path
