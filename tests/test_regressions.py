from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from src.ai_writer import AiWriter
from src.excel_visual import render_excel_drawing
from src.models import ContentPlan, PagePlan, ParsedChunk, SlideRequirement, SlideSlots
from src.ppt_layout_agent import PptLayoutRuleAgent
from src.visual_agent import VisualAgent


class RegressionTests(unittest.TestCase):
    def test_template_table_survives_without_generated_rows(self) -> None:
        page = PagePlan(
            slide_number=7,
            title="ESG分析",
            slide_type="financial_table",
            table_blueprints=[[["指标", "关注事项", "评分"], ["环境", "", ""]]],
        )
        prepared = PptLayoutRuleAgent().prepare(ContentPlan(slides=[page])).slides[0]
        self.assertEqual(prepared.slots.table_rows[0], ["指标", "关注事项", "评分"])
        self.assertEqual(prepared.slots.table_rows[1][1:], ["", "待补充"])
        self.assertTrue(prepared.layout.table_priority)

    def test_timeline_uses_narrative_and_rejects_ledger_numbers(self) -> None:
        writer = AiWriter.__new__(AiWriter)
        slots = SlideSlots(
            bullets=[
                "2004年开始氮化铝陶瓷产业化研发。",
                "2011年生产线投产。",
                "2020年产值突破1亿元并完成A轮融资。",
                "2024年获得制造业相关认定。",
            ],
            table_rows=[["1900", "记162本月客户签收的应收合同资产人民币21900", "业务发展", "资料包"]],
        )
        result = writer._apply_timeline_rows(slots, [], None)
        years = [row[0] for row in result.table_rows]
        self.assertEqual(years, ["2004", "2011", "2020", "2024"])

    def test_company_specific_material_excludes_other_company(self) -> None:
        writer = AiWriter.__new__(AiWriter)
        writer.target_company = "无锡海古德新技术有限公司"
        req = SlideRequirement(slide_number=12, title="股权结构变化", requirement="披露股权结构", slide_type="equity_structure")
        chunks = [
            ParsedChunk(file="法律资料/股权结构图.pdf", kind="pdf", location="1", text="无锡海古德新技术有限公司股权结构"),
            ParsedChunk(file="行业/北京华卓精科招股书.pdf", kind="pdf", location="218", text="北京华卓精科科技股份有限公司股东信息"),
        ]
        scoped = writer._company_scoped_chunks(req, chunks)
        self.assertEqual([chunk.file for chunk in scoped], ["法律资料/股权结构图.pdf"])

    def test_excel_drawing_can_be_rendered_without_excel(self) -> None:
        drawing = """<?xml version="1.0" encoding="UTF-8"?>
<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
 <xdr:twoCellAnchor><xdr:sp><xdr:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="900000" cy="300000"/></a:xfrm></xdr:spPr>
 <xdr:txBody><a:p><a:r><a:t>组织架构</a:t></a:r></a:p></xdr:txBody></xdr:sp></xdr:twoCellAnchor>
</xdr:wsDr>"""
        with tempfile.TemporaryDirectory() as tmp:
            workbook = Path(tmp) / "org.xlsx"
            output = Path(tmp) / "org.png"
            with zipfile.ZipFile(workbook, "w") as archive:
                archive.writestr("xl/drawings/drawing1.xml", drawing)
            self.assertEqual(render_excel_drawing(workbook, output), output)
            self.assertGreater(output.stat().st_size, 100)

    def test_visual_rejects_other_company_for_equity_page(self) -> None:
        agent = VisualAgent.__new__(VisualAgent)
        agent.target_company = "无锡海古德新技术有限公司"
        page = PagePlan(slide_number=12, title="股权结构变化", slide_type="equity_structure")
        self.assertFalse(
            agent._candidate_matches_target(page, "北京华卓精科科技股份有限公司 股权结构")
        )


if __name__ == "__main__":
    unittest.main()
