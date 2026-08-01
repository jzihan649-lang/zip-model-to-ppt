from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFont


NS = {
    "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}


def render_excel_drawing(workbook_path: Path, output_path: Path, drawing_index: int = 1) -> Path | None:
    """Render an Excel drawing layer to PNG without requiring desktop Excel.

    Organization charts are commonly stored entirely as DrawingML shapes, so
    openpyxl sees an empty worksheet.  This lightweight renderer preserves the
    positions, fills and labels of the top-level drawing groups well enough for
    a review/PPT visual.
    """
    member = f"xl/drawings/drawing{drawing_index}.xml"
    try:
        with zipfile.ZipFile(workbook_path) as archive:
            root = ET.fromstring(archive.read(member))
    except (OSError, KeyError, zipfile.BadZipFile, ET.ParseError):
        return None

    items: list[tuple[int, int, int, int, str, str]] = []
    for anchor in list(root):
        for shape in anchor.findall("xdr:sp", NS):
            item = _shape_item(shape)
            if item:
                items.append(item)
        for group in anchor.findall("xdr:grpSp", NS):
            items.extend(_group_items(group))

    visible = [item for item in items if item[4]]
    if not visible:
        return None
    min_x = min(item[0] for item in visible)
    min_y = min(item[1] for item in visible)
    max_x = max(item[0] + item[2] for item in visible)
    max_y = max(item[1] + item[3] for item in visible)
    canvas_w = 1800
    scale = canvas_w / max(max_x - min_x, 1)
    canvas_h = max(700, min(1500, int((max_y - min_y) * scale) + 80))
    image = Image.new("RGB", (canvas_w + 80, canvas_h), "white")
    draw = ImageDraw.Draw(image)
    font = _font(26)
    small_font = _font(20)

    for x, y, width, height, text, fill in items:
        if not text:
            continue
        left = int((x - min_x) * scale) + 40
        top = int((y - min_y) * scale) + 30
        right = int((x + width - min_x) * scale) + 40
        bottom = int((y + height - min_y) * scale) + 30
        if top >= canvas_h or right <= left or bottom <= top:
            continue
        bottom = min(bottom, canvas_h - 20)
        draw.rounded_rectangle((left, top, right, bottom), radius=8, fill=fill, outline="#64748B", width=2)
        current_font = small_font if len(text) > 30 else font
        wrapped = _wrap(text, max(6, int((right - left) / max(current_font.size, 1) * 1.7)))
        draw.multiline_text(
            ((left + right) / 2, (top + bottom) / 2),
            wrapped,
            font=current_font,
            fill="#111827",
            anchor="mm",
            align="center",
            spacing=4,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _shape_item(shape: ET.Element, mapper=None) -> tuple[int, int, int, int, str, str] | None:
    xfrm = shape.find("xdr:spPr/a:xfrm", NS)
    if xfrm is None:
        return None
    off = xfrm.find("a:off", NS)
    ext = xfrm.find("a:ext", NS)
    if off is None or ext is None:
        return None
    x = int(off.get("x", "0"))
    y = int(off.get("y", "0"))
    width = int(ext.get("cx", "0"))
    height = int(ext.get("cy", "0"))
    if mapper:
        x, y, width, height = mapper(x, y, width, height)
    text = " ".join(
        node.text.strip()
        for node in shape.findall(".//a:t", NS)
        if node.text and node.text.strip()
    )
    text = re.sub(r"\s+", " ", text).strip()
    if not text or width <= 0 or height <= 0:
        return None
    fill_node = shape.find("xdr:spPr/a:solidFill/a:srgbClr", NS)
    fill = f"#{fill_node.get('val')}" if fill_node is not None and fill_node.get("val") else "#E5E7EB"
    return x, y, width, height, text, fill


def _group_items(group: ET.Element, outer_mapper=None) -> list[tuple[int, int, int, int, str, str]]:
    xfrm = group.find("xdr:grpSpPr/a:xfrm", NS)
    if xfrm is None:
        return []
    off = xfrm.find("a:off", NS)
    ext = xfrm.find("a:ext", NS)
    child_off = xfrm.find("a:chOff", NS)
    child_ext = xfrm.find("a:chExt", NS)
    if off is None or ext is None or child_off is None or child_ext is None:
        return []
    gx, gy = int(off.get("x", "0")), int(off.get("y", "0"))
    gw, gh = int(ext.get("cx", "1")), int(ext.get("cy", "1"))
    cx, cy = int(child_off.get("x", "0")), int(child_off.get("y", "0"))
    cw, ch = max(1, int(child_ext.get("cx", "1"))), max(1, int(child_ext.get("cy", "1")))

    def mapper(x: int, y: int, width: int, height: int) -> tuple[int, int, int, int]:
        mapped = (
            gx + int((x - cx) * gw / cw),
            gy + int((y - cy) * gh / ch),
            int(width * gw / cw),
            int(height * gh / ch),
        )
        return outer_mapper(*mapped) if outer_mapper else mapped

    items: list[tuple[int, int, int, int, str, str]] = []
    for shape in group.findall("xdr:sp", NS):
        item = _shape_item(shape, mapper=mapper)
        if item:
            items.append(item)
    for child_group in group.findall("xdr:grpSp", NS):
        items.extend(_group_items(child_group, outer_mapper=mapper))
    return items


def _wrap(text: str, width: int) -> str:
    chunks = [text[idx : idx + width] for idx in range(0, len(text), width)]
    return "\n".join(chunks[:5])
