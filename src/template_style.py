from __future__ import annotations

from collections import Counter
from pathlib import Path

from pptx import Presentation


def extract_template_style(template_path: Path) -> dict:
    prs = Presentation(template_path)
    colors: Counter[str] = Counter()
    fonts: Counter[str] = Counter()
    title_sizes: list[float] = []
    body_sizes: list[float] = []

    for slide in prs.slides:
        for shape in slide.shapes:
            _collect_shape_colors(shape, colors)
            if not getattr(shape, "has_text_frame", False):
                continue
            text_len = len(shape.text.strip())
            for paragraph in shape.text_frame.paragraphs:
                for run in paragraph.runs:
                    if run.font.name:
                        fonts[run.font.name] += 1
                    if run.font.size:
                        size = run.font.size.pt
                        if text_len <= 40:
                            title_sizes.append(size)
                        else:
                            body_sizes.append(size)
                    color = _font_color(run)
                    if color:
                        colors[color] += 1

    palette = [color for color, _ in colors.most_common(8)]
    if not palette:
        palette = ["#1F4E79", "#333333", "#FFFFFF", "#D9EAF7"]
    font_name = fonts.most_common(1)[0][0] if fonts else "Microsoft YaHei"

    return {
        "slide_width": int(prs.slide_width),
        "slide_height": int(prs.slide_height),
        "primary_color": palette[0],
        "secondary_color": palette[1] if len(palette) > 1 else "#333333",
        "accent_color": _first_non_neutral(palette) or palette[0],
        "background_color": "#FFFFFF",
        "palette": palette,
        "font_name": font_name,
        "title_size": int(_median(title_sizes) or 24),
        "body_size": int(_median(body_sizes) or 12),
    }


def _collect_shape_colors(shape, colors: Counter[str]) -> None:
    for attr in ("fill", "line"):
        try:
            color = getattr(shape, attr).fore_color.rgb
        except Exception:
            color = None
        if color:
            colors[f"#{color}"] += 2


def _font_color(run) -> str:
    try:
        rgb = run.font.color.rgb
    except Exception:
        return ""
    return f"#{rgb}" if rgb else ""


def _median(values: list[float]) -> float:
    if not values:
        return 0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _first_non_neutral(colors: list[str]) -> str:
    for color in colors:
        raw = color.lstrip("#")
        if len(raw) != 6:
            continue
        r, g, b = int(raw[:2], 16), int(raw[2:4], 16), int(raw[4:], 16)
        if max(r, g, b) - min(r, g, b) > 35 and not (r > 240 and g > 240 and b > 240):
            return color
    return ""
