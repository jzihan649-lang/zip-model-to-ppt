from __future__ import annotations

from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    file: str
    location: str = ""
    snippet: str = ""


class ParsedChunk(BaseModel):
    file: str
    kind: str
    location: str
    text: str
    sources: list[SourceRef] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    summary: str = ""


class SlideRequirement(BaseModel):
    slide_number: int
    title: str
    requirement: str
    placeholders: list[str] = Field(default_factory=list)
    slide_type: str = "normal_bullet"
    template_texts: list[str] = Field(default_factory=list)
    table_blueprints: list[list[list[str]]] = Field(default_factory=list)


class LayoutConstraints(BaseModel):
    max_bullets: int = 5
    max_chars_per_bullet: int = 36
    max_body_chars: int = 260
    preserve_template: bool = False
    ppt_strategy: str = "auto"
    clear_template_examples: bool = True
    table_priority: bool = False
    allow_body_with_table: bool = True
    max_ppt_body_chars: int = 420
    preserve_header_above_line: bool = True
    editable_region: str = "below_header_line"


class SlideSlots(BaseModel):
    title: str = ""
    subtitle: str = ""
    bullets: list[str] = Field(default_factory=list)
    body: str = ""
    table_rows: list[list[str]] = Field(default_factory=list)
    extra_tables: list[dict] = Field(default_factory=list)
    image_path: str = ""
    image_caption: str = ""
    notes: str = ""


class PagePlan(BaseModel):
    slide_number: int
    title: str
    slide_type: str = "normal_bullet"
    template_requirement: str = ""
    template_texts: list[str] = Field(default_factory=list)
    table_blueprints: list[list[list[str]]] = Field(default_factory=list)
    slots: SlideSlots = Field(default_factory=SlideSlots)
    layout: LayoutConstraints = Field(default_factory=LayoutConstraints)
    sources: list[SourceRef] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ContentPlan(BaseModel):
    slides: list[PagePlan]
