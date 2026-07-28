from __future__ import annotations

from src.content_store import select_relevant_chunks
from src.models import ParsedChunk, SlideRequirement


class EvidenceRetrievalAgent:
    """Per-slide evidence retriever.

    The writer agent should not see the whole source package at once. This agent
    selects the strongest source chunks for each template page, while preserving
    deterministic routing rules for finance, equity, honors, employees, market,
    and timeline pages.
    """

    def __init__(self, max_chunks: int, max_chars_each: int):
        self.max_chunks = max_chunks
        self.max_chars_each = max_chars_each

    def retrieve(self, requirement: SlideRequirement, chunks: list[ParsedChunk]) -> list[ParsedChunk]:
        return select_relevant_chunks(
            requirement,
            chunks,
            max_chunks=self.max_chunks,
            max_chars_each=self.max_chars_each,
        )
