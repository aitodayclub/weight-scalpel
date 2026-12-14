"""Pydantic schemas for Domain x Task Activation Probing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

DomainType = Literal["healthcare", "python", "sql"]
TaskType = Literal["T1_summarization", "T2_extraction", "T3_qa_inference", "T4_generation"]


class ProbeExample(BaseModel):
    """Single example in the controlled 3 (Domain) x 4 (Task) activation probing suite."""

    id: str
    domain: DomainType
    task: TaskType
    cell: str  # e.g. "healthcare__T1_summarization"
    source_dataset: str
    source_row_id: str
    input_text: str
    question: str | None = None
    prompt: str
    reference_output: str
    char_len: int
    token_len: int | None = None
