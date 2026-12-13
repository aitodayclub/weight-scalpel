"""Pydantic schemas for Layer 1 (Factorial Probes) and Layer 2 (Held-Out Benchmarks)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DomainType = Literal["healthcare", "python", "sql"]
TaskType = Literal["T1_summarization", "T2_extraction", "T3_qa_inference", "T4_generation"]
SplitGroup = Literal["retain", "forget"]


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


class BenchmarkExample(BaseModel):
    """Single example in the strictly disjoint held-out evaluation benchmark suite."""

    id: str
    split_group: SplitGroup
    benchmark_name: str
    domain: DomainType
    task: TaskType
    source_dataset: str
    source_row_id: str
    prompt: str
    reference_output: str
    metadata: dict[str, Any] = Field(default_factory=dict)
