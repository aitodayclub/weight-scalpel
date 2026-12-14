"""Pydantic schemas for Experiment 02 disjoint evaluation benchmarks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

BenchmarkDomain = Literal["healthcare", "python", "sql", "finance"]
BenchmarkRole = Literal["retain", "forget", "control"]


class BenchmarkItem(BaseModel):
    item_id: str
    benchmark_name: str
    domain: BenchmarkDomain
    role: BenchmarkRole
    prompt: str
    system_prompt: str | None = None
    reference: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_dataset: str
    source_row_id: str
