"""Sampling parameters (validated by pydantic)."""

from __future__ import annotations

from pydantic import BaseModel, field_validator


class SamplingParams(BaseModel):
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    @field_validator("temperature")
    @classmethod
    def _check_temperature(cls, value: float) -> float:
        if value <= 1e-10:
            raise ValueError("greedy sampling is not permitted")
        return value

    @field_validator("max_tokens")
    @classmethod
    def _check_max_tokens(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"max_tokens must be positive, got {value}")
        return value


__all__ = ["SamplingParams"]
