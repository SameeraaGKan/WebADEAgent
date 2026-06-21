from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_validator


class RawPost(BaseModel):
    source: str  # "reddit" | "tavily" | "drugs_com" | "webmd" | "nitter" | "openfda"
    url: str
    title: str | None = None
    body: str
    author: str | None = None
    posted_at: datetime | None = None
    drug_mentions: list[str] = []
    query_drug: str
    query_reaction: str | None = None

    @property
    def id(self) -> str:
        return hashlib.sha256(self.url.encode()).hexdigest()[:16]


class ADERecord(BaseModel):
    id: str  # sha256[:16] of url
    source: str
    url: str
    is_ade: bool
    confidence: float  # 0.0–1.0
    drug_name: str
    adverse_event: str
    severity: Literal["mild", "moderate", "severe", "unknown"] = "unknown"
    patient_age: str | None = None
    patient_sex: str | None = None
    outcome: Literal["recovered", "hospitalized", "death", "ongoing", "unknown"] = "unknown"
    verbatim_excerpt: str
    posted_at: datetime | None = None
    scraped_at: datetime

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        return max(0.0, min(1.0, v))

    @classmethod
    def from_raw(cls, raw: RawPost, **kwargs) -> "ADERecord":
        return cls(
            id=raw.id,
            source=raw.source,
            url=raw.url,
            scraped_at=datetime.utcnow(),
            posted_at=raw.posted_at,
            **kwargs,
        )


class RunSummary(BaseModel):
    run_id: str
    drug: str
    reaction: str | None
    started_at: datetime
    finished_at: datetime | None = None
    total_scraped: int = 0
    total_ade: int = 0
    by_source: dict[str, int] = {}
    by_severity: dict[str, int] = {}
