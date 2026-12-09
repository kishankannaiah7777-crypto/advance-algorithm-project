from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class Prediction(BaseModel):
    accepted: bool
    photo_subject: Literal["grain_head"] | None = None
    crop: str | None = None
    condition: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    energy_score: float | None = None
    mahalanobis_distance: float | None = None
    rejection_kind: Literal["irrelevant", "withheld"] | None = None
    rejection_reason: str | None = None
    inference_time_ms: float | None = None
    is_mock: bool

    @model_validator(mode="after")
    def enforce_result(self) -> "Prediction":
        if self.accepted:
            if not self.crop or not self.condition:
                raise ValueError("Accepted results require crop and condition")
            self.rejection_reason = None
            self.rejection_kind = None
        else:
            self.rejection_kind = self.rejection_kind or "withheld"
            self.crop = None
            self.condition = None
            self.confidence = None
            if not self.rejection_reason:
                raise ValueError("Rejected results require a reason")
        return self


class HistoryRecord(Prediction):
    id: int
    created_at: datetime
    file_name: str


class HistoryPage(BaseModel):
    items: list[HistoryRecord]
    total: int
    limit: int
    offset: int


class HistoryStats(BaseModel):
    total: int
    accepted: int
    rejected: int
    mock: int
