"""Pydantic schemas for race engineer recommendations."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


SeverityLevel = Literal["engine", "brakes", "general"]


class RecommendationItem(BaseModel):
    """A single race engineer recommendation exposed via the API."""

    alert_id: str
    driver: str | None
    session: str | None
    rule_id: str
    rule_title: str
    recommendation: str
    retrieval_score: float
    generated_at: datetime
    telemetry_features: dict[str, float]
    severity: SeverityLevel = Field(
        description="Visual severity bucket for dashboard styling",
    )


class RecommendationsLatestResponse(BaseModel):
    """Response payload for GET /api/v1/recommendations/latest."""

    count: int
    max_items: int
    items: list[RecommendationItem]


def classify_severity(rule_title: str) -> SeverityLevel:
    """Map a rule title to a dashboard severity colour bucket."""
    title = rule_title.lower()
    if any(
        keyword in title
        for keyword in ("engine", "clutch", "overspeed", "power", "gear", "drs")
    ):
        return "engine"
    if "brake" in title:
        return "brakes"
    return "general"
