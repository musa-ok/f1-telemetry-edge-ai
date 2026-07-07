"""Race engineer recommendation API routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_race_engineer_agent
from app.api.schemas.recommendations import (
    RecommendationItem,
    RecommendationsLatestResponse,
    classify_severity,
)
from agents.race_engineer_agent import RaceEngineerAgent

router = APIRouter(prefix="/api/v1/recommendations", tags=["recommendations"])


@router.get(
    "/latest",
    response_model=RecommendationsLatestResponse,
    summary="Get latest race engineer recommendations",
)
async def get_latest_recommendations(
    agent: Annotated[RaceEngineerAgent, Depends(get_race_engineer_agent)],
    limit: int = Query(default=10, ge=1, le=10, description="Max items to return"),
) -> RecommendationsLatestResponse:
    """Return the most recent RAG-generated recommendations.

    Results are served from the in-memory store (backed by Redis when
    available) and ordered newest first.
    """
    stored = agent.get_latest_recommendations(limit=limit)
    items = [
        RecommendationItem(
            alert_id=rec.alert_id,
            driver=rec.driver,
            session=rec.session,
            rule_id=rec.rule_id,
            rule_title=rec.rule_title,
            recommendation=rec.recommendation,
            retrieval_score=rec.retrieval_score,
            generated_at=rec.generated_at,
            telemetry_features=rec.telemetry_features,
            severity=classify_severity(rec.rule_title),
        )
        for rec in stored
    ]
    return RecommendationsLatestResponse(
        count=len(items),
        max_items=agent.store.max_items,
        items=items,
    )
