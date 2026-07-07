"""In-memory and optional Redis-backed recommendation cache."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import redis.asyncio as aioredis

from observability import get_logger, timed

if TYPE_CHECKING:
    from agents.race_engineer_agent import EngineerRecommendation

logger = get_logger(__name__)

DEFAULT_MAX_RECOMMENDATIONS = 10
REDIS_LIST_KEY = "f1:recommendations:latest"


class RecommendationStore:
    """Store the latest N race-engineer recommendations.

    Uses an in-process ``deque`` for ultra-low-latency reads. When Redis
    is available, recommendations are also persisted to a capped list so
    they survive process restarts.

    Args:
        max_items: Maximum recommendations to retain.
        redis_client: Optional async Redis client.
        redis_available: Whether Redis is connected.
    """

    def __init__(
        self,
        max_items: int = DEFAULT_MAX_RECOMMENDATIONS,
        redis_client: aioredis.Redis | None = None,
        redis_available: bool = False,
    ) -> None:
        self._max_items = max_items
        self._memory: deque[EngineerRecommendation] = deque(maxlen=max_items)
        self._redis = redis_client
        self._redis_available = redis_available

    @property
    def max_items(self) -> int:
        """Maximum stored recommendations."""
        return self._max_items

    @property
    def count(self) -> int:
        """Current number of stored recommendations."""
        return len(self._memory)

    @staticmethod
    def _serialize(recommendation: EngineerRecommendation) -> str:
        """Convert recommendation to JSON for Redis storage."""
        payload = asdict(recommendation)
        payload["generated_at"] = recommendation.generated_at.isoformat()
        return json.dumps(payload)

    @staticmethod
    def _deserialize(raw: str) -> EngineerRecommendation:
        """Restore recommendation from JSON."""
        from agents.race_engineer_agent import EngineerRecommendation

        data: dict[str, Any] = json.loads(raw)
        generated_at = data["generated_at"]
        if isinstance(generated_at, str):
            from datetime import datetime

            data["generated_at"] = datetime.fromisoformat(generated_at)
        return EngineerRecommendation(**data)

    @timed("recommendation_store_add")
    async def add(self, recommendation: EngineerRecommendation) -> None:
        """Persist a new recommendation to memory and optionally Redis."""
        self._memory.append(recommendation)

        if self._redis_available and self._redis is not None:
            try:
                await self._redis.lpush(
                    REDIS_LIST_KEY,
                    self._serialize(recommendation),
                )
                await self._redis.ltrim(REDIS_LIST_KEY, 0, self._max_items - 1)
            except Exception as exc:
                logger.warning(
                    "redis_recommendation_store_failed",
                    alert_id=recommendation.alert_id,
                    error=str(exc),
                )

    @timed("recommendation_store_get_latest")
    def get_latest(self, limit: int | None = None) -> list[EngineerRecommendation]:
        """Return the most recent recommendations (newest first).

        Args:
            limit: Max items to return (defaults to store capacity).

        Returns:
            Recommendations ordered newest → oldest.
        """
        cap = limit if limit is not None else self._max_items
        items = list(self._memory)
        return list(reversed(items[-cap:]))

    async def hydrate_from_redis(self) -> int:
        """Load recommendations from Redis into memory on startup.

        Returns:
            Number of items hydrated.
        """
        if not self._redis_available or self._redis is None:
            return 0

        try:
            raw_items = await self._redis.lrange(REDIS_LIST_KEY, 0, self._max_items - 1)
            hydrated = 0
            for raw in reversed(raw_items):
                try:
                    self._memory.append(self._deserialize(raw))
                    hydrated += 1
                except (json.JSONDecodeError, TypeError, KeyError) as exc:
                    logger.warning("recommendation_hydrate_skip", error=str(exc))
            if hydrated:
                logger.info("recommendations_hydrated_from_redis", count=hydrated)
            return hydrated
        except Exception as exc:
            logger.warning("recommendation_hydrate_failed", error=str(exc))
            return 0
