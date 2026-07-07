"""Anomaly alert pub/sub with Redis and in-memory fallback."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import redis.asyncio as aioredis

from config.settings import get_settings
from observability import get_logger, timed

logger = get_logger(__name__)


@dataclass(frozen=True)
class AnomalyAlert:
    """Anomaly alert envelope published to Redis or the fallback queue."""

    alert_id: str
    published_at: datetime
    driver: str | None
    session: str | None
    reconstruction_error: float
    threshold: float
    features: dict[str, float]

    def to_json(self) -> str:
        """Serialize alert to a JSON string for Redis pub/sub."""
        payload = asdict(self)
        payload["published_at"] = self.published_at.isoformat()
        return json.dumps(payload)

    @classmethod
    def from_json(cls, raw: str | bytes) -> AnomalyAlert:
        """Deserialize alert from JSON."""
        data: dict[str, Any] = json.loads(raw)
        published_at = data["published_at"]
        if isinstance(published_at, str):
            data["published_at"] = datetime.fromisoformat(published_at)
        return cls(**data)


class AlertPublisher:
    """Publish and subscribe to anomaly alerts via Redis with graceful fallback.

    When Redis is unreachable, alerts are routed through an in-process
    ``asyncio.Queue`` so the cognitive layer can still operate locally.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        channel: str | None = None,
    ) -> None:
        settings = get_settings()
        self._redis_url = redis_url or settings.redis_url
        self._channel = channel or settings.redis_anomaly_channel
        self._redis: aioredis.Redis | None = None
        self._pubsub: aioredis.client.PubSub | None = None
        self._redis_available = False
        self._fallback_queue: asyncio.Queue[AnomalyAlert] = asyncio.Queue()

    @property
    def channel(self) -> str:
        """Redis pub/sub channel name."""
        return self._channel

    @property
    def redis_available(self) -> bool:
        """Whether a live Redis connection is active."""
        return self._redis_available

    @property
    def redis_client(self) -> aioredis.Redis | None:
        """Underlying async Redis client, if connected."""
        return self._redis

    @property
    def fallback_queue(self) -> asyncio.Queue[AnomalyAlert]:
        """In-memory queue used when Redis is unavailable."""
        return self._fallback_queue

    @timed("redis_connect")
    async def connect(self) -> None:
        """Attempt Redis connection; fall back silently on failure."""
        try:
            client = aioredis.from_url(
                self._redis_url,
                encoding="utf-8",
                decode_responses=True,
            )
            await client.ping()
            self._redis = client
            self._redis_available = True
            logger.info(
                "redis_connected",
                redis_url=self._redis_url,
                channel=self._channel,
            )
        except Exception as exc:
            self._redis = None
            self._redis_available = False
            logger.warning(
                "redis_unavailable_fallback",
                redis_url=self._redis_url,
                error=str(exc),
            )

    async def close(self) -> None:
        """Close Redis pub/sub and client connections."""
        if self._pubsub is not None:
            await self._pubsub.unsubscribe(self._channel)
            await self._pubsub.close()
            self._pubsub = None
        if self._redis is not None:
            await self._redis.close()
            self._redis = None
        self._redis_available = False
        logger.info("redis_connections_closed")

    @timed("publish_anomaly_alert")
    async def publish(self, alert: AnomalyAlert) -> None:
        """Publish an alert to Redis and/or the fallback queue."""
        published_to_redis = False

        if self._redis_available and self._redis is not None:
            try:
                await self._redis.publish(self._channel, alert.to_json())
                published_to_redis = True
            except Exception as exc:
                logger.warning(
                    "redis_publish_failed",
                    alert_id=alert.alert_id,
                    error=str(exc),
                )
                self._redis_available = False

        if not published_to_redis:
            await self._fallback_queue.put(alert)

        logger.warning(
            "anomaly_alert_published",
            alert_id=alert.alert_id,
            driver=alert.driver,
            session=alert.session,
            reconstruction_error=round(alert.reconstruction_error, 8),
            threshold=round(alert.threshold, 8),
            channel=self._channel if published_to_redis else "fallback:queue",
        )

    async def subscribe(self) -> AsyncIterator[AnomalyAlert]:
        """Yield anomaly alerts from Redis or the fallback queue."""
        if self._redis_available and self._redis is not None:
            try:
                async for alert in self._subscribe_redis():
                    yield alert
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "redis_subscriber_switching_to_fallback",
                    error=str(exc),
                )
                self._redis_available = False

        logger.info("alert_subscriber_using_fallback_queue")
        while True:
            alert = await self._fallback_queue.get()
            yield alert

    async def _subscribe_redis(self) -> AsyncIterator[AnomalyAlert]:
        """Subscribe to the Redis anomaly channel."""
        if self._redis is None:
            return

        self._pubsub = self._redis.pubsub()
        await self._pubsub.subscribe(self._channel)
        logger.info("redis_subscribed", channel=self._channel)

        async for message in self._pubsub.listen():
            if message is None or message.get("type") != "message":
                continue
            try:
                yield AnomalyAlert.from_json(message["data"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                logger.warning(
                    "alert_deserialization_failed",
                    error=str(exc),
                )
