"""Race Engineer cognitive agent (Layer 4) — RAG + local Ollama LLM."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import ollama

from agents.knowledge_base import F1KnowledgeBase, RetrievalResult
from config.settings import get_settings
from observability import get_logger, timed
from services.alert_publisher import AlertPublisher, AnomalyAlert
from services.recommendation_store import RecommendationStore

logger = get_logger(__name__)

# Common LLM meta-commentary prefixes to strip from radio output.
_META_PREFIX_PATTERN = re.compile(
    r"^(?:"
    r"in an urgent radio message[,:]?\s*"
    r"|here(?:'s| is) (?:the |your )?(?:urgent )?(?:radio )?(?:message|transmission)[,:]?\s*"
    r"|the (?:urgent )?radio (?:message|transmission) (?:is|to the driver)[,:]?\s*"
    r"|radio message[,:]?\s*"
    r")+",
    re.IGNORECASE,
)


def sanitize_radio_message(raw: str) -> str:
    """Strip whitespace, quotes, and common meta-commentary from LLM output.

    Args:
        raw: Raw string returned by the LLM.

    Returns:
        Cleaned radio transmission suitable for display and storage.
    """
    text = raw.strip()

    # Remove markdown code fences if the model wraps output.
    text = re.sub(r"^```(?:\w*\n)?", "", text)
    text = re.sub(r"\n?```$", "", text)
    text = text.strip()

    # Strip surrounding straight and smart quotes (repeat for nested quotes).
    quote_pairs = [
        ('"', '"'),
        ("'", "'"),
        ("\u201c", "\u201d"),
        ("\u2018", "\u2019"),
    ]
    for _ in range(3):
        changed = False
        for open_q, close_q in quote_pairs:
            if text.startswith(open_q) and text.endswith(close_q) and len(text) > 2:
                text = text[len(open_q) : -len(close_q)].strip()
                changed = True
        if not changed:
            break

    # Remove leading meta-commentary the model sometimes adds.
    text = _META_PREFIX_PATTERN.sub("", text).strip()

    return text


@dataclass(frozen=True)
class EngineerRecommendation:
    """Actionable recommendation produced by the Race Engineer agent."""

    alert_id: str
    driver: str | None
    session: str | None
    rule_id: str
    rule_title: str
    recommendation: str
    retrieval_score: float
    generated_at: datetime
    telemetry_features: dict[str, float]


class RaceEngineerAgent:
    """Subscribes to anomaly alerts and generates Race Engineer radio calls.

    Pipeline per alert:
    1. Retrieve relevant rules from ``F1KnowledgeBase`` (keyword RAG).
    2. Build a strict system prompt with telemetry + rules.
    3. Generate an in-character response via ``ollama.AsyncClient().chat()``.
    4. Fall back to keyword-based actions if Ollama is offline.

    Args:
        publisher: Shared alert publisher (publish + subscribe).
        knowledge_base: Optional pre-loaded knowledge base.
        store: Optional recommendation cache.
        ollama_client: Optional injected Ollama async client (for tests).
    """

    def __init__(
        self,
        publisher: AlertPublisher,
        knowledge_base: F1KnowledgeBase | None = None,
        store: RecommendationStore | None = None,
        ollama_client: ollama.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()
        self._publisher = publisher
        self._kb = knowledge_base or F1KnowledgeBase(settings.f1_manual_path)
        self._store = store or RecommendationStore(
            max_items=settings.recommendations_max_count,
            redis_client=publisher.redis_client,
            redis_available=publisher.redis_available,
        )
        self._ollama = ollama_client or ollama.AsyncClient(host=settings.ollama_host)
        self._ollama_model = settings.ollama_model
        self._listener_task: asyncio.Task[None] | None = None

        logger.info(
            "race_engineer_agent_initialized",
            manual_path=str(settings.f1_manual_path),
            redis_available=publisher.redis_available,
            store_capacity=self._store.max_items,
            ollama_host=settings.ollama_host,
            ollama_model=self._ollama_model,
        )

    @property
    def store(self) -> RecommendationStore:
        """Recommendation cache (memory + optional Redis)."""
        return self._store

    @timed("ollama_chat")
    async def _generate_llm_response(
        self,
        system_prompt: str,
        retrieved: list[RetrievalResult],
    ) -> tuple[str, str]:
        """Call Ollama to generate an urgent Race Engineer radio message.

        Args:
            system_prompt: Grounded context (telemetry + manual rules).
            retrieved: Retrieved rules (used for fallback).

        Returns:
            Tuple of (recommendation text, source tag: ``ollama`` or ``fallback``).
        """
        try:
            response: dict[str, Any] = await self._ollama.chat(
                model=self._ollama_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            "Transmit to the driver now. "
                            "Output ONLY the raw radio words — nothing else."
                        ),
                    },
                ],
                options={
                    "temperature": 0.3,
                    "num_predict": 120,
                },
            )
            content = sanitize_radio_message(
                response.get("message", {}).get("content", "")
            )
            if not content:
                raise ValueError("Ollama returned an empty response")

            logger.info(
                "ollama_response_generated",
                model=self._ollama_model,
                response_preview=content[:120],
            )
            return content, "ollama"

        except Exception as exc:
            fallback = self._kb.build_fallback_recommendation(retrieved)
            logger.warning(
                "ollama_unavailable_fallback",
                model=self._ollama_model,
                error=str(exc),
                fallback_preview=fallback[:120],
            )
            return fallback, "fallback"

    @timed("generate_recommendation")
    async def _generate_recommendation(
        self,
        alert: AnomalyAlert,
    ) -> EngineerRecommendation:
        """Run RAG retrieval and generate a Race Engineer recommendation."""
        query = self._kb.build_retrieval_query(
            alert.features,
            driver=alert.driver,
            session=alert.session,
            reconstruction_error=alert.reconstruction_error,
        )
        retrieved = self._kb.retrieve(query, alert.features, top_k=2)
        top = retrieved[0]

        system_prompt = self._kb.build_system_prompt(
            alert.features,
            retrieved,
            driver=alert.driver,
            session=alert.session,
            reconstruction_error=alert.reconstruction_error,
            threshold=alert.threshold,
        )

        recommendation_text, source = await self._generate_llm_response(
            system_prompt,
            retrieved,
        )

        logger.info(
            "recommendation_source",
            alert_id=alert.alert_id,
            source=source,
            rule_id=top.chunk.rule_id,
        )

        return EngineerRecommendation(
            alert_id=alert.alert_id,
            driver=alert.driver,
            session=alert.session,
            rule_id=top.chunk.rule_id,
            rule_title=top.chunk.title,
            recommendation=recommendation_text,
            retrieval_score=top.score,
            generated_at=datetime.now(UTC),
            telemetry_features=dict(alert.features),
        )

    @timed("handle_anomaly_alert")
    async def handle_alert(self, alert: AnomalyAlert) -> EngineerRecommendation:
        """Process a single anomaly alert and return a recommendation."""
        recommendation = await self._generate_recommendation(alert)
        await self._store.add(recommendation)

        logger.info(
            "race_engineer_recommendation",
            alert_id=alert.alert_id,
            driver=alert.driver,
            rule_id=recommendation.rule_id,
            rule_title=recommendation.rule_title,
            recommendation=recommendation.recommendation,
            retrieval_score=round(recommendation.retrieval_score, 2),
        )
        return recommendation

    async def _listen_loop(self) -> None:
        """Background loop: subscribe to alerts and generate recommendations."""
        logger.info("race_engineer_listener_started")
        try:
            async for alert in self._publisher.subscribe():
                try:
                    await self.handle_alert(alert)
                except Exception as exc:
                    logger.error(
                        "alert_handling_failed",
                        alert_id=alert.alert_id,
                        error=str(exc),
                    )
        except asyncio.CancelledError:
            logger.info("race_engineer_listener_cancelled")
            raise

    def start(self) -> None:
        """Start the background listener as an asyncio task."""
        if self._listener_task is not None and not self._listener_task.done():
            logger.warning("race_engineer_listener_already_running")
            return
        self._listener_task = asyncio.create_task(
            self._listen_loop(),
            name="race_engineer_listener",
        )
        logger.info("race_engineer_listener_task_created")

    async def stop(self) -> None:
        """Cancel the background listener task."""
        if self._listener_task is None:
            return
        self._listener_task.cancel()
        try:
            await self._listener_task
        except asyncio.CancelledError:
            pass
        self._listener_task = None
        logger.info("race_engineer_listener_stopped")

    def get_latest_recommendations(
        self,
        limit: int | None = None,
    ) -> list[EngineerRecommendation]:
        """Return the most recent stored recommendations (newest first)."""
        return self._store.get_latest(limit=limit)

    def latest_recommendation(self) -> EngineerRecommendation | None:
        """Return the most recent recommendation, if any."""
        items = self._store.get_latest(limit=1)
        return items[0] if items else None

    async def hydrate_store(self) -> int:
        """Load recommendations from Redis into memory on startup."""
        return await self._store.hydrate_from_redis()
