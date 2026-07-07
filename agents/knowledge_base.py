"""RAG retrieval over the F1 troubleshooting manual for local LLM context."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from observability import get_logger, timed

logger = get_logger(__name__)

RULE_SPLIT_PATTERN = re.compile(r"\n(?=Rule \d+)")


@dataclass(frozen=True)
class KnowledgeChunk:
    """A single rule/chunk from the troubleshooting manual."""

    rule_id: str
    title: str
    content: str
    keywords: frozenset[str]


@dataclass(frozen=True)
class RetrievalResult:
    """Top-ranked knowledge chunk with relevance score."""

    chunk: KnowledgeChunk
    score: float


class F1KnowledgeBase:
    """In-memory knowledge base backed by ``mock_f1_manual.txt``.

    Retrieves relevant troubleshooting rules via keyword overlap and
    telemetry heuristics, then formats structured context blocks for
    the local Ollama Race Engineer LLM.
    """

    def __init__(self, manual_path: Path) -> None:
        self._manual_path = manual_path
        self._chunks = self._load_manual(manual_path)
        logger.info(
            "knowledge_base_loaded",
            manual_path=str(manual_path),
            chunks=len(self._chunks),
        )

    @property
    def chunks(self) -> list[KnowledgeChunk]:
        """All loaded knowledge chunks."""
        return list(self._chunks)

    @timed("load_f1_manual")
    def _load_manual(self, manual_path: Path) -> list[KnowledgeChunk]:
        """Parse the manual file into structured rule chunks."""
        if not manual_path.exists():
            raise FileNotFoundError(f"F1 manual not found: {manual_path}")

        text = manual_path.read_text(encoding="utf-8")
        raw_chunks = [
            chunk.strip()
            for chunk in RULE_SPLIT_PATTERN.split(text)
            if chunk.strip().startswith("Rule ")
        ]

        parsed: list[KnowledgeChunk] = []
        for raw in raw_chunks:
            lines = raw.splitlines()
            header = lines[0]
            match = re.match(r"Rule (\d+) — (.+)", header)
            rule_id = match.group(1) if match else "000"
            title = match.group(2) if match else header
            content = "\n".join(lines)
            keywords = frozenset(re.findall(r"[a-zA-Z]{3,}", content.lower()))
            parsed.append(
                KnowledgeChunk(
                    rule_id=rule_id,
                    title=title,
                    content=content,
                    keywords=keywords,
                )
            )
        return parsed

    def _telemetry_heuristic_boost(
        self,
        chunk: KnowledgeChunk,
        features: dict[str, float],
    ) -> float:
        """Apply domain heuristics to boost relevant rules."""
        speed = features.get("Speed", 0.0)
        rpm = features.get("RPM", 0.0)
        throttle = features.get("Throttle", 0.0)
        brake = features.get("Brake", 0.0)
        gear = features.get("nGear", 0.0)
        drs = features.get("DRS", 0.0)

        boost = 0.0

        if "clutch" in chunk.title.lower() and rpm > 10_000 and speed < 200:
            boost += 5.0
        if "brake" in chunk.title.lower() and brake > 70:
            boost += 4.0
        if "overspeed" in chunk.title.lower() and rpm > 12_000:
            boost += 4.0
        if "power" in chunk.title.lower() and throttle > 85 and speed < 180:
            boost += 3.5
        if "drs" in chunk.title.lower() and drs >= 1 and throttle > 90:
            boost += 3.0
        if "gear" in chunk.title.lower() and gear <= 3 and rpm > 10_000:
            boost += 3.0
        if "general" in chunk.title.lower():
            boost += 0.5

        return boost

    @timed("rag_retrieve")
    def retrieve(
        self,
        query: str,
        features: dict[str, float],
        top_k: int = 2,
    ) -> list[RetrievalResult]:
        """Retrieve the top-k most relevant manual chunks for a query.

        Args:
            query: Free-text query built from telemetry context.
            features: Telemetry feature dict for heuristic boosting.
            top_k: Number of chunks to return.

        Returns:
            Ranked retrieval results.
        """
        query_tokens = frozenset(re.findall(r"[a-zA-Z]{3,}", query.lower()))
        results: list[RetrievalResult] = []

        for chunk in self._chunks:
            overlap = len(query_tokens & chunk.keywords)
            heuristic = self._telemetry_heuristic_boost(chunk, features)
            score = overlap + heuristic
            if score > 0:
                results.append(RetrievalResult(chunk=chunk, score=score))

        results.sort(key=lambda item: item.score, reverse=True)
        if not results:
            fallback = self._chunks[-1]  # General Anomaly rule
            results = [RetrievalResult(chunk=fallback, score=0.1)]

        top = results[:top_k]
        logger.info(
            "rag_retrieval_complete",
            query_preview=query[:120],
            top_rules=[r.chunk.rule_id for r in top],
            top_scores=[round(r.score, 2) for r in top],
        )
        return top

    def format_telemetry_block(
        self,
        features: dict[str, float],
        *,
        driver: str | None = None,
        session: str | None = None,
        reconstruction_error: float | None = None,
        threshold: float | None = None,
    ) -> str:
        """Format raw telemetry into a structured prompt block."""
        lines = [
            "## LIVE TELEMETRY",
            f"- Driver: {driver or 'unknown'}",
            f"- Session: {session or 'unknown'}",
            f"- Speed: {features.get('Speed', 0.0):.1f} km/h",
            f"- RPM: {features.get('RPM', 0.0):.0f}",
            f"- Gear: {int(features.get('nGear', 0.0))}",
            f"- Throttle: {features.get('Throttle', 0.0):.1f}%",
            f"- Brake: {features.get('Brake', 0.0):.1f}%",
            f"- DRS: {'OPEN' if features.get('DRS', 0.0) >= 1 else 'CLOSED'}",
        ]
        if reconstruction_error is not None:
            lines.append(f"- Reconstruction Error: {reconstruction_error:.6f}")
        if threshold is not None:
            lines.append(f"- Anomaly Threshold: {threshold:.6f}")
        return "\n".join(lines)

    def format_rules_block(self, retrieved: list[RetrievalResult]) -> str:
        """Format retrieved troubleshooting rules for the LLM system prompt."""
        if not retrieved:
            return "## TROUBLESHOOTING RULES\nNo matching rules found."

        sections = ["## TROUBLESHOOTING RULES (retrieved from F1 manual)"]
        for result in retrieved:
            chunk = result.chunk
            sections.append(
                f"\n### Rule {chunk.rule_id} — {chunk.title} "
                f"(relevance score: {result.score:.1f})\n{chunk.content}"
            )
        return "\n".join(sections)

    def build_system_prompt(
        self,
        features: dict[str, float],
        retrieved: list[RetrievalResult],
        *,
        driver: str | None = None,
        session: str | None = None,
        reconstruction_error: float | None = None,
        threshold: float | None = None,
    ) -> str:
        """Build the strict system prompt for the Race Engineer LLM.

        Combines live telemetry and retrieved manual rules into a single
        context block that grounds the local Ollama model.
        """
        telemetry_block = self.format_telemetry_block(
            features,
            driver=driver,
            session=session,
            reconstruction_error=reconstruction_error,
            threshold=threshold,
        )
        rules_block = self.format_rules_block(retrieved)

        return (
            "You are an F1 Race Engineer on the pit-wall radio.\n"
            "An ONNX autoencoder has flagged an anomaly in live car telemetry.\n\n"
            f"{telemetry_block}\n\n"
            f"{rules_block}\n\n"
            "## OUTPUT FORMAT (STRICT — NO EXCEPTIONS)\n"
            "You are an F1 Race Engineer. Output ONLY the exact radio transmission to the driver. "
            "Do NOT include any explanations, preambles, markdown formatting, or meta-commentary. "
            "Provide nothing but the raw radio message.\n\n"
            "Rules:\n"
            "- Maximum 2 sentences.\n"
            "- Start with urgency (e.g. 'Box box!', 'Heads up!', 'Copy copy!').\n"
            "- Name the likely failure mode and give ONE immediate action.\n"
            "- Use ONLY facts from the telemetry and rules above.\n"
            "- No bullet points. No quotation marks wrapping the message. No 'Over.' sign-off unless natural.\n"
            "- NEVER write phrases like 'In an urgent radio message', 'Here is', 'The driver should', "
            "or describe what you are doing — speak directly TO the driver on radio."
        )

    def extract_action(self, chunk: KnowledgeChunk) -> str:
        """Extract the Action line from a rule chunk."""
        for line in chunk.content.splitlines():
            if line.strip().startswith("Action:"):
                return line.strip().removeprefix("Action:").strip()
        return "Monitor telemetry and report to pit wall."

    def build_fallback_recommendation(self, retrieved: list[RetrievalResult]) -> str:
        """Build a keyword-based recommendation when Ollama is unavailable.

        Uses the top retrieved rule's Action line, prefixed with an
        urgent radio-style opener.
        """
        if not retrieved:
            return (
                "Copy copy! Anomaly detected — box this lap for a full systems check."
            )

        top = retrieved[0]
        action = self.extract_action(top.chunk)
        return (
            f"Box box! {top.chunk.title} suspected — {action}"
        )

    def build_retrieval_query(
        self,
        features: dict[str, float],
        *,
        driver: str | None = None,
        session: str | None = None,
        reconstruction_error: float | None = None,
    ) -> str:
        """Build a free-text retrieval query from anomaly context."""
        return (
            f"Anomaly detected for driver {driver or 'unknown'} "
            f"in session {session or 'unknown'}. "
            f"Speed {features.get('Speed', 0):.0f} RPM {features.get('RPM', 0):.0f} "
            f"Gear {features.get('nGear', 0):.0f} Throttle {features.get('Throttle', 0):.0f} "
            f"Brake {features.get('Brake', 0):.0f} DRS {features.get('DRS', 0):.0f}. "
            f"Reconstruction error {reconstruction_error or 0.0:.6f}."
        )
