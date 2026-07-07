"""Real-time F1 Race Engineer Streamlit dashboard (Layer 8)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings

settings = get_settings()
API_BASE_URL = os.getenv("API_BASE_URL", settings.api_base_url)
HEALTH_URL = f"{API_BASE_URL}/health"
RECOMMENDATIONS_URL = f"{API_BASE_URL}/api/v1/recommendations/latest"
POLL_INTERVAL_SECONDS = 2

SEVERITY_STYLES = {
    "engine": {
        "border": "#ff2d2d",
        "bg": "linear-gradient(135deg, #2a0a0a 0%, #1a1010 100%)",
        "badge": "#ff2d2d",
        "label": "ENGINE CRITICAL",
    },
    "brakes": {
        "border": "#ffc400",
        "bg": "linear-gradient(135deg, #2a2200 0%, #1a1810 100%)",
        "badge": "#ffc400",
        "label": "BRAKES WARNING",
    },
    "general": {
        "border": "#00e5ff",
        "bg": "linear-gradient(135deg, #0a1a2a 0%, #101418 100%)",
        "badge": "#00e5ff",
        "label": "SYSTEM ADVISORY",
    },
}


def inject_theme() -> None:
    """Inject dark F1-themed CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Inter:wght@400;600&display=swap');

        .stApp {
            background: radial-gradient(ellipse at top, #141820 0%, #080a0f 55%, #040508 100%);
            color: #e8ecf2;
        }

        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {
            display: none;
        }

        .block-container {
            max-width: 100%;
            padding-top: 2rem;
            padding-left: 3rem;
            padding-right: 3rem;
        }

        h1, h2, h3 {
            font-family: 'Orbitron', sans-serif !important;
            letter-spacing: 0.04em;
        }

        .f1-hero {
            font-family: 'Orbitron', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #ff1e1e, #ff6b00, #ffd000);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
        }

        .f1-subtitle {
            color: #8b95a8;
            font-size: 0.95rem;
            margin-bottom: 1.5rem;
        }

        .rec-card {
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            margin-bottom: 1rem;
            border-left: 5px solid;
            font-family: 'Inter', sans-serif;
            box-shadow: 0 8px 24px rgba(0,0,0,0.35);
        }

        .rec-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #0a0a0a;
            margin-bottom: 0.5rem;
        }

        .rec-title {
            font-size: 1.05rem;
            font-weight: 600;
            margin: 0.3rem 0;
            color: #f4f6fa;
        }

        .rec-action {
            color: #c8d0dc;
            font-size: 0.92rem;
            line-height: 1.5;
        }

        .rec-meta {
            color: #6b7689;
            font-size: 0.78rem;
            margin-top: 0.6rem;
        }

        .status-pill {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: #12241a;
            color: #3ddc84;
            border: 1px solid #1f4d35;
        }

        div[data-testid="stMetric"] {
            background: #0f131b;
            border: 1px solid #1c2433;
            border-radius: 10px;
            padding: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_card(item: dict[str, Any]) -> None:
    """Render a single recommendation card with severity styling."""
    severity = item.get("severity", "general")
    style = SEVERITY_STYLES.get(severity, SEVERITY_STYLES["general"])
    driver = item.get("driver") or "—"
    session = item.get("session") or "—"
    generated = item.get("generated_at", "")[:19].replace("T", " ")

    st.markdown(
        f"""
        <div class="rec-card" style="border-color:{style['border']}; background:{style['bg']};">
            <span class="rec-badge" style="background:{style['badge']};">{style['label']}</span>
            <div class="rec-title">Rule {item.get('rule_id')} — {item.get('rule_title')}</div>
            <div class="rec-action">{item.get('recommendation')}</div>
            <div class="rec-meta">
                Driver {driver} · Session {session} · Score {item.get('retrieval_score', 0):.1f}
                · {generated} UTC
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def check_api_status() -> bool:
    """Probe API liveness for the status metric."""
    try:
        with httpx.Client(timeout=3.0) as client:
            response = client.get(HEALTH_URL)
            response.raise_for_status()
            return response.json().get("status") == "healthy"
    except httpx.HTTPError:
        return False


def fetch_recommendations() -> list[dict[str, Any]]:
    """Poll latest recommendations from the API."""
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(RECOMMENDATIONS_URL)
            response.raise_for_status()
            return response.json().get("items", [])
    except httpx.HTTPError:
        return []


@st.fragment(run_every=POLL_INTERVAL_SECONDS)
def live_radio_feed() -> None:
    """Auto-refreshing race engineer recommendation panel."""
    items = fetch_recommendations()
    api_online = check_api_status()

    col1, col2, col3 = st.columns(3)
    col1.metric("Live Alerts", len(items))
    col2.metric("Poll Interval", f"{POLL_INTERVAL_SECONDS}s")
    col3.metric("API", "Connected" if api_online else "Offline")

    st.markdown("### Race Engineer Radio")
    st.markdown(
        '<span class="status-pill">● LIVE — polling recommendations</span>',
        unsafe_allow_html=True,
    )

    if not items:
        st.info(
            "Awaiting live telemetry. Start the stream simulator to feed the pit wall — "
            "anomaly alerts will appear here automatically."
        )
        return

    for item in items:
        render_recommendation_card(item)


def main() -> None:
    """Dashboard entry point."""
    st.set_page_config(
        page_title="F1 Race Engineer",
        page_icon="🏎️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_theme()

    st.markdown('<div class="f1-hero">F1 TELEMETRY · RACE ENGINEER RADIO</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="f1-subtitle">Live automated anomaly detection &amp; AI pit-wall radio</div>',
        unsafe_allow_html=True,
    )

    live_radio_feed()


if __name__ == "__main__":
    main()
