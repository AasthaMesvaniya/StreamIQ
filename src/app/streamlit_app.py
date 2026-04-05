from __future__ import annotations

import base64
import smtplib
import sys
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
LOGO_MARK_PATH = ASSETS_DIR / "streamiq_logo_mark.png"
LOGO_BANNER_PATH = ASSETS_DIR / "streamiq_logo_banner.png"

from src.app.bg_video import set_video_bg
from src.app.assistant_features import get_recommendation_titles, render_smart_assistant_page
from src.app.insights_features import render_insights_page
from src.app.user_store import (
    authenticate_user,
    create_user_session,
    delete_user,
    delete_user_session,
    get_all_users,
    get_total_users,
    get_user_by_session_token,
    init_users_db,
    register_user,
    update_user_role,
    update_user_status,
)
from src.models.anomaly import load_anomaly_model
from src.settings import (
    API_URL,
    EMAIL_APP_PASSWORD,
    EMAIL_SENDER,
    EMAIL_SMTP_HOST,
    EMAIL_SMTP_PORT,
    PROCESSED_DATA_DIR,
)


def normalize_api_url(value: str) -> str:
    cleaned = str(value or "").strip().strip('"').strip("'")
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    return cleaned.rstrip("/")


def get_api_candidates() -> list[str]:
    candidates: list[str] = []
    for value in (
        API_URL,
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8001",
        "http://localhost:8000",
        "http://localhost:8001",
    ):
        normalized = normalize_api_url(value)
        if normalized and normalized not in candidates:
            candidates.append(normalized)
    return candidates


def load_css() -> None:
    dark_mode = st.session_state.get("dark_mode", True)
    if dark_mode:
        bg_deep = "#020617"
        bg_card = "rgba(15, 23, 42, 0.72)"
        border_soft = "rgba(148, 163, 184, 0.18)"
        accent = "#facc15"
        text_soft = "#cbd5e1"
        text_main = "#ffffff"
        app_background = "transparent"
        sidebar_background = "rgba(2, 6, 23, 0.78)"
        input_background = "rgba(15, 23, 42, 0.62)"
        hero_background = "linear-gradient(130deg, rgba(15, 23, 42, 0.88), rgba(14, 116, 144, 0.45), rgba(234, 179, 8, 0.20))"
        card_background = "linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.72))"
    else:
        bg_deep = "#f8fafc"
        bg_card = "rgba(255, 255, 255, 0.86)"
        border_soft = "rgba(15, 23, 42, 0.12)"
        accent = "#0f172a"
        text_soft = "#475569"
        text_main = "#0f172a"
        app_background = "linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%)"
        sidebar_background = "rgba(255, 255, 255, 0.92)"
        input_background = "rgba(255, 255, 255, 0.95)"
        hero_background = "linear-gradient(130deg, rgba(255, 255, 255, 0.95), rgba(186, 230, 253, 0.9), rgba(253, 230, 138, 0.7))"
        card_background = "linear-gradient(145deg, rgba(255, 255, 255, 0.96), rgba(241, 245, 249, 0.92))"

    st.markdown(
        f"""
        <style>
        :root {{
            --bg-deep: {bg_deep};
            --bg-card: {bg_card};
            --border-soft: {border_soft};
            --accent: {accent};
            --accent-2: #38bdf8;
            --text-soft: {text_soft};
            --text-main: {text_main};
        }}

        .stApp {{
            color: var(--text-main);
            background: {app_background};
        }}

        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}

        h1, h2, h3 {{
            color: var(--accent);
            letter-spacing: 0.02em;
        }}

        p, li, label, div, span {{
            color: var(--text-main);
        }}

        .hero-card,
        .section-card {{
            background: {card_background};
            border: 1px solid var(--border-soft);
            border-radius: 20px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 24px 60px rgba(2, 6, 23, 0.28);
        }}

        .hero-card {{
            background: {hero_background};
        }}

        .muted-text {{
            color: var(--text-soft);
        }}

        .status-pill {{
            display: inline-block;
            margin-right: 0.5rem;
            margin-top: 0.5rem;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            font-size: 0.9rem;
            border: 1px solid var(--border-soft);
            background: {input_background};
        }}

        .about-hero {{
            position: relative;
            overflow: hidden;
            padding: 1.65rem;
            border-radius: 28px;
            background:
                radial-gradient(circle at top right, rgba(56, 189, 248, 0.16), transparent 32%),
                radial-gradient(circle at bottom left, rgba(249, 115, 22, 0.18), transparent 34%),
                {hero_background};
            border: 1px solid var(--border-soft);
            box-shadow: 0 26px 60px rgba(2, 6, 23, 0.18);
            margin-bottom: 1rem;
        }}

        .about-kicker {{
            display: inline-block;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.18);
            color: var(--text-main);
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.85rem;
        }}

        .about-title {{
            margin: 0 0 0.7rem 0;
            font-size: clamp(2rem, 4vw, 3rem);
            line-height: 1.05;
            color: var(--text-main);
        }}

        .about-lead {{
            margin: 0;
            max-width: 46rem;
            font-size: 1.03rem;
            line-height: 1.75;
            color: var(--text-soft);
        }}

        .about-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1rem;
            margin: 1.15rem 0 1.2rem 0;
        }}

        .about-stat-card,
        .about-feature-card {{
            border-radius: 22px;
            border: 1px solid var(--border-soft);
            background: {card_background};
            padding: 1.15rem 1.1rem;
            box-shadow: 0 18px 42px rgba(2, 6, 23, 0.12);
        }}

        .about-stat-label {{
            color: var(--text-soft);
            font-size: 0.86rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }}

        .about-stat-value {{
            color: var(--text-main);
            font-size: 2rem;
            font-weight: 800;
            line-height: 1;
            margin-bottom: 0.35rem;
        }}

        .about-stat-note {{
            color: var(--text-soft);
            font-size: 0.92rem;
            line-height: 1.55;
        }}

        .about-section-title {{
            margin: 1.1rem 0 0.8rem 0;
            color: var(--text-main);
            font-size: 1.18rem;
            font-weight: 800;
        }}

        .about-feature-card {{
            position: relative;
            overflow: hidden;
        }}

        .about-feature-icon {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 2.6rem;
            height: 2.6rem;
            border-radius: 16px;
            margin-bottom: 0.8rem;
            background: linear-gradient(145deg, rgba(249, 115, 22, 0.18), rgba(56, 189, 248, 0.18));
            border: 1px solid rgba(255, 255, 255, 0.06);
            color: var(--text-main);
            font-size: 1.12rem;
            font-weight: 700;
        }}

        .about-feature-title {{
            color: var(--text-main);
            font-size: 1.03rem;
            font-weight: 800;
            margin-bottom: 0.42rem;
        }}

        .about-feature-text {{
            color: var(--text-soft);
            font-size: 0.94rem;
            line-height: 1.65;
        }}

        .brand-caption {{
            color: var(--text-soft);
            text-align: center;
            margin-top: -0.5rem;
            margin-bottom: 1rem;
            font-size: 0.95rem;
        }}

        @keyframes brandFloat {{
            0% {{ transform: translateY(0px); opacity: 0.92; }}
            50% {{ transform: translateY(-4px); opacity: 1; }}
            100% {{ transform: translateY(0px); opacity: 0.92; }}
        }}

        @keyframes brandGlow {{
            0% {{ text-shadow: 0 0 0 rgba(56, 189, 248, 0.0); }}
            50% {{ text-shadow: 0 0 22px rgba(56, 189, 248, 0.22); }}
            100% {{ text-shadow: 0 0 0 rgba(56, 189, 248, 0.0); }}
        }}

        .sidebar-brand-wrap {{
            margin-top: -1.2rem;
            margin-bottom: 1rem;
            text-align: center;
        }}

        .sidebar-brand-logo {{
            width: 124px;
            height: 124px;
            margin: 0 auto 1rem auto;
            border-radius: 30px;
            overflow: hidden;
            background:
                radial-gradient(circle at top, rgba(255, 255, 255, 0.35), transparent 58%),
                {input_background};
            border: 1px solid var(--border-soft);
            box-shadow:
                0 24px 45px rgba(15, 23, 42, 0.28),
                0 0 0 1px rgba(255, 255, 255, 0.06) inset;
        }}

        .sidebar-brand-logo img {{
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }}

        @keyframes brandShimmer {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}

        .sidebar-brand-name {{
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: 0.01em;
            background: linear-gradient(90deg, #f8fafc, #f59e0b, #38bdf8, #f8fafc);
            background-size: 220% 220%;
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            animation: brandFloat 4.6s ease-in-out infinite, brandGlow 4.6s ease-in-out infinite, brandShimmer 7s ease-in-out infinite;
        }}

        .sidebar-brand-subtitle {{
            margin-top: 0.45rem;
            color: var(--text-soft);
            font-size: 0.95rem;
            line-height: 1.55;
            max-width: 15rem;
            margin-left: auto;
            margin-right: auto;
        }}

        .sidebar-section-title {{
            margin: 1.1rem 0 0.65rem 0;
            color: var(--text-main);
            font-size: 0.9rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            font-weight: 800;
        }}

        .theme-switch-title {{
            margin: 0.45rem 0 0.45rem 0;
            color: var(--text-main);
            font-size: 1rem;
            font-weight: 800;
        }}

        .theme-toggle-link {{
            display: block;
            text-decoration: none;
            margin-bottom: 0.85rem;
        }}

        .theme-toggle-pill {{
            position: relative;
            min-height: 4.1rem;
            display: flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.35rem;
            border: 1px solid var(--border-soft);
            overflow: hidden;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }}

        .theme-toggle-pill:hover {{
            transform: translateY(-1px);
            border-color: rgba(56, 189, 248, 0.35);
            box-shadow: 0 14px 28px rgba(15, 23, 42, 0.18);
        }}

        .theme-toggle-pill.is-dark {{
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.98), rgba(15, 23, 42, 0.95));
        }}

        .theme-toggle-pill.is-light {{
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(226, 232, 240, 0.94));
        }}

        .theme-toggle-knob {{
            position: absolute;
            top: 0.34rem;
            width: 3.35rem;
            height: 3.35rem;
            border-radius: 999px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.35rem;
            box-shadow: 0 10px 22px rgba(15, 23, 42, 0.24);
            transition: all 0.22s ease;
        }}

        .theme-toggle-pill.is-dark .theme-toggle-knob {{
            right: 0.34rem;
            background: linear-gradient(180deg, rgba(100, 116, 139, 0.92), rgba(51, 65, 85, 1));
            color: #f8fafc;
        }}

        .theme-toggle-pill.is-light .theme-toggle-knob {{
            left: 0.34rem;
            background: linear-gradient(180deg, rgba(255, 255, 255, 1), rgba(226, 232, 240, 1));
            color: #f59e0b;
        }}

        .theme-toggle-copy {{
            width: 100%;
            font-weight: 800;
            font-size: 0.98rem;
            letter-spacing: 0.06em;
            line-height: 1.08;
        }}

        .theme-toggle-pill.is-dark .theme-toggle-copy {{
            padding-left: 1rem;
            padding-right: 4.25rem;
            text-align: left;
            color: rgba(241, 245, 249, 0.92);
        }}

        .theme-toggle-pill.is-light .theme-toggle-copy {{
            padding-left: 4.25rem;
            padding-right: 1rem;
            text-align: right;
            color: rgba(15, 23, 42, 0.88);
        }}

        .stButton > button {{
            border: none;
            border-radius: 12px;
            background: linear-gradient(90deg, #f59e0b, #f97316);
            color: white;
            font-weight: 600;
            padding: 0.65rem 1rem;
        }}

        .stButton > button:hover {{
            background: linear-gradient(90deg, #f97316, #ea580c);
        }}

        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input,
        .stSelectbox div[data-baseweb="select"] > div {{
            border-radius: 12px;
            background: {input_background};
            color: var(--text-main);
        }}

        section[data-testid="stSidebar"] {{
            border-right: 1px solid var(--border-soft);
            background: {sidebar_background};
        }}

        section[data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            margin-top: 0.25rem;
            min-height: 2.95rem;
            border-radius: 16px;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.15);
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] > label {{
            display: none;
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {{
            gap: 0.5rem;
            width: 100%;
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {{
            position: relative;
            width: 100%;
            box-sizing: border-box;
            border: 1px solid var(--border-soft);
            background: {input_background};
            border-radius: 18px;
            padding: 0.86rem 0.95rem 0.86rem 1.05rem;
            transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease;
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label::before {{
            content: "";
            width: 0.72rem;
            height: 0.72rem;
            border-radius: 999px;
            display: inline-block;
            margin-right: 0.75rem;
            background: rgba(148, 163, 184, 0.24);
            border: 1px solid rgba(148, 163, 184, 0.3);
            box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.06);
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {{
            transform: translateX(3px);
            border-color: rgba(56, 189, 248, 0.35);
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
            background: linear-gradient(90deg, rgba(249, 115, 22, 0.2), rgba(56, 189, 248, 0.2));
            border-color: rgba(249, 115, 22, 0.52);
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.22);
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked)::before {{
            background: linear-gradient(180deg, #fb7185, #ef4444);
            border-color: rgba(255, 255, 255, 0.22);
            box-shadow: 0 0 0 4px rgba(239, 68, 68, 0.14);
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {{
            display: none;
        }}

        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {{
            margin: 0;
            font-size: 1.03rem;
            font-weight: 600;
            color: var(--text-main);
        }}

        </style>
        """,
        unsafe_allow_html=True,
    )


def get_logo_mark_base64() -> str | None:
    if not LOGO_MARK_PATH.exists():
        return None
    return base64.b64encode(LOGO_MARK_PATH.read_bytes()).decode("ascii")


def render_sidebar_brand(title: str, subtitle: str) -> None:
    logo_base64 = get_logo_mark_base64()
    image_html = (
        f'<img src="data:image/png;base64,{logo_base64}" alt="{title} logo" />'
        if logo_base64
        else ""
    )
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand-wrap">
            <div class="sidebar-brand-logo">{image_html}</div>
            <div class="sidebar-brand-name">{title}</div>
            <div class="sidebar-brand-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_menu_label(value: str) -> str:
    label_icons = {
        "Home": "⌂",
        "Smart Assistant": "✦",
        "Insights": "◫",
        "About": "ℹ",
        "Search": "⌕",
        "Sentiment Analysis": "◔",
        "Movie Recommendation": "▷",
        "Popularity Prediction": "★",
        "Anomaly Detection": "⚠",
        "Admin Home": "⌂",
        "Insights Hub": "◫",
        "User Management": "☰",
        "Analytics Reports": "▣",
        "Anomaly Monitoring": "⚠",
    }
    return f"{label_icons.get(value, '•')}  {value}"


def render_theme_pill() -> None:
    dark_mode = st.session_state.get("dark_mode", True)
    next_theme = "light" if dark_mode else "dark"
    state_class = "is-dark" if dark_mode else "is-light"
    state_label = "DARK<br>MODE" if dark_mode else "LIGHT<br>MODE"
    state_icon = "&#9790;" if dark_mode else "&#9728;"
    toggle_href = build_query_string({"theme": next_theme})
    st.sidebar.markdown(
        f"""
        <div class="theme-switch-title">Theme</div>
        <a class="theme-toggle-link" href="{toggle_href}">
            <div class="theme-toggle-pill {state_class}">
                <div class="theme-toggle-knob">{state_icon}</div>
                <div class="theme-toggle-copy">{state_label}</div>
            </div>
        </a>
        """,
        unsafe_allow_html=True,
    )


def render_login_brand() -> None:
    brand_col_left, brand_col_center, brand_col_right = st.columns([1.2, 1.6, 1.2])
    with brand_col_center:
        if LOGO_BANNER_PATH.exists():
            st.image(str(LOGO_BANNER_PATH), width=250)
        st.markdown('<div class="brand-caption">AI-powered entertainment intelligence</div>', unsafe_allow_html=True)


def render_about_page() -> None:
    stats = [
        ("Movies", f"{get_total_movies():,}", "Catalog intelligence built on cleaned movie metadata."),
        ("Reviews", f"{get_total_reviews():,}", "Sentiment-ready text samples powering audience insight."),
        ("Ratings", f"{get_total_ratings():,}", "Collaborative preference signals for recommendations."),
        ("Anomalies", f"{get_total_anomalies():,}", "Engagement spikes and unusual trends detected locally."),
    ]
    features = [
        ("01", "Sentiment Intelligence", "Analyze review tone quickly and surface confidence-backed audience reactions."),
        ("02", "Movie Recommendations", "Discover similar titles and genre-driven suggestions from your existing data."),
        ("03", "Popularity Forecasting", "Estimate entertainment performance using model-backed popularity signals."),
        ("04", "Anomaly Monitoring", "Spot unusual engagement behavior from social and trending content patterns."),
        ("05", "Smart Assistant", "Use natural language prompts instead of jumping across multiple technical tools."),
        ("06", "Insights Dashboard", "Present charts and analytics in a cleaner, demo-friendly storytelling format."),
    ]

    hero_html = """
    <div class="about-hero">
        <div class="about-kicker">Entertainment AI Showcase</div>
        <h1 class="about-title">About StreamIQ</h1>
        <p class="about-lead">
            StreamIQ is a polished entertainment intelligence platform that brings together a Streamlit interface,
            a FastAPI backend, and local machine learning models into one clear experience for analysis,
            recommendation, monitoring, and presentation.
        </p>
    </div>
    """
    st.markdown(hero_html, unsafe_allow_html=True)

    st.markdown('<div class="about-grid">', unsafe_allow_html=True)
    for label, value, note in stats:
        st.markdown(
            f"""
            <div class="about-stat-card">
                <div class="about-stat-label">{label}</div>
                <div class="about-stat-value">{value}</div>
                <div class="about-stat-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="about-section-title">What Makes StreamIQ Strong</div>', unsafe_allow_html=True)
    st.markdown('<div class="about-grid">', unsafe_allow_html=True)
    for icon, title, text in features:
        st.markdown(
            f"""
            <div class="about-feature-card">
                <div class="about-feature-icon">{icon}</div>
                <div class="about-feature-title">{title}</div>
                <div class="about-feature-text">{text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def send_email_notification(to_email: str, subject: str, body: str) -> tuple[bool, str]:
    if not EMAIL_SENDER or not EMAIL_APP_PASSWORD:
        return False, "Email notifications are disabled."

    try:
        message = MIMEText(body)
        message["Subject"] = subject
        message["From"] = EMAIL_SENDER
        message["To"] = to_email

        with smtplib.SMTP(EMAIL_SMTP_HOST, EMAIL_SMTP_PORT, timeout=20) as server:
            server.starttls()
            server.login(EMAIL_SENDER, EMAIL_APP_PASSWORD)
            server.send_message(message)

        return True, "Email sent successfully."
    except Exception as exc:
        return False, f"Email sending failed: {exc}"


def safe_json(response: requests.Response) -> dict:
    try:
        return response.json()
    except Exception:
        return {"detail": response.text}


@st.cache_data(show_spinner=False)
def load_processed_csv(file_name: str) -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / file_name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_api_health() -> dict:
    errors: list[str] = []
    for base_url in get_api_candidates():
        try:
            response = requests.get(f"{base_url}/health", timeout=(0.75, 1.5))
            data = safe_json(response)
            if response.status_code == 200:
                data["base_url"] = base_url
                return data
            errors.append(f"{base_url}: {data.get('detail', 'Health check failed.')}")
        except Exception as exc:
            errors.append(f"{base_url}: {exc}")

    return {
        "status": "down",
        "detail": " | ".join(errors) if errors else "No API candidates available.",
        "models": {},
        "base_url": None,
    }


def api_request(method: str, path: str, **kwargs) -> requests.Response:
    health = fetch_api_health()
    preferred = normalize_api_url(health.get("base_url") if isinstance(health, dict) else "")
    candidates = []
    if preferred:
        candidates.append(preferred)
    for candidate in get_api_candidates():
        if candidate not in candidates:
            candidates.append(candidate)

    last_exception: Exception | None = None
    cleaned_path = path if path.startswith("/") else f"/{path}"
    for base_url in candidates:
        try:
            return requests.request(method, f"{base_url}{cleaned_path}", timeout=10, **kwargs)
        except Exception as exc:
            last_exception = exc

    if last_exception is not None:
        raise last_exception
    raise RuntimeError("No API URL candidates are configured.")


def summarize_health_detail(detail: str) -> str:
    message = str(detail or "").lower()
    if "timed out" in message:
        return "Backend is running slowly or not responding right now."
    if "refused" in message or "unable to connect" in message:
        return "Backend service is not running on the expected local port."
    if "failed to parse" in message:
        return "Backend URL configuration is invalid."
    if not detail:
        return "Backend service is currently unavailable."
    return "Backend service is currently unavailable."


@st.cache_resource(show_spinner=False)
def bootstrap_app() -> bool:
    init_users_db()
    return True


@st.cache_data(ttl=300, show_spinner=False)
def get_total_anomalies() -> int:
    df = load_processed_csv("youtube_trending_clean.csv")
    model = load_anomaly_model()

    if df.empty or model is None:
        return 0

    likes = df["likes"] if "likes" in df.columns else pd.Series([0] * len(df))
    views = df["views"] if "views" in df.columns else pd.Series([1] * len(df))

    if "comment_count" in df.columns:
        comments = df["comment_count"]
    elif "comments" in df.columns:
        comments = df["comments"]
    else:
        comments = pd.Series([0] * len(df))

    features = pd.DataFrame(
        {
            "like_view_ratio": likes / (views + 1),
            "comments_view_ratio": comments / (views + 1),
        }
    ).fillna(0)

    predictions = model.predict(features)
    return int((predictions == -1).sum())


def get_total_movies() -> int:
    return int(len(load_processed_csv("movies_clean.csv")))


def get_total_reviews() -> int:
    return int(len(load_processed_csv("reviews_clean.csv")))


def get_total_ratings() -> int:
    return int(len(load_processed_csv("ratings_clean.csv")))


def get_available_genres() -> list[str]:
    movies = load_processed_csv("movies_clean.csv")
    if movies.empty or "genres" not in movies.columns:
        return ["Action", "Comedy", "Drama", "Romance", "Thriller"]

    genres: set[str] = set()
    for value in movies["genres"].dropna().astype(str):
        for genre in value.split("|"):
            cleaned = genre.strip()
            if cleaned and cleaned != "(no genres listed)":
                genres.add(cleaned)

    return sorted(genres) or ["Action", "Comedy", "Drama", "Romance", "Thriller"]


def should_render_video_background() -> bool:
    if not st.session_state.get("dark_mode", True):
        return False
    if not st.session_state.get("logged_in", False):
        return True
    if st.session_state.get("role") == "Admin":
        return st.session_state.get("admin_menu", "Admin Home") == "Admin Home"
    return st.session_state.get("user_menu", "Home") in {"Home", "About"}


def initialize_session_state() -> None:
    defaults = {
        "logged_in": False,
        "current_session_token": "",
        "dark_mode": True,
        "user_id": None,
        "username": "",
        "email": "",
        "role": "",
        "assistant_messages": [
            {
                "role": "assistant",
                "content": (
                    "I can help with movie recommendations, review sentiment, popularity checks, "
                    "anomaly detection, and analytics charts.\n\n"
                    "Try prompts like:\n"
                    "- Recommend 5 sci-fi movies from the 1990s\n"
                    "- Analyze sentiment: This movie was amazing and emotional\n"
                    "- Predict popularity for a drama movie from 2022 with rating 4.3\n"
                    "- Detect anomaly for like ratio 0.02 and comment ratio 0.001\n"
                    "- Show me a chart of movie genres"
                ),
            }
        ],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def apply_logged_in_user(user: dict, session_token: str | None = None) -> None:
    st.session_state.logged_in = True
    st.session_state.user_id = user["id"]
    st.session_state.username = user["username"]
    st.session_state.email = user["email"]
    st.session_state.role = user["role"]
    st.session_state.current_session_token = session_token or st.session_state.get("current_session_token", "")


def set_query_param(key: str, value: str | None) -> None:
    params = dict(st.query_params)
    if value is None or value == "":
        params.pop(key, None)
    else:
        params[key] = value
    st.query_params.clear()
    for param_key, param_value in params.items():
        st.query_params[param_key] = param_value


def build_query_string(overrides: dict[str, str | None]) -> str:
    params = dict(st.query_params)
    for key, value in overrides.items():
        if value is None or value == "":
            params.pop(key, None)
        else:
            params[key] = value

    normalized: list[tuple[str, str]] = []
    for key, value in params.items():
        if isinstance(value, list):
            for item in value:
                normalized.append((str(key), str(item)))
        else:
            normalized.append((str(key), str(value)))

    return "?" + urlencode(normalized, doseq=True) if normalized else "?"


def restore_theme_from_query_params() -> None:
    theme_value = str(st.query_params.get("theme", "")).lower()
    if theme_value == "light":
        st.session_state.dark_mode = False
    elif theme_value == "dark":
        st.session_state.dark_mode = True
    else:
        set_query_param("theme", "dark" if st.session_state.get("dark_mode", True) else "light")


def restore_login_from_query_params() -> None:
    if st.session_state.logged_in:
        return

    session_token = st.query_params.get("session", "")
    if not session_token:
        return

    user = get_user_by_session_token(session_token)
    if user and user.get("status") != "Blocked":
        apply_logged_in_user(user, session_token)
    else:
        set_query_param("session", None)


def render_theme_toggle(location_key: str) -> None:
    st.sidebar.markdown(
        """
        <div class="theme-switch-title">
            <span>Appearance</span>
            <div class="theme-switch-icons"><span>☀</span><span>🌙</span></div>
        </div>
        <div class="theme-switch-caption">Tap sun for light mode or moon for dark mode.</div>
        """,
        unsafe_allow_html=True,
    )
    light_col, dark_col = st.sidebar.columns(2)
    light_clicked = light_col.button(
        "☀ Light",
        key=f"theme_light_{location_key}",
        use_container_width=True,
        disabled=not st.session_state.get("dark_mode", True),
    )
    dark_clicked = dark_col.button(
        "🌙 Dark",
        key=f"theme_dark_{location_key}",
        use_container_width=True,
        disabled=st.session_state.get("dark_mode", True),
    )

    if light_clicked and st.session_state.get("dark_mode", True):
        st.session_state.dark_mode = False
        set_query_param("theme", "light")
        st.rerun()
    if dark_clicked and not st.session_state.get("dark_mode", True):
        st.session_state.dark_mode = True
        set_query_param("theme", "dark")
        st.rerun()


def render_theme_toggle(location_key: str) -> None:
    dark_mode = st.session_state.get("dark_mode", True)
    sun_class = "theme-switch-icon" if dark_mode else "theme-switch-icon active"
    moon_class = "theme-switch-icon active" if dark_mode else "theme-switch-icon"
    st.sidebar.markdown(
        f"""
        <div class="theme-switch-title">Theme</div>
        <div class="theme-switch-shell">
            <span class="{sun_class}">☀</span>
            <span class="{moon_class}">🌙</span>
        </div>
        <div class="theme-switch-caption">Use one switch: sun is light mode, moon is dark mode.</div>
        """,
        unsafe_allow_html=True,
    )
    selected = st.sidebar.toggle(
        "Theme",
        value=dark_mode,
        key=f"dark_mode_toggle_{location_key}",
        label_visibility="collapsed",
    )
    if selected != dark_mode:
        st.session_state.dark_mode = selected
        set_query_param("theme", "dark" if selected else "light")
        st.rerun()


def logout_user() -> None:
    delete_user_session(st.session_state.get("current_session_token"))
    set_query_param("session", None)
    for key, value in {
        "logged_in": False,
        "current_session_token": "",
        "user_id": None,
        "username": "",
        "email": "",
        "role": "",
    }.items():
        st.session_state[key] = value
    st.rerun()


def render_system_status() -> None:
    health = fetch_api_health()
    api_online = health.get("status") == "ok"
    email_online = bool(EMAIL_SENDER and EMAIL_APP_PASSWORD)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("System Status")
    col1, col2 = st.columns(2)
    col1.metric("API", "Online" if api_online else "Offline")
    col2.metric("Email Alerts", "Enabled" if email_online else "Disabled")

    if api_online:
        models = health.get("models", {})
        pills = []
        for label, enabled in models.items():
            status_text = "ready" if enabled else "missing"
            pills.append(f'<span class="status-pill">{label}: {status_text}</span>')
        st.markdown("".join(pills), unsafe_allow_html=True)
    else:
        st.warning(summarize_health_detail(health.get("detail", "")))

    st.markdown("</div>", unsafe_allow_html=True)


@st.cache_data(ttl=300, show_spinner=False)
def search_movies(query: str) -> pd.DataFrame:
    movies = load_processed_csv("movies_clean.csv")
    if movies.empty:
        return pd.DataFrame()

    movies = movies.copy()
    movies["search_text"] = (
        movies.get("title", pd.Series(index=movies.index, dtype="object")).fillna("").astype(str)
        + " "
        + movies.get("genres", pd.Series(index=movies.index, dtype="object")).fillna("").astype(str)
    ).str.lower()

    stop_words = {"show", "find", "movie", "movies", "please", "me", "a", "an", "the"}
    words = [word for word in query.lower().split() if word not in stop_words]
    if not words:
        return pd.DataFrame()

    results = movies
    for word in words:
        results = results[results["search_text"].str.contains(word, na=False)]

    columns = [column for column in ["title", "genres"] if column in results.columns]
    return results[columns].head(20)


def login_page() -> None:
    render_theme_pill()
    render_login_brand()
    st.title("StreamIQ")
    st.caption("Sign in to use the dashboard and analytics tools.")

    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form", clear_on_submit=False):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")

        if submitted:
            user = authenticate_user(email, password)
            if not user:
                st.error("Invalid email or password.")
                return

            if user["status"] == "Blocked":
                st.error("Your account is blocked. Please contact the admin.")
                return

            session_token = create_user_session(user["id"])
            st.query_params["session"] = session_token
            apply_logged_in_user(user, session_token)

            _, email_message = send_email_notification(
                user["email"],
                "StreamIQ Login Alert",
                (
                    "A login was detected on your StreamIQ account.\n\n"
                    f"Email: {user['email']}\n"
                    f"Role: {user['role']}\n"
                    f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                ),
            )
            st.success("Login successful.")
            if email_message != "Email sent successfully.":
                st.info(email_message)
            st.rerun()

    with tab_register:
        with st.form("register_form", clear_on_submit=False):
            username = st.text_input("Username")
            email = st.text_input("Email", key="register_email")
            password = st.text_input("Password", type="password", key="register_password")
            confirm_password = st.text_input("Confirm Password", type="password")
            submitted = st.form_submit_button("Create Account")

        if submitted:
            if password != confirm_password:
                st.error("Passwords do not match.")
                return

            success, message = register_user(username, email, password)
            if not success:
                st.error(message)
                return

            _, email_message = send_email_notification(
                email.strip().lower(),
                "Welcome to StreamIQ",
                (
                    "Your StreamIQ account has been created successfully.\n\n"
                    f"Email: {email.strip().lower()}\n"
                    f"Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                ),
            )
            st.success(message)
            if email_message != "Email sent successfully.":
                st.info(email_message)


def user_dashboard() -> None:
    render_sidebar_brand("StreamIQ", "Entertainment intelligence dashboard")
    render_theme_pill()
    if st.sidebar.button("Logout"):
        logout_user()

    st.sidebar.markdown('<div class="sidebar-section-title">User Menu</div>', unsafe_allow_html=True)
    menu = st.sidebar.radio(
        "User Menu",
        [
            "Home",
            "Smart Assistant",
            "Insights",
            "About",
            "Search",
            "Sentiment Analysis",
            "Movie Recommendation",
            "Popularity Prediction",
            "Anomaly Detection",
        ],
        label_visibility="collapsed",
        format_func=format_menu_label,
        key="user_menu",
    )

    if menu == "Home":
        st.markdown(
            f"""
            <div class="hero-card">
                <h1>Welcome, {st.session_state.username}</h1>
                <p class="muted-text">
                    StreamIQ now combines direct tools with a smart assistant and interactive insights,
                    inspired by modern entertainment AI demos while staying grounded in your real datasets.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif menu == "Smart Assistant":
        render_smart_assistant_page()

    elif menu == "Insights":
        render_insights_page()

    elif menu == "About":
        render_about_page()

    elif menu == "Search":
        st.header("Movie Search")
        with st.form("search_form"):
            query = st.text_input("Search by title or genre", placeholder="Example: sci fi comedy")
            search_submitted = st.form_submit_button("Search")
        if search_submitted:
            results = search_movies(query)
            if results.empty:
                st.warning("No matching movies found.")
            else:
                st.success(f"Found {len(results)} matching movie(s).")
                st.dataframe(results, use_container_width=True)

    elif menu == "Sentiment Analysis":
        st.header("Review Sentiment Analysis")
        with st.form("sentiment_form"):
            review = st.text_area("Enter a movie review", height=160)
            sentiment_submitted = st.form_submit_button("Analyze Sentiment")
        if sentiment_submitted:
            if not review.strip():
                st.warning("Please enter review text.")
                return

            try:
                response = api_request(
                    "POST",
                    "/predict_sentiment",
                    json={"text": review},
                )
                data = safe_json(response)
                if response.status_code != 200:
                    st.error(data.get("detail", "Sentiment analysis failed."))
                else:
                    st.success(f"Sentiment: {data.get('sentiment', 'Unknown')}")
                    st.info(f"Confidence: {data.get('confidence', 'Unavailable')}")
                    if data.get("confidence_score") is not None:
                        st.write(f"Confidence score: {data['confidence_score']:.4f}")
            except Exception as exc:
                st.error(f"API request failed: {exc}")

    elif menu == "Movie Recommendation":
        st.header("Movie Recommendation")
        with st.form("recommendation_form"):
            movie = st.text_input("Describe what you want", placeholder="Example: 5 sci-fi movies from the 1990s")
            recommendation_submitted = st.form_submit_button("Recommend")
        if recommendation_submitted:
            if not movie.strip():
                st.warning("Please enter your preference.")
                return

            titles, intro = get_recommendation_titles(movie)
            if titles:
                st.success(intro)
                for title in titles:
                    st.write(f"- {title}")
            else:
                st.warning("No recommendations found.")

    elif menu == "Popularity Prediction":
        st.header("Popularity Prediction")
        genre_options = get_available_genres()
        with st.form("popularity_form"):
            release_year = st.number_input("Release Year", min_value=1900, max_value=2035, value=2020)
            avg_rating = st.number_input("Average Rating", min_value=0.0, max_value=5.0, value=4.0, step=0.1)
            genre = st.selectbox("Primary Genre", genre_options, index=genre_options.index("Drama") if "Drama" in genre_options else 0)
            popularity_submitted = st.form_submit_button("Predict Popularity")

        if popularity_submitted:
            try:
                response = api_request(
                    "POST",
                    "/predict_popularity",
                    json={"features": {"release_year": release_year, "avg_rating": avg_rating, "genre": genre}},
                )
                data = safe_json(response)
                if response.status_code != 200:
                    st.error(data.get("detail", "Popularity prediction failed."))
                else:
                    st.success(f"Predicted engagement proxy: {data.get('predicted_engagement', 0)}")
                    st.info(f"Popularity score: {data.get('popularity_score', 0)} / 100")
                    st.caption("This estimate uses the trained popularity model built from the MovieLens data.")
            except Exception as exc:
                st.error(f"API request failed: {exc}")

    elif menu == "Anomaly Detection":
        st.header("Engagement Anomaly Detection")
        with st.form("anomaly_form"):
            like_ratio = st.number_input(
                "Like / View Ratio",
                min_value=0.0,
                value=0.0200,
                step=0.0010,
                format="%.4f",
            )
            comment_ratio = st.number_input(
                "Comment / View Ratio",
                min_value=0.0,
                value=0.0010,
                step=0.0005,
                format="%.4f",
            )
            anomaly_submitted = st.form_submit_button("Detect Anomaly")
        if anomaly_submitted:
            try:
                response = api_request(
                    "POST",
                    "/detect_anomaly",
                    json={
                        "like_view_ratio": like_ratio,
                        "comments_view_ratio": comment_ratio,
                    },
                )
                data = safe_json(response)
                if response.status_code != 200:
                    st.error(data.get("detail", "Anomaly detection failed."))
                else:
                    if data.get("is_anomaly"):
                        st.error("Anomaly detected.")
                    else:
                        st.success("Activity looks normal.")

                    st.write(f"Prediction value: {data.get('prediction')}")
                    st.write(f"Anomaly score: {data.get('anomaly_score', 0):.6f}")
            except Exception as exc:
                st.error(f"API request failed: {exc}")


def admin_dashboard() -> None:
    render_sidebar_brand("StreamIQ Admin", "Control center and analytics")
    render_theme_pill()
    if st.sidebar.button("Logout"):
        logout_user()

    st.sidebar.markdown('<div class="sidebar-section-title">Admin Menu</div>', unsafe_allow_html=True)
    menu = st.sidebar.radio(
        "Admin Menu",
        [
            "Admin Home",
            "Insights Hub",
            "User Management",
            "Analytics Reports",
            "Anomaly Monitoring",
        ],
        label_visibility="collapsed",
        format_func=format_menu_label,
        key="admin_menu",
    )

    if menu == "Admin Home":
        st.title("Admin Dashboard")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Movies", get_total_movies())
        col2.metric("Reviews", get_total_reviews())
        col3.metric("Ratings", get_total_ratings())
        col4.metric("Anomalies", get_total_anomalies())
        col5.metric("Users", get_total_users())
        render_system_status()

    elif menu == "Insights Hub":
        render_insights_page()

    elif menu == "User Management":
        st.header("User Management")
        users_df = get_all_users()
        st.dataframe(users_df, use_container_width=True)

        editable_users = users_df[users_df["role"] != "Admin"]
        if editable_users.empty:
            st.info("No non-admin users are available.")
            return

        user_options = {
            f"{row['id']} - {row['username']} ({row['email']})": int(row["id"])
            for _, row in editable_users.iterrows()
        }
        selected_label = st.selectbox("Select User", list(user_options.keys()))
        selected_user_id = user_options[selected_label]

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Delete User"):
                delete_user(selected_user_id)
                st.success("User deleted successfully.")
                st.rerun()
        with col2:
            if st.button("Block User"):
                update_user_status(selected_user_id, "Blocked")
                st.success("User blocked successfully.")
                st.rerun()
        with col3:
            if st.button("Unblock User"):
                update_user_status(selected_user_id, "Active")
                st.success("User unblocked successfully.")
                st.rerun()

        new_role = st.selectbox("Change Role", ["User", "Moderator"])
        if st.button("Update Role"):
            update_user_role(selected_user_id, new_role)
            st.success("User role updated successfully.")
            st.rerun()

    elif menu == "Analytics Reports":
        st.header("Analytics Reports")
        st.write(f"Total movies: {get_total_movies()}")
        st.write(f"Total reviews: {get_total_reviews()}")
        st.write(f"Total ratings: {get_total_ratings()}")
        st.write(f"Detected anomalies: {get_total_anomalies()}")
        st.write(f"Registered users: {get_total_users()}")

    elif menu == "Anomaly Monitoring":
        st.header("Anomaly Monitoring")
        st.info(f"Total anomalies detected in the dataset: {get_total_anomalies()}")


def main() -> None:
    st.set_page_config(
        page_title="StreamIQ Dashboard",
        page_icon=str(LOGO_MARK_PATH) if LOGO_MARK_PATH.exists() else None,
        layout="wide",
    )

    initialize_session_state()
    restore_theme_from_query_params()
    load_css()
    if should_render_video_background():
        set_video_bg()
    bootstrap_app()
    restore_login_from_query_params()

    if not st.session_state.logged_in:
        login_page()
    elif st.session_state.role == "Admin":
        admin_dashboard()
    else:
        user_dashboard()


if __name__ == "__main__":
    main()
