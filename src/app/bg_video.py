from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st


VIDEO_PATH = Path(__file__).with_name("roll.mp4")


@st.cache_data(show_spinner=False)
def _load_video_base64(video_path: str) -> str | None:
    path = Path(video_path)
    if not path.exists():
        return None

    return base64.b64encode(path.read_bytes()).decode("ascii")


def set_video_bg() -> None:
    video_base64 = _load_video_base64(str(VIDEO_PATH))
    if not video_base64:
        return

    st.markdown(
        f"""
        <style>
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        .main {{
            background: transparent !important;
        }}

        .block-container {{
            position: relative;
            z-index: 10;
        }}

        [data-testid="stSidebar"] {{
            background: rgba(2, 6, 23, 0.78) !important;
        }}

        #bg-video {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            object-fit: cover;
            z-index: -2;
            pointer-events: none;
        }}

        #bg-overlay {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background: rgba(2, 6, 23, 0.42);
            z-index: -1;
            pointer-events: none;
        }}
        </style>

        <video autoplay muted loop playsinline id="bg-video">
            <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
        </video>
        <div id="bg-overlay"></div>
        """,
        unsafe_allow_html=True,
    )
