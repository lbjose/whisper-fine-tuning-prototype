"""
Main entry point for the Whisper Annotation Tool Streamlit application.

This module configures the Streamlit page and renders the primary UI tabs:
- Dataset Annotation
- Live Transcription
- Review Annotations
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ui_annotation import render_dataset_annotation
from app.ui_live import render_live_tab
from app.ui_review import render_review_tab
from app.ui_sidebar import render_sidebar

st.set_page_config(
    page_title="Whisper Annotation Tool",
    layout="wide"
)

st.title("Whisper Annotation Tool (Indian English)")

render_sidebar()

tab_dataset, tab_live, tab_review = st.tabs(
    ["📁 Dataset Annotation", "🎙️ Live Transcription", "📋 Review Annotations"]
)

with tab_dataset:
    # Render the dataset annotation interface.
    render_dataset_annotation()


with tab_live:
    # Render the live transcription interface.
    render_live_tab()


with tab_review:
    # Render the annotation review interface.
    render_review_tab()
