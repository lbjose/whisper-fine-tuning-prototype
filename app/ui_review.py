"""
Annotation review UI.

Provides a read-only view of recently approved annotations
to support data inspection, quality checks, and demos.
"""
import soundfile as sf
import streamlit as st

from db import repository as repo


def render_review_tab():
    """
    Render a review interface for approved annotations,
    allowing playback and correction edits.
    """
    if "review_idx" not in st.session_state:
        st.session_state.review_idx = 0

    rows = repo.get_recent_annotations(limit=50)

    if not rows:
        st.info("No approved annotations yet.")
        return

    idx = st.session_state.review_idx % len(rows)
    # row = rows[idx]
    (
        row_id,
        audio_path,
        ground_truth,
        predicted,
        corrected,
        source_type,
        created_at,
    ) = rows[idx]

    st.markdown("### 🎧 Audio Sample")
    audio, sr = sf.read(audio_path)
    st.audio(audio, sample_rate=sr)

    if ground_truth:
        st.text_area(
            "Ground Truth",
            ground_truth,
            disabled=True,
            key=f"gt_{source_type}_{row_id}",
        )

    if predicted:
        st.text_area(
            "Whisper Prediction",
            predicted,
            disabled=True,
            key=f"pred_{source_type}_{row_id}",
        )

    updated_text = st.text_area(
        "Final Transcription",
        corrected or "",
        key=f"final_{source_type}_{row_id}",
    )

    if st.button(
        "Approve",
        key=f"approve_{source_type}_{row_id}",
    ):
        repo.update_annotation_text(
            row_id=row_id,
            corrected_text=updated_text,
            source_type=source_type,
        )
        st.session_state.review_idx += 1
        st.success("Changes saved")
        st.rerun()
    st.markdown("---")
