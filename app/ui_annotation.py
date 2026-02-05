"""
Dataset annotation UI for the Whisper fine-tuning prototype.

This module implements the human-in-the-loop workflow for reviewing
and correcting pre-annotated speech transcripts, with optional
on-demand Whisper inference to assist annotation.
"""

import streamlit as st
import soundfile as sf


from db import repository as repo
from app.whisper_utils import run_whisper


def render_dataset_annotation():
    """
    Render the dataset annotation interface.

    Displays a single pending audio sample at a time and allows the
    annotator to:
    - Review the ground-truth transcript
    - Optionally run Whisper inference as a reference
    - Edit and approve the final transcription
    - Skip samples when necessary

    Annotation state is persisted via the repository layer, and
    Whisper predictions are cached to avoid repeated inference.
    """
    row = repo.get_next_pending_clip()

    if row is None:
        st.success("All clips annotated 🎉")
        return

    (
        row_id,
        audio_path,
        ground_truth,
        predicted_text,
        *_,
    ) = row

    # _ contains language, source, speaker_id, noise can be used later if needed

    audio, sr = sf.read(audio_path)
    st.audio(audio, sample_rate=sr)

    prediction = predicted_text

    if not prediction:
        if st.button("▶ Run Whisper Inference", key=f"dataset_run_whisper_{row_id}"):
            with st.spinner("Running Whisper..."):
                prediction = run_whisper(audio, sr)
                repo.save_whisper_prediction(row_id, prediction)

    # Ground truth shown by default
    st.text_area(
        "Ground Truth",
        ground_truth,
        disabled=True,
        height=120,
    )

    if prediction:
        st.text_area(
            "Whisper Prediction",
            prediction,
            disabled=True,
            height=120,
        )

    base_text = prediction if prediction else ground_truth
    corrected = st.text_area(
        "Final Transcription",
        base_text,
        height=120,
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Approve & Next", type="primary"):
            repo.update_dataset_annotation(
                row_id,
                prediction,
                corrected,
                "annotated",
            )
            st.rerun()

    with col2:
        if st.button("Skip"):
            repo.update_dataset_annotation(
                row_id,
                prediction,
                "",
                "skipped",
            )
            st.rerun()
