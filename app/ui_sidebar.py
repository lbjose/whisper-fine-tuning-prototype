"""
Sidebar UI components for the Whisper annotation application.

This module defines the Streamlit sidebar layout, including
project information, annotation progress, and controls to
queue model training runs via an external orchestrator.
"""
import json
import os

import requests
import streamlit as st

from db import repository as repo

MIN_SAMPLES = 1
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def render_sidebar():
    """
        Render the Streamlit sidebar for the application.

        Displays:
        - Project overview and metadata
        - Dataset and base model information
        - Annotation progress summary
        - Training parameter controls and trigger button

        Note:
        The sidebar is read-only with respect to training logic.
        It only collects parameters and queues training requests;
        actual training is handled asynchronously by an external orchestrator.
    """
    with st.sidebar:
        # st.sidebar.title("Whisper FineTuning Prototype")
        st.sidebar.title("🛠️ Whisper Annotation & Fine-Tuning")
        # st.header("About")

        st.markdown(
            """
            This application demonstrates a **human-in-the-loop ASR workflow** for
            adapting OpenAI Whisper to **Indian English accents**.

            **What happens here:**
            - Whisper generates a transcription
            - Humans review and correct errors
            - Verified data is stored separately for fine-tuning

            **Why this matters:**
            - Real-world accents differ from benchmark data
            - High-quality annotations improve model performance
            - LoRA fine-tuning enables training on limited GPUs

            **Other Info:**
            - Dataset: AI4Bharat Svarah + Own Recordings
            - Model: openai/whisper-small
            ---
            """,
            unsafe_allow_html=True
        )

        st.subheader("🚀 Model Training")

        approved = repo.get_approved_count()
        st.write(f"Approved samples: **{approved}**")

        epochs = st.slider("Epochs", 1, 10, 3)
        learning_rate = st.selectbox(
            "Learning Rate",
            [1e-5, 5e-5, 1e-4],
            index=2,
        )
        lora_r = st.selectbox("LoRA Rank", [8, 16, 32], index=1)
        batch_size = st.selectbox("Batch Size", [1, 2, 4, 8, 16], index=1)

        if approved < MIN_SAMPLES:
            st.button("Train Model", disabled=True)
            st.caption("Not enough data yet")
        else:
            if st.button("Train Model"):
                payload = json.dumps(
                    {
                        "params": {
                            "model_name": "openai/whisper-small",
                            "language": "en",
                            "task": "transcribe",
                            "sample_rate": 16000,
                            "max_audio_seconds": 30,
                            "batch_size": batch_size,
                            "gradient_accumulation_steps": 8,
                            "num_epochs": epochs,
                            "learning_rate": learning_rate,
                            "lora_r": lora_r,
                            "lora_alpha": 32,
                            "lora_dropout": 0.1
                        },
                        "trained_by": "Libin",
                        "notes": "notes"
                    }
                )
                headers = {
                'Content-Type': 'application/json'
                }
                try:
                    response = requests.request(
                        "POST", f"{API_BASE_URL}/train",
                        headers=headers,
                        data=payload,
                        timeout=60
                    )
                    if response.status_code == 200:
                        data = response.json()
                        job_id = data.get("job_id")

                        st.success("✅ Training request queued successfully!")
                        st.info(f"🆔 Job ID: `{job_id}`")
                    else:
                        st.error(f"❌ Failed to queue training. Status: {response.status_code}")
                        st.code(response.text)
                except requests.exceptions.Timeout:
                    st.error("⏳ Request timed out. Training service may be overloaded.")
                except requests.exceptions.ConnectionError:
                    st.error("🔌 Could not connect to the training service.")
                except requests.exceptions.RequestException as e:
                    st.error("🚨 Failed to queue training request.")
                    st.code(str(e))
