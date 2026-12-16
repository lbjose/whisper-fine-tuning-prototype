"""
Whisper inference utilities for the Streamlit annotation tool.

This module handles:
- Loading the Whisper model
- Audio resampling
- Running transcription
"""
import librosa
import numpy as np
import streamlit as st
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODEL_NAME = "openai/whisper-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
TARGET_SR = 16000


@st.cache_resource
def load_whisper():
    """
    Load and cache the Whisper processor and model.

    The model is moved to the appropriate device (GPU if available)
    and set to evaluation mode for inference.

    Returns:
        tuple[WhisperProcessor, WhisperForConditionalGeneration]:
            The loaded processor and model.
    """
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=MODEL_DTYPE
    )
    model.to(DEVICE)
    model.eval()
    return processor, model


def resample_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Resample audio to 16kHz mono for Whisper compatibility.

    Args:
        audio (np.ndarray): Input audio waveform.
        sr (int): Original sampling rate.

    Returns:
        np.ndarray: Resampled audio waveform at TARGET_SR.
    """
    if sr == TARGET_SR:
        return audio
    return librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)


def run_whisper(audio: np.ndarray, sr: int) -> str:
    """
    Run Whisper transcription on the provided audio.

    This function converts multi-channel audio to mono (if needed),
    resamples it to the target sampling rate, performs inference,
    and returns the decoded transcription.

    Args:
        audio (np.ndarray): Audio waveform.
        sr (int): Sampling rate of the input audio.

    Returns:
        str: Generated transcription text.
    """
    processor, model = load_whisper()

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = resample_audio(audio, sr)

    inputs = processor(
        audio,
        sampling_rate=TARGET_SR,
        return_tensors="pt"
    ).to(DEVICE)

    inputs = {
        key: value.to(device=DEVICE, dtype=MODEL_DTYPE)
        if value.is_floating_point()
        else value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=128,
            num_beams=1,
            do_sample=False,
        )

    return processor.batch_decode(ids, skip_special_tokens=True)[0]
