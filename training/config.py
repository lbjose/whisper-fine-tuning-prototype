"""
Training configuration for Whisper LoRA fine-tuning.

This module defines a dataclass-based configuration used to control
model selection, audio preprocessing, training hyperparameters,
and LoRA adapter settings.

The configuration is designed to be easily overridden at runtime,
allowing flexible experimentation while preserving sensible defaults
for reproducibility.
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """
    Configuration container for Whisper fine-tuning.

    Encapsulates all parameters required for training including:

    - Base model selection
    - Audio preprocessing constraints
    - Optimization hyperparameters
    - LoRA adapter settings

    Using a dataclass ensures type safety, readability, and easy
    parameter overrides when launching training jobs.

    Attributes:
        model_name:
            Hugging Face model identifier for the Whisper backbone.

        language:
            Target language token used by Whisper during decoding.

        task:
            Whisper task type (e.g., "transcribe", "translate").

        sample_rate:
            Audio sampling rate expected by the model.

        max_audio_seconds:
            Maximum duration of audio clips used for training.

        batch_size:
            Number of samples processed per device in each step.

        gradient_accumulation_steps:
            Number of steps to accumulate gradients before updating weights.
            Useful for simulating larger batch sizes on limited VRAM.

        num_epochs:
            Total number of passes over the training dataset.

        learning_rate:
            Optimizer learning rate controlling update magnitude.

        lora_r:
            Rank of the LoRA update matrices. Higher values increase
            model capacity but require more memory.

        lora_alpha:
            Scaling factor applied to LoRA updates.

        lora_dropout:
            Dropout probability used within LoRA layers for regularization.
    """
    model_name: str = "openai/whisper-small"
    language: str = "en"
    task: str = "transcribe"

    # Audio
    sample_rate: int = 16000
    max_audio_seconds: int = 30

    # Training
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    num_epochs: int = 3
    learning_rate: float = 1e-4

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
