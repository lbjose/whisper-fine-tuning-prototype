import numpy as np

from training.config import TrainingConfig
from training.train_lora import MAX_AUDIO_SAMPLES, pad_or_trim


def test_training_config_defaults():
    config = TrainingConfig()
    assert config.model_name == "openai/whisper-small"
    assert config.sample_rate == 16_000


def test_pad_or_trim_has_whisper_window_size():
    short = np.ones(100, dtype=np.float32)
    long = np.ones(MAX_AUDIO_SAMPLES + 100, dtype=np.float32)

    assert pad_or_trim(short).shape == (MAX_AUDIO_SAMPLES,)
    assert pad_or_trim(long).shape == (MAX_AUDIO_SAMPLES,)
