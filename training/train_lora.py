"""
LoRA fine-tuning pipeline for Whisper Automatic Speech Recognition (ASR).

This module implements an end-to-end training workflow that:

1. Loads a base Whisper model.
2. Applies Parameter-Efficient Fine-Tuning (LoRA).
3. Trains using Hugging Face Trainer.
4. Tracks experiments with MLflow.
5. Logs the fine-tuned model using the MLflow Transformers flavor.
6. Consumes training jobs from a queue for asynchronous execution.

Designed for production-style training environments with experiment
tracking, dataset lineage, and reproducibility.
"""
from typing import Dict

import time
import requests
import numpy as np
import torch
import mlflow


import mlflow.transformers

from jiwer import wer
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Trainer,
    TrainingArguments,
    GenerationConfig,
    TrainerCallback
)
from torch.utils.data import random_split
from peft import LoraConfig, get_peft_model

from broker.queue import pop_trigger
from training.mlflow_utils import setup_mlflow
from training.dataset import WhisperAnnotationDataset
from training.config import TrainingConfig


MAX_AUDIO_SAMPLES = 30 * 16000
SLEEP_INTERVAL = 2
API_BASE = "http://api:8000"


class MLflowLoggingCallback(TrainerCallback):
    """
    Custom Hugging Face Trainer callback for logging metrics to MLflow.

    This callback captures training logs emitted by the Trainer
    (e.g., loss, learning rate) and forwards numeric values to MLflow
    with the current global training step.

    Helps maintain detailed experiment tracking without relying on
    automatic MLflow integrations.
    """
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v, step=state.global_step)


def pad_or_trim(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio length to Whisper's expected 30-second window.

    Audio shorter than the maximum length is zero-padded,
    while longer audio is truncated.

    Args:
        audio: Raw waveform as a NumPy array.

    Returns:
        np.ndarray: Audio array with fixed length.
    """
    if len(audio) > MAX_AUDIO_SAMPLES:
        return audio[:MAX_AUDIO_SAMPLES]
    if len(audio) < MAX_AUDIO_SAMPLES:
        return np.pad(audio, (0, MAX_AUDIO_SAMPLES - len(audio)))
    return audio


def train(job_id: str, params: Dict):
    """
    Execute a LoRA fine-tuning job for Whisper ASR.

    This function:

    - Merges runtime parameters with default training config.
    - Initializes MLflow tracking.
    - Loads the Whisper processor and base model.
    - Injects LoRA adapters for parameter-efficient tuning.
    - Splits the dataset into train/validation sets.
    - Configures Hugging Face Trainer.
    - Logs metrics, dataset lineage, and model artifacts to MLflow.

    Args:
        job_id: Unique identifier for the training run.
        params: Dictionary containing runtime overrides for
                training configuration.

    Raises:
        RuntimeError: If no approved training samples are found.
    """

    default_cfg = TrainingConfig()

    merged = default_cfg.__dict__.copy()

    for k, v in params.items():
        if k in merged:
            merged[k] = v   # override allowed

    cfg = TrainingConfig(**merged)

    # cfg = TrainingConfig(**params)

    setup_mlflow()

    with mlflow.start_run(run_name=job_id):

        # ---- run metadata ----
        mlflow.log_param("project", "whisper-indian-english")
        mlflow.log_param("task", "asr")
        mlflow.log_param("language", "en-IN")
        mlflow.log_param("fine_tuning_method", "LoRA")

        # ---- model & data ----
        mlflow.log_param("base_model", cfg.model_name)
        mlflow.log_param("sample_rate", cfg.sample_rate)
        mlflow.log_param("max_audio_seconds", 30)

        # ---- training params ----
        mlflow.log_param("epochs", cfg.num_epochs)
        mlflow.log_param("batch_size", cfg.batch_size)
        mlflow.log_param("grad_accum_steps", cfg.gradient_accumulation_steps)
        mlflow.log_param("lr", cfg.learning_rate)

        # ---- LoRA params ----
        mlflow.log_param("lora_r", cfg.lora_r)
        mlflow.log_param("lora_alpha", cfg.lora_alpha)
        mlflow.log_param("lora_dropout", cfg.lora_dropout)

        processor = WhisperProcessor.from_pretrained(cfg.model_name)
        model = WhisperForConditionalGeneration.from_pretrained(
            cfg.model_name,
            torch_dtype=torch.float16,
        )
        # model.config.use_cache = False
        model.generation_config = GenerationConfig(
            max_new_tokens=128,
            do_sample=False,
        )

        def compute_metrics(pred):
            """
            Compute Word Error Rate (WER) for evaluation.

            Converts predicted logits into token IDs, decodes them into text,
            and compares against reference transcripts using jiwer.

            Args:
                pred: Hugging Face EvalPrediction object.

            Returns:
                dict: Dictionary containing the WER metric.
            """

            pred_logits = pred.predictions
            label_ids = pred.label_ids

            # pred.predictions comes as tuple(logits,)
            if isinstance(pred_logits, tuple):
                pred_logits = pred_logits[0]

            # Convert logits -> token ids
            # shape: (batch, seq_len, vocab)
            pred_ids = pred_logits.argmax(axis=-1)

            # Replace -100 for decoding
            label_ids = [
                [processor.tokenizer.pad_token_id if x == -100 else x for x in seq]
                for seq in label_ids
            ]

            # Decode
            pred_str = processor.tokenizer.batch_decode(
                pred_ids,
                skip_special_tokens=True
            )
            label_str = processor.tokenizer.batch_decode(
                label_ids,
                skip_special_tokens=True
            )

            return {"wer": wer(label_str, pred_str)}



        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            # target_modules=["q_proj", "v_proj"],
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            bias="none",
        )

        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())

        mlflow.log_metric("trainable_params", trainable)
        mlflow.log_metric("trainable_percent", 100 * trainable / total)

        dataset = WhisperAnnotationDataset("db/annotations.db")
        mlflow.log_input(dataset, context="training")
        if len(dataset) == 0:
            raise RuntimeError("No approved samples found")
        val_size = max(1, int(0.1 * len(dataset)))
        train_size = len(dataset) - val_size

        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )

        mlflow.log_param("num_train_samples", train_size)
        mlflow.log_param("num_val_samples", val_size)


        def collate_fn(batch):
            audio = [
                pad_or_trim(b["audio"].numpy())
                for b in batch
            ]
            texts = [b["text"] for b in batch]

            inputs = processor(
                audio,
                sampling_rate=cfg.sample_rate,
                return_tensors="pt",
                padding=True,
            )

            # 🔒 Guaranteed now
            assert inputs["input_features"].shape[-1] == 3000

            labels = processor.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
            ).input_ids

            labels[labels == processor.tokenizer.pad_token_id] = -100
            inputs["labels"] = labels
            return inputs

        training_args = TrainingArguments(
            output_dir=f"training/output/{job_id}",
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.num_epochs,
            fp16=True,

            # eval_strategy="no",     # ⭐ important
            # save_strategy="no",
            # load_best_model_at_end=False,

            eval_strategy="epoch",     # ⭐ important
            save_strategy="epoch",
            load_best_model_at_end=True,

            metric_for_best_model="wer",
            greater_is_better=False,

            logging_steps=10,
            report_to="none",
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,          # ⭐ added
            data_collator=collate_fn,
            compute_metrics=compute_metrics,   # ⭐ added
            callbacks=[MLflowLoggingCallback()],
        )

        # Disable KV caching during training to avoid incorrect gradients
        # And reduce memory overhead when using LoRA.
        model.config.use_cache = False
        trainer.train()
        if trainer.state.best_metric is not None:
            mlflow.log_metric("best_wer", trainer.state.best_metric)

        model = trainer.accelerator.unwrap_model(trainer.model)
        model = model.to("cpu")
        mlflow.transformers.log_model(
            transformers_model={
                "model": trainer.model,
                "tokenizer": processor.tokenizer,
                "feature_extractor": processor.feature_extractor
                },
            name="model",
            task="automatic-speech-recognition"
        )


def update_status(job_id: str, status: str, message: str):
    """
    Send training job status updates to the orchestration API.

    Args:
        job_id: Unique identifier of the training job.
        status: Current state (e.g., running, completed, failed).
        message: Additional status details or error message.
    """
    payload = {
        "job_id": job_id,
        "status": status,
        "message": message
    }
    requests.post(
        "http://localhost:8000/status/update", json=payload, timeout=30
    )


if __name__ == "__main__":
    # Worker process that continuously polls a job queue and executes
    # training runs.
    # Designed for containerized or distributed environments where
    # training jobs are triggered asynchronously.

    while True:
        try:
            msg = pop_trigger(timeout=5)
            if not msg:
                print("⏳ No job in queue. Sleeping 60s...")
                time.sleep(SLEEP_INTERVAL)
                continue
            update_status(msg["job_id"], "running", "running")
            train(msg["job_id"], msg)
            update_status(msg["job_id"], "completed", "completed")
            print(f"✅ Training completed: {msg['job_id']}")
        except Exception as e:
            print(f"❌ Training error: {str(e)}")
            update_status(msg["job_id"], "failed", str(e))
            time.sleep(10)
