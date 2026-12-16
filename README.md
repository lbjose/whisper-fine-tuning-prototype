# Whisper LoRA Fine-Tuning Prototype

An end-to-end, human-in-the-loop speech-recognition workflow for adapting OpenAI Whisper to Indian English. The project combines annotation, asynchronous training, experiment tracking, and review in one reproducible local stack.

> Status: portfolio prototype. The control plane and data workflow are tested; full model training requires local audio data and is best run with an NVIDIA GPU.

## Demo

[![Watch the Whisper fine-tuning prototype demo](https://img.youtube.com/vi/sielE8S4CKw/maxresdefault.jpg)](https://www.youtube.com/watch?v=sielE8S4CKw)

[Watch the demo on YouTube](https://www.youtube.com/watch?v=sielE8S4CKw). It covers annotation, live transcription, training submission, and experiment review.

## Why this project

General-purpose ASR models can struggle with regional accents and domain vocabulary. This prototype demonstrates a data-centric adaptation loop:

1. Whisper produces an initial transcript.
2. A human reviews and corrects it.
3. Approved samples become training data.
4. A Redis-backed worker fine-tunes Whisper using LoRA.
5. MLflow records parameters, metrics, and model artifacts.

## Architecture

```text
                         ┌─────────────────────┐
                         │    Streamlit UI     │
                         │ annotate / review  │
                         └──────────┬──────────┘
                                    │ HTTP
                         ┌──────────▼──────────┐
                         │      FastAPI        │
                         │ jobs and statuses  │
                         └─────┬────────┬──────┘
                               │        │
                         SQLite│        │Redis queue
                               │        │
                         ┌─────▼────────▼──────┐
                         │  Training worker    │
                         │ Whisper + PEFT LoRA │
                         └──────────┬──────────┘
                                    │
                         ┌──────────▼──────────┐
                         │       MLflow        │
                         │ metrics / artifacts │
                         └─────────────────────┘
```

## Features

- Streamlit interface for dataset annotation, audio upload, and review
- FastAPI control plane with job creation, health, and status endpoints
- Redis queue for asynchronous training jobs
- SQLite persistence with automatic schema migration
- Parameter-efficient Whisper fine-tuning with PEFT LoRA
- MLflow experiment and artifact tracking
- CPU-safe inference and configuration, with optional GPU training
- Docker Compose development stack
- API lifecycle tests, training-helper tests, linting, and GitHub Actions CI

## Quick start with Docker

Prerequisites:

- Docker with the Compose plugin
- Around 10 GB of free disk space for images and model downloads
- NVIDIA Container Toolkit only when using the GPU override

```bash
git clone https://github.com/lbjose/whisper-fine-tuning-prototype.git
cd whisper-fine-tuning-prototype
cp .env.example .env
docker compose up --build
```

The first build downloads the CUDA/PyTorch image and Python dependencies, so it can take several minutes. Subsequent starts use Docker's cache.

Open:

- Streamlit: <http://localhost:8501>
- FastAPI documentation: <http://localhost:8000/docs>
- MLflow: <http://localhost:5000>

### Try the demo workflow without a dataset

You do not need Svarah or a GPU to explore the application:

1. Open Streamlit at <http://localhost:8501>.
2. Select **Live Transcription**.
3. Upload a short WAV or MP3 recording.
4. Select **Run Whisper Inference**.
5. Review or correct the transcript and save it.
6. Open **Review Annotations** and approve the saved sample.

On the first transcription, Hugging Face downloads `openai/whisper-small`. CPU inference works but is slower than GPU inference. Uploaded recordings, databases, and downloaded models remain local and are not committed to Git.

To verify the services from a terminal:

```bash
curl http://localhost:8000/health
docker compose ps
```

All four services should report as running or healthy. The training worker is included in the default stack; it waits for jobs when no training request has been submitted.

Run the GPU-enabled worker configuration with:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Stop the stack without deleting its volumes:

```bash
docker compose down
```

## Local development

Python 3.10 is recommended.

```bash
python3.10 -m venv env
source env/bin/activate
pip install -r requirements-dev.txt
python db/init_db.py
```

Start Redis, then run the services in separate terminals:

```bash
uvicorn api.main:app --reload --port 8000
streamlit run app/app.py
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///db/mlflow.db \
  --default-artifact-root ./mlruns
python training/train_lora.py
```

For annotation and live transcription only, the minimum local commands are:

```bash
python db/init_db.py
uvicorn api.main:app --port 8000
streamlit run app/app.py
```

Environment variables are documented in [.env.example](.env.example). Local defaults work without an `.env` file when Redis and the API use their standard ports.

## Workflow

### 1. Prepare annotations

Import dataset metadata using `scripts/sample_svarah_dataset.py`, or upload a WAV/MP3 file through the Live Transcription tab. Review items move from `pending` to `annotated`, then become training-ready after approval.

### 2. Submit a training job

Use the Streamlit sidebar or call the API directly:

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "params": {
      "model_name": "openai/whisper-small",
      "num_epochs": 3,
      "batch_size": 2,
      "learning_rate": 0.0001,
      "lora_r": 16
    },
    "trained_by": "portfolio-demo",
    "notes": "Indian English LoRA experiment"
  }'
```

The response contains a `job_id`. Query it with:

```bash
curl http://localhost:8000/status/JOB_ID
```

Job states are `queued`, `running`, `completed`, or `failed`.

Fine-tuning requires at least one approved annotation. For a meaningful evaluation, use multiple samples and retain a representative validation set. GPU execution is strongly recommended; CPU training is supported as a compatibility fallback but will be slow.

### 3. Inspect results

Open MLflow to compare hyperparameters and metrics. Generated checkpoints, databases, datasets, and MLflow state are intentionally excluded from Git.

## Testing

```bash
pytest
ruff check api app broker db training tests
docker compose config --quiet
```

The current automated suite checks API health, job creation and status transitions, missing-job behavior, configuration defaults, and Whisper audio-window padding.

## Project structure

```text
app/                 Streamlit annotation and review interface
api/                 FastAPI control plane
broker/              Redis queue client
db/                  SQLite schema and repository layer
training/            Dataset, LoRA training, and MLflow integration
scripts/             Dataset preparation utilities
tests/               Automated tests
docker/              Container image and setup notes
docker-compose.yml   Local multi-service stack
```

## Data and model notes

- The default base model is `openai/whisper-small`.
- Audio is normalized to mono, 16 kHz, and a maximum of 30 seconds.
- Dataset audio is not included in the repository. Review the source dataset's terms before redistributing samples.
- Model checkpoints are generated artifacts and should be published through an artifact store or model registry, not committed to Git.
- Report WER results only from a held-out, reproducible evaluation split. This repository does not claim a benchmark result yet.

## Security

- Secrets belong in `.env`, which is ignored by Git.
- Slack notifications are optional and use `SLACK_WEBHOOK_URL`.
- The stack is intended for local development. Add authentication, authorization, request limits, and hardened storage before exposing it publicly.

## Roadmap

- Add a reproducible evaluation command and baseline-vs-LoRA WER report
- Add dataset import validation and train/validation/test manifests
- Add model promotion and inference against a selected LoRA adapter
- Add authentication for multi-user deployments

## License

Licensed under the [MIT License](LICENSE).

## Acknowledgments

- OpenAI Whisper
- Hugging Face Transformers and PEFT
- MLflow
- AI4Bharat Svarah dataset
