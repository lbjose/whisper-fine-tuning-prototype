# Whisper Fine-Tuning: Docker Compose Setup Guide

## 📋 Overview

The `docker compose.yml` orchestrates a **multi-container architecture** with 5 core services:

| Service | Purpose | Port | GPU | Notes |
|---------|---------|------|-----|-------|
| **redis** | Job queue broker | 6379 | ❌ | Health check enabled |
| **mlflow** | Experiment tracking | 5000 | ❌ | Auto-initializes DB |
| **fastapi** | Training API | 8000 | ❌ | Depends on Redis & MLflow |
| **streamlit** | Annotation UI | 8501 | ❌ | Depends on FastAPI |
| **training-worker** | LoRA training | — | ✅ | GPU required, scalable |

## 🚀 Quick Start

### Prerequisites

```bash
# Install Docker & Docker Compose
docker --version        # 24.0+
docker compose --version  # 2.20+

# Optional: GPU support (for training worker)
# Install NVIDIA Docker runtime
curl https://get.docker.com | sh
sudo apt-get install -y nvidia-docker2
```

### 1. Clone & Configure

```bash
git clone <repo-url>
cd whisper-fine-tuning-prototype

# Copy and customize environment (optional)
cp .env.example .env
```

### 2. Build All Images

```bash
# Build all service images
docker compose build

# Or build specific service
docker compose build fastapi
docker compose build streamlit
docker compose build training-worker
```

### 3. Start All Services

```bash
# Start in foreground (see logs)
docker compose up

# Or start in background
docker compose up -d

# Check status
docker compose ps
```

### 4. Access Services

| Service | URL |
|---------|-----|
| **Streamlit UI** | http://localhost:8501 |
| **FastAPI Docs** | http://localhost:8000/docs |
| **MLflow Dashboard** | http://localhost:5000 |
| **Redis CLI** | `docker compose exec redis redis-cli` |

### 5. Submit Training Job

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "epochs": 3,
    "batch_size": 2,
    "learning_rate": 1e-4,
    "lora_rank": 16,
    "description": "Docker test run"
  }'
```

### 6. Monitor Logs

```bash
# All services
docker compose logs -f

# Specific service
docker compose logs -f streamlit
docker compose logs -f training-worker
docker compose logs -f fastapi
docker compose logs -f redis
```

---

## 🏗️ Service Architecture

### Network Topology

```
┌────────────────────────────────────────────────────┐
│          Docker Network: whisper-network           │
├────────────────────────────────────────────────────┤
│                                                    │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │ Streamlit│  │ FastAPI  │  │   MLflow     │   │
│  │ :8501    │  │ :8000    │  │   :5000      │   │
│  └────┬─────┘  └────┬─────┘  └──────┬───────┘   │
│       │             │               │            │
│       └─────────────┴───────────────┘            │
│                     │                            │
│         ┌───────────┴───────────┐                │
│         │                       │                │
│    ┌────▼────┐           ┌─────▼──────┐        │
│    │  Redis  │           │ Shared Vol. │        │
│    │ :6379   │           │   (SQLite)  │        │
│    └─────────┘           └─────────────┘        │
│                                                  │
│    ┌─────────────────────────────────────┐      │
│    │   Training Worker (GPU)              │      │
│    │   - Polls Redis queue                │      │
│    │   - Reads from SQLite                │      │
│    │   - Writes to MLflow & volumes       │      │
│    │                                      │      │
│    │   (Can scale: worker-2, worker-3)   │      │
│    └─────────────────────────────────────┘      │
│                                                  │
└────────────────────────────────────────────────────┘
```

### Volume Management

```
Shared Volumes:

redis_data/
  └── Redis persistence snapshots

sqlite_data/
  └── whisper.db          (SQLite database)
  └── db schema created on first startup

training_output/
  └── training/output/    (Model checkpoints, outputs)
  └── shared across workers

mlflow_data/
  └── mlruns/             (Experiment tracking)
  └── artifacts/          (Model artifacts)
  └── mlflow.db           (Backend store)
```

### Inter-Service Communication

**All services communicate via hostnames** (Docker DNS):

```python
# In your Python code, use container hostnames:
REDIS_URL = "redis://redis:6379"          # Not localhost!
MLFLOW_URI = "http://mlflow:5000"         # Not localhost!
DATABASE_PATH = "/app/runtime/annotations.db"  # Volume mount path
```

---

## 🔧 Configuration

### Environment Variables

Create `.env` file (optional):

```bash
# Redis
REDIS_URL=redis://redis:6379

# Database
DATABASE_PATH=/app/runtime/annotations.db

# MLflow
MLFLOW_TRACKING_URI=http://mlflow:5000

# API
API_HOST=0.0.0.0
API_PORT=8000

# Streamlit
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Training
CUDA_VISIBLE_DEVICES=0  # For GPU allocation
```

Load in docker compose:

```yaml
services:
  fastapi:
    env_file: .env
```

### GPU Support

For training worker to use GPU:

1. **Install NVIDIA Docker runtime** (one-time setup):

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

2. **Verify GPU in container**:

```bash
docker compose exec training-worker nvidia-smi
```

3. **Allocate specific GPU** (in docker compose.yml):

```yaml
training-worker:
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            device_ids: ['0']  # GPU 0
            count: 1
            capabilities: [gpu]
```

---

## 📊 Scaling

### Add More Training Workers

Uncomment in `docker compose.yml`:

```yaml
training-worker-2:
  extends: training-worker
  container_name: whisper-training-worker-2
  environment:
    WORKER_ID: worker-2

training-worker-3:
  extends: training-worker
  container_name: whisper-training-worker-3
  environment:
    WORKER_ID: worker-3
```

Then:

```bash
# Scale command (easier approach)
docker compose up -d --scale training-worker=3

# Or manually list them in compose file and start
docker compose up -d
```

**Benefits of multiple workers:**
- Process training jobs in parallel
- Better throughput for high-volume annotation workflows
- Fault tolerance (if one worker dies, others continue)

---

## 🐛 Debugging & Troubleshooting

### 1. Check Service Status

```bash
docker compose ps

# Output:
# NAME                              STATUS
# whisper-redis                     Up (healthy)
# whisper-mlflow                    Up (healthy)
# whisper-api                       Up (healthy)
# whisper-ui                        Up
# whisper-training-worker         Up
```

### 2. View Logs

```bash
# All services
docker compose logs -f --tail 50

# Specific service
docker compose logs -f fastapi
docker compose logs -f training-worker

# Follow new logs
docker compose logs -f
```

### 3. Enter Container Shell

```bash
# Streamlit
docker compose exec streamlit bash

# FastAPI
docker compose exec fastapi bash

# Training worker
docker compose exec training-worker bash

# Redis CLI
docker compose exec redis redis-cli
```

### 4. Common Issues

**Redis connection refused:**

```bash
# Check Redis is healthy
docker compose ps redis

# If unhealthy, restart
docker compose restart redis
```

**Database lock error:**

```bash
# Remove lock files
docker compose exec fastapi rm -f /app/runtime/*.db-wal /app/runtime/*.db-shm

# Restart API
docker compose restart fastapi
```

**Training worker not picking up jobs:**

```bash
# Check Redis connectivity
docker compose exec training-worker redis-cli -h redis ping

# Check logs
docker compose logs training-worker | grep -i error
```

**GPU not detected:**

```bash
# Verify NVIDIA Docker runtime
docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi

# If fails, reinstall nvidia-docker
sudo apt-get remove -y nvidia-docker2
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

---

## 🔐 Security Considerations

### Production Recommendations

1. **Use `.env` for secrets** (not in compose file):

```bash
# .env
REDIS_PASSWORD=your-secure-password
API_SECRET_KEY=your-api-key
MLFLOW_TRACKING_URI=https://mlflow.example.com
```

2. **Restrict port access**:

```yaml
services:
  redis:
    ports:
      - "127.0.0.1:6379:6379"  # Only localhost
```

3. **Use container registry**:

```bash
# Tag and push images
docker tag whisper-training-prototype:latest myregistry/whisper:v1.0.0
docker push myregistry/whisper:v1.0.0
```

4. **Health checks** (already configured for critical services):

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 10s
  timeout: 5s
  retries: 3
```

---

## 📦 Lifecycle Management

### Start Services

```bash
# Start all
docker compose up -d

# Start specific service
docker compose up -d fastapi
```

### Stop Services

```bash
# Stop all (preserves volumes/data)
docker compose stop

# Stop specific service
docker compose stop training-worker
```

### Remove Services & Data

```bash
# Stop and remove containers
docker compose down

# Also remove volumes (⚠️ deletes data!)
docker compose down -v
```

### Update & Rebuild

```bash
# Pull latest base images & rebuild
docker compose build --pull

# Restart with new images
docker compose up -d
```

### View Resource Usage

```bash
# Docker stats
docker stats

# Specific containers
docker stats whisper-training-worker whisper-ui
```

---

## 🚨 Performance Tuning

### Optimize Training Worker

In `docker compose.yml`:

```yaml
training-worker:
  deploy:
    resources:
      limits:
        cpus: '4'
        memory: 32G
      reservations:
        cpus: '4'
        memory: 32G
        devices:
          - driver: nvidia
            count: 1
            capabilities: [gpu]
```

### Optimize Redis

Persistent storage:

```yaml
redis:
  command: redis-server --appendonly yes --maxmemory 16gb --maxmemory-policy allkeys-lru
```

### Database Optimization

Create indexes on SQLite:

```sql
CREATE INDEX idx_dataset_status ON dataset_annotations(status);
CREATE INDEX idx_training_status ON training_runs(status);
```

---

## 📝 Example Commands

### Full Workflow

```bash
# 1. Build
docker compose build

# 2. Start all services
docker compose up -d

# 3. Wait for services to be healthy (~30 seconds)
sleep 30

# 4. Verify all services running
docker compose ps

# 5. Check API health
curl http://localhost:8000/docs

# 6. Submit training job
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"epochs": 1, "batch_size": 2, "learning_rate": 1e-4, "lora_rank": 8}'

# 7. Monitor training
docker compose logs -f training-worker

# 8. View results on MLflow
open http://localhost:5000

# 9. Stop all
docker compose down
```

---

## 📚 Additional Resources

- [Docker Compose Documentation](https://docs.docker.com/compose/)
- [NVIDIA Docker Documentation](https://github.com/NVIDIA/nvidia-docker)
- [Docker Networking](https://docs.docker.com/network/)
- [Docker Volumes](https://docs.docker.com/storage/volumes/)

---

**Last Updated**: December 2026
**Status**: Production Ready
