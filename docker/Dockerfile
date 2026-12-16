# CUDA 11.8 — MUST match torch cu118
# FROM pytorch/pytorch:2.7.1-cuda11.8-cudnn8-runtime
FROM pytorch/pytorch:2.5.1-cuda11.8-cudnn9-runtime

ARG SERVICE=api
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV SERVICE=${SERVICE}

WORKDIR /app

# ---- System deps ----
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---- Copy requirements ----
COPY requirements.txt .

# IMPORTANT:
# Do NOT reinstall torch if it's already in the image
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---- Copy project ----
COPY . .

# ---- Sanity check (optional but VERY smart) ----
RUN python -c "import torch; print('Torch:', torch.__version__, '| CUDA:', torch.version.cuda)"

# ---- Default CMD (can be overridden in docker-compose) ----
CMD ["python", "--version"]
