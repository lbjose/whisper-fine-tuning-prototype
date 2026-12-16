"""
Training Control Plane API.

This module initializes the FastAPI application and registers
routers responsible for managing model training workflows.

The service acts as a control plane that:

- Accepts training job requests
- Tracks job status
- Coordinates asynchronous training execution

Routers:
    - train_router: Handles creation and queuing of training jobs.
    - status_router: Provides endpoints to monitor job progress.
"""

from fastapi import FastAPI

from api.routes import status_router, train_router

app = FastAPI(title="Training Control Plane API")

app.include_router(train_router)
app.include_router(status_router)


@app.get("/health", tags=["health"])
def health_check():
    """Lightweight liveness endpoint for local and container checks."""
    return {"status": "ok"}
