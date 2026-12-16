"""
API route registry.

This module aggregates and exposes FastAPI routers so they can be
easily imported into the main application. It helps keep the app
bootstrap clean while maintaining a modular route structure.

Exported Routers:
    - train_router: Endpoints for creating and queuing training jobs.
    - status_router: Endpoints for retrieving and updating job status.
"""

from .status import router as status_router
from .train import router as train_router

__all__ = ["status_router", "train_router"]
