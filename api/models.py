"""
API data models.

This module defines the request and response schemas used by the
Training Control Plane API. These models enforce validation,
improve API documentation, and provide strong typing for safer
refactoring as the system evolves.
"""

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    """
    Request schema for initiating a training job.
    """
    params: Dict[str, Any] = Field(min_length=1)
    trained_by: str | None = None
    notes: str | None = None


class StatusUpdate(BaseModel):
    """
    Request schema for updating the status of a training job.
    """
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    model_name: str = "unknown"
    link: Optional[str] = None
    # progress: Optional[int] = None
    message: Optional[str] = None


class JobStatusResponse(BaseModel):
    """
    Response schema representing the status of a training job.
    """

    job_id: str
    status: str
    params: Dict[str, Any]
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    notes: Optional[str] = None


class TrainResponse(BaseModel):
    """
    Response schema representing the details of a training job.
    """
    job_id: str
    status: str
