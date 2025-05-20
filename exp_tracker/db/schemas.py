"""
Pydantic schemas for API request/response validation.
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict

from .models import RunStatus


# ============================================================================
# Run Schemas
# ============================================================================

class RunCreate(BaseModel):
    """Schema for creating a new run."""
    name: str = Field(..., min_length=1, max_length=255, description="Run name")
    description: Optional[str] = Field(None, description="Run description")
    tags: List[str] = Field(default_factory=list, description="Tags for categorization")
    source_code_hash: Optional[str] = Field(None, max_length=64, description="Git commit hash")
    source_name: Optional[str] = Field(None, max_length=255, description="Script name")
    source_version: Optional[str] = Field(None, max_length=64, description="Code version")
    user: Optional[str] = Field(None, max_length=255, description="User running the experiment")
    environment: Optional[Dict[str, Any]] = Field(None, description="Environment info")
    parent_run_id: Optional[UUID] = Field(None, description="Parent run ID for nested experiments")


class RunUpdate(BaseModel):
    """Schema for updating a run."""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    status: Optional[RunStatus] = None
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None


class RunResponse(BaseModel):
    """Schema for run response."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: Optional[str] = None
    tags: List[str]
    status: RunStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    source_code_hash: Optional[str] = None
    source_name: Optional[str] = None
    source_version: Optional[str] = None
    user: Optional[str] = None
    environment: Optional[Dict[str, Any]] = None
    parent_run_id: Optional[UUID] = None


class RunWithDetails(RunResponse):
    """Schema for run with all related data."""
    metrics_count: int = 0
    parameters_count: int = 0
    artifacts_count: int = 0


# ============================================================================
# Metric Schemas
# ============================================================================

class MetricCreate(BaseModel):
    """Schema for logging a metric."""
    name: str = Field(..., min_length=1, max_length=255, description="Metric name")
    value: float = Field(..., description="Metric value")
    step: int = Field(0, ge=0, description="Step number (e.g., iteration, epoch)")
    epoch: Optional[int] = Field(None, ge=0, description="Epoch number")
    context: Optional[Dict[str, Any]] = Field(None, description="Additional context")


class MetricBatchCreate(BaseModel):
    """Schema for logging multiple metrics at once."""
    metrics: List[MetricCreate] = Field(..., min_items=1, description="List of metrics to log")


class MetricResponse(BaseModel):
    """Schema for metric response."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    run_id: UUID
    name: str
    value: float
    step: int
    timestamp: datetime
    epoch: Optional[int] = None
    context: Optional[Dict[str, Any]] = None


# ============================================================================
# Parameter Schemas
# ============================================================================

class ParameterCreate(BaseModel):
    """Schema for logging a parameter."""
    key: str = Field(..., min_length=1, max_length=255, description="Parameter key")
    value: str = Field(..., description="Parameter value (as string)")
    value_type: Optional[str] = Field("string", max_length=50, description="Value type hint")


class ParameterBatchCreate(BaseModel):
    """Schema for logging multiple parameters at once."""
    parameters: List[ParameterCreate] = Field(..., min_items=1, description="List of parameters to log")


class ParameterResponse(BaseModel):
    """Schema for parameter response."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    run_id: UUID
    key: str
    value: str
    value_type: Optional[str] = None


# ============================================================================
# Artifact Schemas
# ============================================================================

class ArtifactCreate(BaseModel):
    """Schema for registering an artifact."""
    name: str = Field(..., min_length=1, max_length=255, description="Artifact name")
    artifact_type: Optional[str] = Field(None, max_length=100, description="Artifact type")
    path: str = Field(..., max_length=512, description="Relative path")
    storage_uri: str = Field(..., description="Full storage URI")
    size_bytes: Optional[int] = Field(None, ge=0, description="File size in bytes")
    checksum: Optional[str] = Field(None, max_length=64, description="File checksum")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class ArtifactResponse(BaseModel):
    """Schema for artifact response."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    run_id: UUID
    name: str
    artifact_type: Optional[str] = None
    path: str
    storage_uri: str
    size_bytes: Optional[int] = None
    checksum: Optional[str] = None
    created_at: datetime
    metadata: Optional[Dict[str, Any]] = None


# ============================================================================
# Query Schemas
# ============================================================================

class RunFilter(BaseModel):
    """Schema for filtering runs."""
    name: Optional[str] = Field(None, description="Filter by name (partial match)")
    status: Optional[RunStatus] = Field(None, description="Filter by status")
    tags: Optional[List[str]] = Field(None, description="Filter by tags (any match)")
    user: Optional[str] = Field(None, description="Filter by user")
    created_after: Optional[datetime] = Field(None, description="Filter runs created after this date")
    created_before: Optional[datetime] = Field(None, description="Filter runs created before this date")
    parent_run_id: Optional[UUID] = Field(None, description="Filter by parent run")
    limit: int = Field(100, ge=1, le=1000, description="Maximum number of results")
    offset: int = Field(0, ge=0, description="Number of results to skip")


class MetricFilter(BaseModel):
    """Schema for filtering metrics."""
    name: Optional[str] = Field(None, description="Filter by metric name")
    step_min: Optional[int] = Field(None, ge=0, description="Minimum step")
    step_max: Optional[int] = Field(None, ge=0, description="Maximum step")
    limit: int = Field(1000, ge=1, le=10000, description="Maximum number of results")
    offset: int = Field(0, ge=0, description="Number of results to skip")


# ============================================================================
# Comparison Schemas
# ============================================================================

class RunComparison(BaseModel):
    """Schema for comparing multiple runs."""
    run_ids: List[UUID] = Field(..., min_items=2, max_items=10, description="Runs to compare")
    metric_names: Optional[List[str]] = Field(None, description="Specific metrics to compare")


class ComparisonResult(BaseModel):
    """Schema for comparison result."""
    runs: List[RunResponse]
    metrics: Dict[str, List[MetricResponse]]  # metric_name -> list of metrics across runs
    parameters: Dict[UUID, List[ParameterResponse]]  # run_id -> parameters


# ============================================================================
# Health and Status
# ============================================================================

class HealthResponse(BaseModel):
    """Schema for health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    database: str = "connected"
    storage: str = "available"


class StatsResponse(BaseModel):
    """Schema for statistics response."""
    total_runs: int
    running_runs: int
    completed_runs: int
    failed_runs: int
    total_metrics: int
    total_parameters: int
    total_artifacts: int
