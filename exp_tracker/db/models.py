"""
SQLAlchemy ORM models for experiment tracking.
"""
from datetime import datetime
from typing import Optional
import uuid

from sqlalchemy import (
    Column, String, Integer, Float, DateTime, Text, Enum as SQLEnum,
    ForeignKey, JSON, Index
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship, declarative_base
import enum


Base = declarative_base()


class RunStatus(str, enum.Enum):
    """Status of an experiment run."""
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TERMINATED = "terminated"


class Run(Base):
    """Experiment run with metadata and configuration."""
    __tablename__ = "runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False, index=True)
    description = Column(Text, nullable=True)
    tags = Column(JSON, default=list)  # List of string tags
    status = Column(SQLEnum(RunStatus), default=RunStatus.RUNNING, index=True)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)

    # Source information
    source_code_hash = Column(String(64), nullable=True)  # Git commit hash
    source_name = Column(String(255), nullable=True)  # Script name
    source_version = Column(String(64), nullable=True)  # Code version

    # User and environment info
    user = Column(String(255), nullable=True)
    environment = Column(JSON, nullable=True)  # Python version, CUDA, etc.

    # Parent run for hierarchical experiments
    parent_run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id"), nullable=True)

    # Relationships
    metrics = relationship("Metric", back_populates="run", cascade="all, delete-orphan")
    parameters = relationship("Parameter", back_populates="run", cascade="all, delete-orphan")
    artifacts = relationship("Artifact", back_populates="run", cascade="all, delete-orphan")
    parent = relationship("Run", remote_side=[id], backref="children")

    # Indexes for performance
    __table_args__ = (
        Index("idx_run_created_status", "created_at", "status"),
        Index("idx_run_name_created", "name", "created_at"),
    )

    def __repr__(self):
        return f"<Run(id={self.id}, name={self.name}, status={self.status})>"


class Metric(Base):
    """Time-series metrics for a run (loss, accuracy, etc.)."""
    __tablename__ = "metrics"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id"), nullable=False, index=True)

    # Metric details
    name = Column(String(255), nullable=False, index=True)
    value = Column(Float, nullable=False)
    step = Column(Integer, nullable=False, default=0)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Optional context
    epoch = Column(Integer, nullable=True)
    context = Column(JSON, nullable=True)  # Additional metadata

    # Relationships
    run = relationship("Run", back_populates="metrics")

    # Composite index for efficient queries
    __table_args__ = (
        Index("idx_metric_run_name_step", "run_id", "name", "step"),
        Index("idx_metric_timestamp", "timestamp"),
    )

    def __repr__(self):
        return f"<Metric(run_id={self.run_id}, name={self.name}, value={self.value}, step={self.step})>"


class Parameter(Base):
    """Hyperparameters and configuration for a run."""
    __tablename__ = "parameters"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id"), nullable=False, index=True)

    # Parameter details
    key = Column(String(255), nullable=False, index=True)
    value = Column(Text, nullable=False)  # Stored as string, can be parsed
    value_type = Column(String(50), nullable=True)  # int, float, string, bool, json

    # Relationships
    run = relationship("Run", back_populates="parameters")

    # Unique constraint: one parameter per key per run
    __table_args__ = (
        Index("idx_param_run_key", "run_id", "key", unique=True),
    )

    def __repr__(self):
        return f"<Parameter(run_id={self.run_id}, key={self.key}, value={self.value})>"


class Artifact(Base):
    """Artifacts associated with a run (models, plots, data files)."""
    __tablename__ = "artifacts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id"), nullable=False, index=True)

    # Artifact details
    name = Column(String(255), nullable=False, index=True)
    artifact_type = Column(String(100), nullable=True)  # model, plot, data, checkpoint
    path = Column(String(512), nullable=False)  # Relative path
    storage_uri = Column(Text, nullable=False)  # Full URI (s3://, file://, etc.)

    # Metadata
    size_bytes = Column(Integer, nullable=True)
    checksum = Column(String(64), nullable=True)  # MD5 or SHA256
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    metadata = Column(JSON, nullable=True)  # Additional metadata

    # Relationships
    run = relationship("Run", back_populates="artifacts")

    __table_args__ = (
        Index("idx_artifact_run_name", "run_id", "name"),
        Index("idx_artifact_type", "artifact_type"),
    )

    def __repr__(self):
        return f"<Artifact(run_id={self.run_id}, name={self.name}, type={self.artifact_type})>"
