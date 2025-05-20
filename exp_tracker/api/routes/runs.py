"""
API routes for managing experiment runs.
"""
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_, and_
from sqlalchemy.orm import Session

from exp_tracker.db import Run, Metric, Parameter, Artifact, RunStatus, get_db
from exp_tracker.db.schemas import (
    RunCreate, RunUpdate, RunResponse, RunWithDetails,
    RunFilter, StatsResponse
)


router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("/", response_model=RunResponse, status_code=201)
def create_run(run: RunCreate, db: Session = Depends(get_db)):
    """Create a new experiment run."""
    db_run = Run(
        name=run.name,
        description=run.description,
        tags=run.tags,
        source_code_hash=run.source_code_hash,
        source_name=run.source_name,
        source_version=run.source_version,
        user=run.user,
        environment=run.environment,
        parent_run_id=run.parent_run_id,
        started_at=datetime.utcnow()
    )

    db.add(db_run)
    db.commit()
    db.refresh(db_run)

    return db_run


@router.get("/", response_model=List[RunResponse])
def list_runs(
    name: Optional[str] = Query(None, description="Filter by name (partial match)"),
    status: Optional[RunStatus] = Query(None, description="Filter by status"),
    tags: Optional[str] = Query(None, description="Filter by tags (comma-separated)"),
    user: Optional[str] = Query(None, description="Filter by user"),
    created_after: Optional[datetime] = Query(None, description="Filter runs created after"),
    created_before: Optional[datetime] = Query(None, description="Filter runs created before"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of results"),
    offset: int = Query(0, ge=0, description="Number of results to skip"),
    db: Session = Depends(get_db)
):
    """List experiment runs with optional filters."""
    query = db.query(Run)

    # Apply filters
    if name:
        query = query.filter(Run.name.ilike(f"%{name}%"))

    if status:
        query = query.filter(Run.status == status)

    if tags:
        tag_list = [t.strip() for t in tags.split(",")]
        # Filter runs that have any of the specified tags
        tag_filters = [Run.tags.contains([tag]) for tag in tag_list]
        query = query.filter(or_(*tag_filters))

    if user:
        query = query.filter(Run.user == user)

    if created_after:
        query = query.filter(Run.created_at >= created_after)

    if created_before:
        query = query.filter(Run.created_at <= created_before)

    # Order by creation time (newest first)
    query = query.order_by(Run.created_at.desc())

    # Apply pagination
    query = query.offset(offset).limit(limit)

    return query.all()


@router.get("/search", response_model=List[RunWithDetails])
def search_runs(
    query: Optional[str] = Query(None, description="Search query"),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """Search runs by name or description."""
    db_query = db.query(Run)

    if query:
        search_filter = or_(
            Run.name.ilike(f"%{query}%"),
            Run.description.ilike(f"%{query}%")
        )
        db_query = db_query.filter(search_filter)

    db_query = db_query.order_by(Run.created_at.desc()).limit(limit)
    runs = db_query.all()

    # Add counts
    result = []
    for run in runs:
        run_dict = RunResponse.model_validate(run).model_dump()
        run_dict["metrics_count"] = db.query(func.count(Metric.id)).filter(Metric.run_id == run.id).scalar()
        run_dict["parameters_count"] = db.query(func.count(Parameter.id)).filter(Parameter.run_id == run.id).scalar()
        run_dict["artifacts_count"] = db.query(func.count(Artifact.id)).filter(Artifact.run_id == run.id).scalar()
        result.append(RunWithDetails(**run_dict))

    return result


@router.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    """Get statistics about all runs."""
    total_runs = db.query(func.count(Run.id)).scalar()
    running_runs = db.query(func.count(Run.id)).filter(Run.status == RunStatus.RUNNING).scalar()
    completed_runs = db.query(func.count(Run.id)).filter(Run.status == RunStatus.COMPLETED).scalar()
    failed_runs = db.query(func.count(Run.id)).filter(Run.status == RunStatus.FAILED).scalar()
    total_metrics = db.query(func.count(Metric.id)).scalar()
    total_parameters = db.query(func.count(Parameter.id)).scalar()
    total_artifacts = db.query(func.count(Artifact.id)).scalar()

    return StatsResponse(
        total_runs=total_runs or 0,
        running_runs=running_runs or 0,
        completed_runs=completed_runs or 0,
        failed_runs=failed_runs or 0,
        total_metrics=total_metrics or 0,
        total_parameters=total_parameters or 0,
        total_artifacts=total_artifacts or 0
    )


@router.get("/{run_id}", response_model=RunResponse)
def get_run(run_id: UUID, db: Session = Depends(get_db)):
    """Get a specific run by ID."""
    run = db.query(Run).filter(Run.id == run_id).first()

    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    return run


@router.patch("/{run_id}", response_model=RunResponse)
def update_run(run_id: UUID, run_update: RunUpdate, db: Session = Depends(get_db)):
    """Update a run's metadata."""
    run = db.query(Run).filter(Run.id == run_id).first()

    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    # Update fields
    update_data = run_update.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(run, field, value)

    db.commit()
    db.refresh(run)

    return run


@router.post("/{run_id}/complete", response_model=RunResponse)
def complete_run(run_id: UUID, db: Session = Depends(get_db)):
    """Mark a run as completed."""
    run = db.query(Run).filter(Run.id == run_id).first()

    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    run.status = RunStatus.COMPLETED
    run.ended_at = datetime.utcnow()

    db.commit()
    db.refresh(run)

    return run


@router.post("/{run_id}/fail", response_model=RunResponse)
def fail_run(run_id: UUID, db: Session = Depends(get_db)):
    """Mark a run as failed."""
    run = db.query(Run).filter(Run.id == run_id).first()

    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    run.status = RunStatus.FAILED
    run.ended_at = datetime.utcnow()

    db.commit()
    db.refresh(run)

    return run


@router.post("/{run_id}/terminate", response_model=RunResponse)
def terminate_run(run_id: UUID, db: Session = Depends(get_db)):
    """Mark a run as terminated."""
    run = db.query(Run).filter(Run.id == run_id).first()

    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    run.status = RunStatus.TERMINATED
    run.ended_at = datetime.utcnow()

    db.commit()
    db.refresh(run)

    return run


@router.delete("/{run_id}", status_code=204)
def delete_run(run_id: UUID, db: Session = Depends(get_db)):
    """Delete a run and all associated data."""
    run = db.query(Run).filter(Run.id == run_id).first()

    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    db.delete(run)
    db.commit()

    return None
