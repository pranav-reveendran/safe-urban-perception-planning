"""
API routes for logging and retrieving metrics.
"""
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from exp_tracker.db import Run, Metric, get_db
from exp_tracker.db.schemas import MetricCreate, MetricBatchCreate, MetricResponse


router = APIRouter(prefix="/runs/{run_id}/metrics", tags=["metrics"])


@router.post("/", response_model=MetricResponse, status_code=201)
def log_metric(
    run_id: UUID,
    metric: MetricCreate,
    db: Session = Depends(get_db)
):
    """Log a single metric for a run."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    db_metric = Metric(
        run_id=run_id,
        name=metric.name,
        value=metric.value,
        step=metric.step,
        epoch=metric.epoch,
        context=metric.context
    )

    db.add(db_metric)
    db.commit()
    db.refresh(db_metric)

    return db_metric


@router.post("/batch", response_model=List[MetricResponse], status_code=201)
def log_metrics_batch(
    run_id: UUID,
    batch: MetricBatchCreate,
    db: Session = Depends(get_db)
):
    """Log multiple metrics at once for better performance."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    db_metrics = []
    for metric in batch.metrics:
        db_metric = Metric(
            run_id=run_id,
            name=metric.name,
            value=metric.value,
            step=metric.step,
            epoch=metric.epoch,
            context=metric.context
        )
        db_metrics.append(db_metric)

    db.add_all(db_metrics)
    db.commit()

    # Refresh all metrics
    for metric in db_metrics:
        db.refresh(metric)

    return db_metrics


@router.get("/", response_model=List[MetricResponse])
def get_metrics(
    run_id: UUID,
    name: Optional[str] = Query(None, description="Filter by metric name"),
    step_min: Optional[int] = Query(None, ge=0, description="Minimum step"),
    step_max: Optional[int] = Query(None, ge=0, description="Maximum step"),
    limit: int = Query(1000, ge=1, le=10000, description="Maximum number of results"),
    offset: int = Query(0, ge=0, description="Number of results to skip"),
    db: Session = Depends(get_db)
):
    """Get metrics for a run."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    query = db.query(Metric).filter(Metric.run_id == run_id)

    # Apply filters
    if name:
        query = query.filter(Metric.name == name)

    if step_min is not None:
        query = query.filter(Metric.step >= step_min)

    if step_max is not None:
        query = query.filter(Metric.step <= step_max)

    # Order by step
    query = query.order_by(Metric.step.asc())

    # Apply pagination
    query = query.offset(offset).limit(limit)

    return query.all()


@router.get("/names", response_model=List[str])
def get_metric_names(run_id: UUID, db: Session = Depends(get_db)):
    """Get list of unique metric names for a run."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    names = db.query(Metric.name).filter(Metric.run_id == run_id).distinct().all()
    return [name[0] for name in names]


@router.get("/latest", response_model=List[MetricResponse])
def get_latest_metrics(run_id: UUID, db: Session = Depends(get_db)):
    """Get the latest value for each metric in a run."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    # Get unique metric names
    metric_names = db.query(Metric.name).filter(Metric.run_id == run_id).distinct().all()

    latest_metrics = []
    for (name,) in metric_names:
        # Get latest metric for each name
        metric = (
            db.query(Metric)
            .filter(Metric.run_id == run_id, Metric.name == name)
            .order_by(Metric.step.desc())
            .first()
        )
        if metric:
            latest_metrics.append(metric)

    return latest_metrics


@router.delete("/{metric_id}", status_code=204)
def delete_metric(
    run_id: UUID,
    metric_id: UUID,
    db: Session = Depends(get_db)
):
    """Delete a specific metric."""
    metric = db.query(Metric).filter(
        Metric.id == metric_id,
        Metric.run_id == run_id
    ).first()

    if not metric:
        raise HTTPException(status_code=404, detail=f"Metric {metric_id} not found")

    db.delete(metric)
    db.commit()

    return None
