"""
API routes for logging and retrieving parameters.
"""
from typing import List, Dict, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from exp_tracker.db import Run, Parameter, get_db
from exp_tracker.db.schemas import ParameterCreate, ParameterBatchCreate, ParameterResponse


router = APIRouter(prefix="/runs/{run_id}/parameters", tags=["parameters"])


@router.post("/", response_model=ParameterResponse, status_code=201)
def log_parameter(
    run_id: UUID,
    param: ParameterCreate,
    db: Session = Depends(get_db)
):
    """Log a single parameter for a run."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    # Check if parameter already exists (update if it does)
    existing_param = db.query(Parameter).filter(
        Parameter.run_id == run_id,
        Parameter.key == param.key
    ).first()

    if existing_param:
        # Update existing parameter
        existing_param.value = param.value
        existing_param.value_type = param.value_type
        db.commit()
        db.refresh(existing_param)
        return existing_param

    # Create new parameter
    db_param = Parameter(
        run_id=run_id,
        key=param.key,
        value=param.value,
        value_type=param.value_type
    )

    db.add(db_param)
    db.commit()
    db.refresh(db_param)

    return db_param


@router.post("/batch", response_model=List[ParameterResponse], status_code=201)
def log_parameters_batch(
    run_id: UUID,
    batch: ParameterBatchCreate,
    db: Session = Depends(get_db)
):
    """Log multiple parameters at once."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    result_params = []

    for param in batch.parameters:
        # Check if parameter already exists
        existing_param = db.query(Parameter).filter(
            Parameter.run_id == run_id,
            Parameter.key == param.key
        ).first()

        if existing_param:
            # Update existing
            existing_param.value = param.value
            existing_param.value_type = param.value_type
            result_params.append(existing_param)
        else:
            # Create new
            db_param = Parameter(
                run_id=run_id,
                key=param.key,
                value=param.value,
                value_type=param.value_type
            )
            db.add(db_param)
            result_params.append(db_param)

    db.commit()

    # Refresh all parameters
    for param in result_params:
        db.refresh(param)

    return result_params


@router.get("/", response_model=List[ParameterResponse])
def get_parameters(run_id: UUID, db: Session = Depends(get_db)):
    """Get all parameters for a run."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    params = db.query(Parameter).filter(Parameter.run_id == run_id).all()
    return params


@router.get("/dict", response_model=Dict[str, Any])
def get_parameters_dict(run_id: UUID, db: Session = Depends(get_db)):
    """Get parameters as a dictionary."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    params = db.query(Parameter).filter(Parameter.run_id == run_id).all()

    # Convert to dictionary with type conversion
    result = {}
    for param in params:
        value = param.value
        # Try to convert based on type hint
        if param.value_type == "int":
            try:
                value = int(value)
            except ValueError:
                pass
        elif param.value_type == "float":
            try:
                value = float(value)
            except ValueError:
                pass
        elif param.value_type == "bool":
            value = value.lower() in ("true", "1", "yes")
        elif param.value_type == "json":
            try:
                import json
                value = json.loads(value)
            except Exception:
                pass

        result[param.key] = value

    return result


@router.get("/{key}", response_model=ParameterResponse)
def get_parameter(run_id: UUID, key: str, db: Session = Depends(get_db)):
    """Get a specific parameter by key."""
    param = db.query(Parameter).filter(
        Parameter.run_id == run_id,
        Parameter.key == key
    ).first()

    if not param:
        raise HTTPException(status_code=404, detail=f"Parameter '{key}' not found")

    return param


@router.delete("/{key}", status_code=204)
def delete_parameter(run_id: UUID, key: str, db: Session = Depends(get_db)):
    """Delete a specific parameter."""
    param = db.query(Parameter).filter(
        Parameter.run_id == run_id,
        Parameter.key == key
    ).first()

    if not param:
        raise HTTPException(status_code=404, detail=f"Parameter '{key}' not found")

    db.delete(param)
    db.commit()

    return None
