"""
API routes for managing artifacts.
"""
import hashlib
import os
from pathlib import Path
from typing import List, Optional
from uuid import UUID

from fastapi import (
    APIRouter, Depends, HTTPException, UploadFile, File,
    Query
)
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from exp_tracker.db import Run, Artifact, get_db
from exp_tracker.db.schemas import ArtifactCreate, ArtifactResponse
from exp_tracker.storage import get_storage_backend


router = APIRouter(prefix="/runs/{run_id}/artifacts", tags=["artifacts"])


def compute_checksum(file_path: Path) -> str:
    """Compute MD5 checksum of a file."""
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


@router.post("/", response_model=ArtifactResponse, status_code=201)
def register_artifact(
    run_id: UUID,
    artifact: ArtifactCreate,
    db: Session = Depends(get_db)
):
    """
    Register an artifact that's already been uploaded to storage.
    Use this when you've uploaded the file directly to S3 or local storage.
    """
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    db_artifact = Artifact(
        run_id=run_id,
        name=artifact.name,
        artifact_type=artifact.artifact_type,
        path=artifact.path,
        storage_uri=artifact.storage_uri,
        size_bytes=artifact.size_bytes,
        checksum=artifact.checksum,
        metadata=artifact.metadata
    )

    db.add(db_artifact)
    db.commit()
    db.refresh(db_artifact)

    return db_artifact


@router.post("/upload", response_model=ArtifactResponse, status_code=201)
async def upload_artifact(
    run_id: UUID,
    file: UploadFile = File(...),
    artifact_type: Optional[str] = Query(None, description="Type of artifact"),
    metadata: Optional[str] = Query(None, description="JSON metadata"),
    db: Session = Depends(get_db)
):
    """
    Upload an artifact file directly through the API.
    The file will be stored in the configured storage backend.
    """
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    # Save to temporary file first
    temp_path = Path(f"/tmp/{file.filename}")
    with open(temp_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        # Compute file size and checksum
        size_bytes = temp_path.stat().st_size
        checksum = compute_checksum(temp_path)

        # Upload to storage
        storage = get_storage_backend()
        remote_path = f"{run_id}/{file.filename}"

        # Parse metadata if provided
        artifact_metadata = None
        if metadata:
            import json
            try:
                artifact_metadata = json.loads(metadata)
            except json.JSONDecodeError:
                pass

        storage_uri = storage.upload_file(temp_path, remote_path, metadata=artifact_metadata)

        # Register in database
        db_artifact = Artifact(
            run_id=run_id,
            name=file.filename,
            artifact_type=artifact_type,
            path=remote_path,
            storage_uri=storage_uri,
            size_bytes=size_bytes,
            checksum=checksum,
            metadata=artifact_metadata
        )

        db.add(db_artifact)
        db.commit()
        db.refresh(db_artifact)

        return db_artifact

    finally:
        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()


@router.get("/", response_model=List[ArtifactResponse])
def get_artifacts(
    run_id: UUID,
    artifact_type: Optional[str] = Query(None, description="Filter by artifact type"),
    db: Session = Depends(get_db)
):
    """Get all artifacts for a run."""
    # Verify run exists
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    query = db.query(Artifact).filter(Artifact.run_id == run_id)

    if artifact_type:
        query = query.filter(Artifact.artifact_type == artifact_type)

    query = query.order_by(Artifact.created_at.desc())

    return query.all()


@router.get("/{artifact_id}", response_model=ArtifactResponse)
def get_artifact(
    run_id: UUID,
    artifact_id: UUID,
    db: Session = Depends(get_db)
):
    """Get a specific artifact by ID."""
    artifact = db.query(Artifact).filter(
        Artifact.id == artifact_id,
        Artifact.run_id == run_id
    ).first()

    if not artifact:
        raise HTTPException(status_code=404, detail=f"Artifact {artifact_id} not found")

    return artifact


@router.get("/{artifact_id}/download")
async def download_artifact(
    run_id: UUID,
    artifact_id: UUID,
    db: Session = Depends(get_db)
):
    """Download an artifact file."""
    artifact = db.query(Artifact).filter(
        Artifact.id == artifact_id,
        Artifact.run_id == run_id
    ).first()

    if not artifact:
        raise HTTPException(status_code=404, detail=f"Artifact {artifact_id} not found")

    try:
        storage = get_storage_backend()

        # Download to temporary file
        temp_path = Path(f"/tmp/{artifact.name}")
        storage.download_file(artifact.path, temp_path)

        def iterfile():
            with open(temp_path, "rb") as f:
                yield from f
            # Clean up after streaming
            if temp_path.exists():
                temp_path.unlink()

        return StreamingResponse(
            iterfile(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename={artifact.name}"}
        )

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Artifact file not found in storage")


@router.delete("/{artifact_id}", status_code=204)
def delete_artifact(
    run_id: UUID,
    artifact_id: UUID,
    delete_file: bool = Query(False, description="Also delete the file from storage"),
    db: Session = Depends(get_db)
):
    """Delete an artifact record (and optionally the file)."""
    artifact = db.query(Artifact).filter(
        Artifact.id == artifact_id,
        Artifact.run_id == run_id
    ).first()

    if not artifact:
        raise HTTPException(status_code=404, detail=f"Artifact {artifact_id} not found")

    # Delete from storage if requested
    if delete_file:
        try:
            storage = get_storage_backend()
            storage.delete_file(artifact.path)
        except Exception as e:
            # Log error but continue with database deletion
            print(f"Error deleting artifact file: {e}")

    # Delete from database
    db.delete(artifact)
    db.commit()

    return None
