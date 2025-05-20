"""
Main FastAPI application for experiment tracking.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from exp_tracker.db import init_db
from exp_tracker.db.schemas import HealthResponse
from exp_tracker.api.routes import (
    runs_router,
    metrics_router,
    params_router,
    artifacts_router
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup."""
    init_db()
    print("Database initialized")
    yield
    print("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="ML Experiment Tracker",
    description="A lightweight microservice for tracking ML experiments",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Include routers
app.include_router(runs_router, prefix="/api")
app.include_router(metrics_router, prefix="/api")
app.include_router(params_router, prefix="/api")
app.include_router(artifacts_router, prefix="/api")


# Root endpoint
@app.get("/")
def root():
    """Root endpoint with API info."""
    return {
        "name": "ML Experiment Tracker",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        database="connected",
        storage="available"
    )


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"Internal server error: {str(exc)}",
            "type": type(exc).__name__
        }
    )


if __name__ == "__main__":
    import uvicorn

    # Run with: python -m exp_tracker.api.main
    uvicorn.run(
        "exp_tracker.api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("RELOAD", "false").lower() == "true",
        log_level=os.getenv("LOG_LEVEL", "info").lower()
    )
