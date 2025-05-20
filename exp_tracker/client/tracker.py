"""
Python client SDK for experiment tracking.
"""
import os
import json
from pathlib import Path
from typing import Any, Dict, Optional, List, Union
from uuid import UUID
import hashlib

import requests


class ExperimentTracker:
    """Client for tracking ML experiments."""

    def __init__(
        self,
        api_url: Optional[str] = None,
        run_id: Optional[UUID] = None
    ):
        """
        Initialize experiment tracker client.

        Args:
            api_url: URL of the tracking API (default: from env var or localhost)
            run_id: Existing run ID to resume (if None, creates new run on first log)
        """
        self.api_url = (
            api_url or
            os.getenv("TRACKER_API_URL", "http://localhost:8000")
        ).rstrip("/")
        self.run_id = run_id
        self._closed = False

    def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs
    ) -> requests.Response:
        """Make HTTP request to API."""
        url = f"{self.api_url}/api{endpoint}"
        response = requests.request(method, url, **kwargs)
        response.raise_for_status()
        return response

    def create_run(
        self,
        name: str,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        source_name: Optional[str] = None,
        user: Optional[str] = None,
        **kwargs
    ) -> UUID:
        """
        Create a new experiment run.

        Args:
            name: Name of the experiment
            description: Optional description
            tags: List of tags for categorization
            source_name: Name of the source script
            user: Username running the experiment
            **kwargs: Additional metadata

        Returns:
            Run ID (UUID)
        """
        data = {
            "name": name,
            "description": description,
            "tags": tags or [],
            "source_name": source_name,
            "user": user or os.getenv("USER", "unknown"),
            **kwargs
        }

        response = self._request("POST", "/runs/", json=data)
        result = response.json()
        self.run_id = UUID(result["id"])
        return self.run_id

    def log_param(
        self,
        key: str,
        value: Any,
        value_type: Optional[str] = None
    ) -> None:
        """
        Log a single parameter.

        Args:
            key: Parameter name
            value: Parameter value
            value_type: Type hint (int, float, string, bool, json)
        """
        if not self.run_id:
            raise ValueError("No active run. Call create_run() first.")

        # Auto-detect type if not specified
        if value_type is None:
            if isinstance(value, bool):
                value_type = "bool"
            elif isinstance(value, int):
                value_type = "int"
            elif isinstance(value, float):
                value_type = "float"
            elif isinstance(value, (dict, list)):
                value_type = "json"
                value = json.dumps(value)
            else:
                value_type = "string"

        # Convert value to string
        if not isinstance(value, str):
            if value_type == "json":
                value = json.dumps(value)
            else:
                value = str(value)

        data = {
            "key": key,
            "value": value,
            "value_type": value_type
        }

        self._request("POST", f"/runs/{self.run_id}/parameters/", json=data)

    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log multiple parameters at once.

        Args:
            params: Dictionary of parameter key-value pairs
        """
        if not self.run_id:
            raise ValueError("No active run. Call create_run() first.")

        parameters = []
        for key, value in params.items():
            # Auto-detect type
            if isinstance(value, bool):
                value_type = "bool"
            elif isinstance(value, int):
                value_type = "int"
            elif isinstance(value, float):
                value_type = "float"
            elif isinstance(value, (dict, list)):
                value_type = "json"
                value = json.dumps(value)
            else:
                value_type = "string"

            # Convert to string
            if not isinstance(value, str):
                if value_type == "json":
                    value = json.dumps(value)
                else:
                    value = str(value)

            parameters.append({
                "key": key,
                "value": value,
                "value_type": value_type
            })

        data = {"parameters": parameters}
        self._request("POST", f"/runs/{self.run_id}/parameters/batch", json=data)

    def log_metric(
        self,
        name: str,
        value: float,
        step: int = 0,
        epoch: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log a single metric value.

        Args:
            name: Metric name (e.g., "train_loss", "accuracy")
            value: Metric value
            step: Step/iteration number
            epoch: Optional epoch number
            context: Additional context metadata
        """
        if not self.run_id:
            raise ValueError("No active run. Call create_run() first.")

        data = {
            "name": name,
            "value": float(value),
            "step": step,
            "epoch": epoch,
            "context": context
        }

        self._request("POST", f"/runs/{self.run_id}/metrics/", json=data)

    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: int = 0,
        epoch: Optional[int] = None
    ) -> None:
        """
        Log multiple metrics at once.

        Args:
            metrics: Dictionary of metric name-value pairs
            step: Step/iteration number
            epoch: Optional epoch number
        """
        if not self.run_id:
            raise ValueError("No active run. Call create_run() first.")

        metrics_list = [
            {
                "name": name,
                "value": float(value),
                "step": step,
                "epoch": epoch
            }
            for name, value in metrics.items()
        ]

        data = {"metrics": metrics_list}
        self._request("POST", f"/runs/{self.run_id}/metrics/batch", json=data)

    def log_artifact(
        self,
        file_path: Union[str, Path],
        artifact_type: Optional[str] = None,
        name: Optional[str] = None
    ) -> None:
        """
        Upload and log an artifact file.

        Args:
            file_path: Path to the artifact file
            artifact_type: Type of artifact (model, plot, data, etc.)
            name: Optional custom name (defaults to filename)
        """
        if not self.run_id:
            raise ValueError("No active run. Call create_run() first.")

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Artifact file not found: {file_path}")

        name = name or file_path.name

        with open(file_path, "rb") as f:
            files = {"file": (name, f)}
            params = {}
            if artifact_type:
                params["artifact_type"] = artifact_type

            self._request(
                "POST",
                f"/runs/{self.run_id}/artifacts/upload",
                files=files,
                params=params
            )

    def complete(self) -> None:
        """Mark the run as completed."""
        if not self.run_id:
            return

        self._request("POST", f"/runs/{self.run_id}/complete")
        self._closed = True

    def fail(self) -> None:
        """Mark the run as failed."""
        if not self.run_id:
            return

        self._request("POST", f"/runs/{self.run_id}/fail")
        self._closed = True

    def terminate(self) -> None:
        """Mark the run as terminated."""
        if not self.run_id:
            return

        self._request("POST", f"/runs/{self.run_id}/terminate")
        self._closed = True

    def get_run(self) -> Dict[str, Any]:
        """Get current run details."""
        if not self.run_id:
            raise ValueError("No active run.")

        response = self._request("GET", f"/runs/{self.run_id}")
        return response.json()

    def get_metrics(
        self,
        name: Optional[str] = None,
        step_min: Optional[int] = None,
        step_max: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Get metrics for the current run."""
        if not self.run_id:
            raise ValueError("No active run.")

        params = {}
        if name:
            params["name"] = name
        if step_min is not None:
            params["step_min"] = step_min
        if step_max is not None:
            params["step_max"] = step_max

        response = self._request("GET", f"/runs/{self.run_id}/metrics/", params=params)
        return response.json()

    def get_parameters(self) -> Dict[str, Any]:
        """Get all parameters for the current run as a dictionary."""
        if not self.run_id:
            raise ValueError("No active run.")

        response = self._request("GET", f"/runs/{self.run_id}/parameters/dict")
        return response.json()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if self.run_id and not self._closed:
            if exc_type is None:
                self.complete()
            else:
                self.fail()


# Convenience alias
Experiment = ExperimentTracker


# Global experiment instance for simplified API
_global_experiment: Optional[ExperimentTracker] = None


def init_experiment(name: str, **kwargs) -> ExperimentTracker:
    """
    Initialize a global experiment.

    Args:
        name: Experiment name
        **kwargs: Additional arguments for create_run

    Returns:
        ExperimentTracker instance
    """
    global _global_experiment
    _global_experiment = ExperimentTracker()
    _global_experiment.create_run(name, **kwargs)
    return _global_experiment


def log_param(key: str, value: Any) -> None:
    """Log a parameter using the global experiment."""
    if _global_experiment is None:
        raise ValueError("No active experiment. Call init_experiment() first.")
    _global_experiment.log_param(key, value)


def log_params(params: Dict[str, Any]) -> None:
    """Log parameters using the global experiment."""
    if _global_experiment is None:
        raise ValueError("No active experiment. Call init_experiment() first.")
    _global_experiment.log_params(params)


def log_metric(name: str, value: float, step: int = 0, **kwargs) -> None:
    """Log a metric using the global experiment."""
    if _global_experiment is None:
        raise ValueError("No active experiment. Call init_experiment() first.")
    _global_experiment.log_metric(name, value, step, **kwargs)


def log_metrics(metrics: Dict[str, float], step: int = 0, **kwargs) -> None:
    """Log metrics using the global experiment."""
    if _global_experiment is None:
        raise ValueError("No active experiment. Call init_experiment() first.")
    _global_experiment.log_metrics(metrics, step, **kwargs)


def log_artifact(file_path: Union[str, Path], **kwargs) -> None:
    """Log an artifact using the global experiment."""
    if _global_experiment is None:
        raise ValueError("No active experiment. Call init_experiment() first.")
    _global_experiment.log_artifact(file_path, **kwargs)


def end_experiment() -> None:
    """End the global experiment."""
    global _global_experiment
    if _global_experiment:
        _global_experiment.complete()
        _global_experiment = None
