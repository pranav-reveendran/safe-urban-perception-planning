"""
ML Experiment Tracker

A production-ready microservice for tracking machine learning experiments.
"""

__version__ = "1.0.0"
__author__ = "ML Experiment Tracker Team"

from exp_tracker.client import (
    Experiment,
    ExperimentTracker,
    init_experiment,
    log_param,
    log_params,
    log_metric,
    log_metrics,
    log_artifact,
    end_experiment
)

__all__ = [
    "Experiment",
    "ExperimentTracker",
    "init_experiment",
    "log_param",
    "log_params",
    "log_metric",
    "log_metrics",
    "log_artifact",
    "end_experiment",
]
