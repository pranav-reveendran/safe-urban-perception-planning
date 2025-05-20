"""
Example training script demonstrating ML experiment tracking.

This example shows how to use the experiment tracker to log:
- Hyperparameters
- Training/validation metrics
- Model artifacts
- Training metadata

Run the API first:
    python -m uvicorn exp_tracker.api.main:app --host 0.0.0.0 --port 8000

Then run this script:
    python exp_tracker/examples/train_example.py
"""

import os
import sys
import time
import json
import tempfile
from pathlib import Path
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from exp_tracker.client import Experiment


def generate_synthetic_data(n_samples=1000, n_features=20, n_classes=3):
    """Generate synthetic classification data."""
    np.random.seed(42)

    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)

    # Split into train/val/test
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X[train_size+val_size:]
    y_test = y[train_size+val_size:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def train_model(config, train_data, val_data):
    """
    Simulate model training with metrics.

    In a real scenario, this would use PyTorch, TensorFlow, or scikit-learn.
    """
    X_train, y_train = train_data
    X_val, y_val = val_data

    num_epochs = config["num_epochs"]
    batch_size = config["batch_size"]

    # Simulate training progress
    for epoch in range(num_epochs):
        # Simulate batch training
        num_batches = len(X_train) // batch_size

        epoch_train_losses = []
        for batch_idx in range(num_batches):
            # Simulate decreasing loss with some noise
            base_loss = 2.0 * np.exp(-epoch / 20)
            noise = np.random.randn() * 0.1
            batch_loss = max(0.1, base_loss + noise)
            epoch_train_losses.append(batch_loss)

            # Simulate training time
            time.sleep(0.01)

        # Calculate epoch metrics
        train_loss = np.mean(epoch_train_losses)

        # Simulate validation
        val_loss = train_loss * (1.1 + np.random.randn() * 0.05)
        val_accuracy = min(0.95, 0.4 + (epoch / num_epochs) * 0.5 + np.random.randn() * 0.02)
        val_f1_score = val_accuracy * (0.95 + np.random.randn() * 0.03)

        yield epoch, {
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "val_f1_score": float(val_f1_score),
            "learning_rate": config["learning_rate"] * (0.95 ** epoch)  # LR decay
        }


def evaluate_model(test_data):
    """Simulate model evaluation on test set."""
    # Simulate final test metrics
    return {
        "test_loss": 0.45,
        "test_accuracy": 0.87,
        "test_f1_score": 0.85,
        "test_precision": 0.86,
        "test_recall": 0.88
    }


def save_model_artifact():
    """Create a dummy model file to demonstrate artifact logging."""
    temp_dir = tempfile.gettempdir()
    model_path = os.path.join(temp_dir, "model_checkpoint.json")

    # Simulate model weights
    model_data = {
        "architecture": "MLP",
        "layers": [20, 64, 32, 3],
        "weights_shape": [[20, 64], [64, 32], [32, 3]],
        "num_parameters": 20*64 + 64*32 + 32*3
    }

    with open(model_path, "w") as f:
        json.dump(model_data, f, indent=2)

    return model_path


def main():
    """Main training function with experiment tracking."""

    print("=" * 60)
    print("ML Experiment Tracking Demo")
    print("=" * 60)
    print()

    # Configuration
    config = {
        "model_type": "MLP",
        "num_layers": 3,
        "hidden_dim": 64,
        "dropout": 0.3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "num_epochs": 50,
        "optimizer": "adam",
        "weight_decay": 1e-5,
        "dataset": "synthetic_classification",
        "n_samples": 1000,
        "n_features": 20,
        "n_classes": 3
    }

    # Generate data
    print("📊 Generating synthetic data...")
    train_data, val_data, test_data = generate_synthetic_data(
        n_samples=config["n_samples"],
        n_features=config["n_features"],
        n_classes=config["n_classes"]
    )
    print(f"   Training samples: {len(train_data[0])}")
    print(f"   Validation samples: {len(val_data[0])}")
    print(f"   Test samples: {len(test_data[0])}")
    print()

    # Initialize experiment tracker
    print("🔬 Initializing experiment tracker...")

    # Use context manager for automatic completion/failure handling
    with Experiment() as exp:

        # Create a new run
        run_id = exp.create_run(
            name="synthetic_mlp_classification",
            description="Training MLP on synthetic classification data",
            tags=["demo", "mlp", "classification"],
            source_name=__file__,
            user=os.getenv("USER", "demo_user")
        )

        print(f"   Created run: {run_id}")
        print()

        # Log all hyperparameters
        print("⚙️  Logging hyperparameters...")
        exp.log_params(config)
        print(f"   Logged {len(config)} parameters")
        print()

        # Train model
        print("🚀 Training model...")
        print()

        for epoch, metrics in train_model(config, train_data, val_data):
            # Log metrics
            exp.log_metrics(metrics, step=epoch, epoch=epoch)

            # Print progress
            if epoch % 10 == 0 or epoch == config["num_epochs"] - 1:
                print(f"   Epoch {epoch:3d}/{config['num_epochs']} | "
                      f"Train Loss: {metrics['train_loss']:.4f} | "
                      f"Val Acc: {metrics['val_accuracy']:.4f} | "
                      f"Val F1: {metrics['val_f1_score']:.4f}")

        print()
        print("✅ Training completed!")
        print()

        # Evaluate on test set
        print("🧪 Evaluating on test set...")
        test_metrics = evaluate_model(test_data)

        # Log test metrics (step=-1 to distinguish from training)
        for metric_name, value in test_metrics.items():
            exp.log_metric(metric_name, value, step=-1)

        print(f"   Test Accuracy: {test_metrics['test_accuracy']:.4f}")
        print(f"   Test F1 Score: {test_metrics['test_f1_score']:.4f}")
        print()

        # Save and log model artifact
        print("💾 Saving model artifact...")
        model_path = save_model_artifact()
        exp.log_artifact(model_path, artifact_type="model")
        print(f"   Model saved and logged: {model_path}")
        print()

        # Log additional metadata
        print("📝 Logging additional metadata...")
        exp.log_param("training_duration_seconds", config["num_epochs"] * 0.5)
        exp.log_param("final_test_accuracy", test_metrics["test_accuracy"])
        print()

        print("=" * 60)
        print("✨ Experiment completed successfully!")
        print("=" * 60)
        print()
        print(f"Run ID: {run_id}")
        print()
        print("View your experiment:")
        print(f"  - API: http://localhost:8000/api/runs/{run_id}")
        print(f"  - Dashboard: http://localhost:8501")
        print()

        # The context manager will automatically call exp.complete()


def example_without_context_manager():
    """Example showing manual control without context manager."""

    exp = Experiment()

    try:
        # Create run
        run_id = exp.create_run("manual_control_example")

        # Log parameters
        exp.log_param("learning_rate", 0.001)
        exp.log_params({"batch_size": 32, "epochs": 10})

        # Training loop
        for step in range(100):
            loss = 1.0 / (step + 1)  # Dummy decreasing loss
            exp.log_metric("loss", loss, step=step)

        # Mark as completed
        exp.complete()
        print(f"Experiment {run_id} completed!")

    except Exception as e:
        # Mark as failed on error
        exp.fail()
        print(f"Experiment failed: {e}")
        raise


def example_global_api():
    """Example using the global API style."""
    from exp_tracker.client import (
        init_experiment,
        log_param,
        log_params,
        log_metric,
        log_metrics,
        end_experiment
    )

    # Initialize
    init_experiment("global_api_example", tags=["demo", "global"])

    # Log parameters
    log_param("model", "resnet50")
    log_params({"lr": 0.001, "batch_size": 64})

    # Training loop
    for step in range(50):
        log_metric("train_loss", 1.0 / (step + 1), step=step)

    # End experiment
    end_experiment()
    print("Global API example completed!")


if __name__ == "__main__":
    # Check if API is running
    import requests

    api_url = os.getenv("TRACKER_API_URL", "http://localhost:8000")

    try:
        response = requests.get(f"{api_url}/health", timeout=2)
        if response.status_code != 200:
            print("⚠️  Warning: API health check failed")
            print(f"   Make sure the API is running at {api_url}")
            sys.exit(1)
    except requests.exceptions.RequestException:
        print("❌ Error: Cannot connect to the experiment tracking API")
        print(f"   Expected API at: {api_url}")
        print()
        print("Please start the API first:")
        print("   docker-compose up -d")
        print("   OR")
        print("   python -m uvicorn exp_tracker.api.main:app --host 0.0.0.0 --port 8000")
        print()
        sys.exit(1)

    # Run main example
    main()

    # Uncomment to run other examples:
    # example_without_context_manager()
    # example_global_api()
