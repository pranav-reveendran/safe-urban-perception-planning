# ML Experiment Tracker 🔬

A production-ready microservice for tracking machine learning experiments. Track metrics, parameters, artifacts, and metadata in a structured way with support for concurrent runs, visualization, and comparison.

## Features ✨

- **Comprehensive Tracking**: Log metrics, hyperparameters, artifacts, and metadata
- **Concurrent Runs**: Support for multiple simultaneous experiments
- **RESTful API**: FastAPI-based backend with automatic documentation
- **Web Dashboard**: Interactive Streamlit UI for visualization and comparison
- **Flexible Storage**: Local filesystem or S3-compatible object storage
- **Python SDK**: Clean, intuitive client library
- **Production Ready**: Docker support, PostgreSQL backend, proper error handling
- **Lightweight**: Minimal dependencies, easy to deploy

## Architecture 🏗️

```
exp_tracker/
├── api/              # FastAPI backend
│   ├── main.py       # Application entry point
│   └── routes/       # API endpoints
├── db/               # Database models and schemas
│   ├── models.py     # SQLAlchemy ORM models
│   ├── schemas.py    # Pydantic validation schemas
│   └── database.py   # Database connection
├── storage/          # Storage backends
│   ├── local.py      # Local filesystem storage
│   └── s3.py         # S3 storage
├── client/           # Python SDK
│   └── tracker.py    # Experiment tracking client
└── ui/               # Streamlit dashboard
    └── streamlit_app.py
```

## Quick Start 🚀

### Using Docker Compose (Recommended)

1. **Clone and navigate to the directory:**
```bash
cd exp_tracker
```

2. **Copy environment configuration:**
```bash
cp .env.example .env
```

3. **Start all services:**
```bash
docker-compose up -d
```

This will start:
- **API**: http://localhost:8000
- **Dashboard**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs
- **PostgreSQL**: localhost:5432

### Manual Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set up database:**
```bash
# For development, SQLite is used by default
export DATABASE_URL="sqlite:///./exp_tracker.db"

# For production, use PostgreSQL
export DATABASE_URL="postgresql://user:password@localhost:5432/exptracker"
```

3. **Start the API:**
```bash
python -m uvicorn exp_tracker.api.main:app --host 0.0.0.0 --port 8000
```

4. **Start the dashboard (in another terminal):**
```bash
streamlit run exp_tracker/ui/streamlit_app.py
```

## Usage Examples 📖

### Basic Usage with Context Manager

```python
from exp_tracker.client import Experiment

# Create and track an experiment
with Experiment() as exp:
    exp.create_run("resnet50_training")

    # Log hyperparameters
    exp.log_params({
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 100,
        "optimizer": "adam"
    })

    # Training loop
    for epoch in range(100):
        # ... training code ...
        train_loss = 0.5 - (epoch * 0.004)
        val_accuracy = 0.6 + (epoch * 0.003)

        # Log metrics
        exp.log_metrics({
            "train_loss": train_loss,
            "val_accuracy": val_accuracy
        }, step=epoch)

    # Log model artifact
    exp.log_artifact("model.pt", artifact_type="model")
```

### Global API Style

```python
from exp_tracker.client import (
    init_experiment,
    log_param,
    log_metric,
    log_artifact,
    end_experiment
)

# Initialize experiment
init_experiment("image_classification_v2", tags=["resnet", "imagenet"])

# Log parameters
log_param("lr", 0.001)
log_param("batch_size", 64)

# Training loop
for step in range(1000):
    loss = train_step()
    log_metric("loss", loss, step=step)

# Save and log model
log_artifact("trained_model.pt", artifact_type="checkpoint")

# Complete experiment
end_experiment()
```

### Manual Control

```python
from exp_tracker.client import ExperimentTracker

tracker = ExperimentTracker(api_url="http://localhost:8000")

# Create a new run
run_id = tracker.create_run(
    name="bert_finetuning",
    description="Fine-tuning BERT on custom dataset",
    tags=["nlp", "bert", "classification"],
    user="data-scientist"
)

# Log single parameter
tracker.log_param("model", "bert-base-uncased")

# Log batch of parameters
tracker.log_params({
    "max_seq_length": 512,
    "learning_rate": 2e-5,
    "warmup_steps": 500
})

# Log metrics over time
for epoch in range(10):
    for step in range(100):
        tracker.log_metric("train_loss", loss_value, step=step)

# Mark as completed
tracker.complete()
```

### Error Handling

```python
from exp_tracker.client import Experiment

exp = Experiment()
run_id = exp.create_run("robust_training")

try:
    # Training code
    exp.log_params(config)

    for step in range(max_steps):
        exp.log_metric("loss", loss, step=step)

except Exception as e:
    exp.fail()  # Mark as failed
    raise
else:
    exp.complete()  # Mark as completed
```

## API Endpoints 🔌

### Runs
- `POST /api/runs/` - Create a new run
- `GET /api/runs/` - List runs with filters
- `GET /api/runs/{run_id}` - Get run details
- `PATCH /api/runs/{run_id}` - Update run
- `POST /api/runs/{run_id}/complete` - Mark run as completed
- `DELETE /api/runs/{run_id}` - Delete run

### Metrics
- `POST /api/runs/{run_id}/metrics/` - Log single metric
- `POST /api/runs/{run_id}/metrics/batch` - Log multiple metrics
- `GET /api/runs/{run_id}/metrics/` - Get metrics with filters
- `GET /api/runs/{run_id}/metrics/names` - Get unique metric names
- `GET /api/runs/{run_id}/metrics/latest` - Get latest values

### Parameters
- `POST /api/runs/{run_id}/parameters/` - Log single parameter
- `POST /api/runs/{run_id}/parameters/batch` - Log multiple parameters
- `GET /api/runs/{run_id}/parameters/` - Get all parameters
- `GET /api/runs/{run_id}/parameters/dict` - Get parameters as dict
- `GET /api/runs/{run_id}/parameters/{key}` - Get specific parameter

### Artifacts
- `POST /api/runs/{run_id}/artifacts/` - Register artifact
- `POST /api/runs/{run_id}/artifacts/upload` - Upload artifact file
- `GET /api/runs/{run_id}/artifacts/` - List artifacts
- `GET /api/runs/{run_id}/artifacts/{artifact_id}/download` - Download artifact

### Health
- `GET /health` - Health check
- `GET /api/runs/stats` - Get statistics

Full API documentation available at: http://localhost:8000/docs

## Dashboard Features 📊

The Streamlit dashboard provides:

1. **Overview Dashboard**
   - Key statistics (total runs, status distribution)
   - Recent runs
   - Status distribution chart

2. **Runs Browser**
   - Filter by status, tags
   - Search functionality
   - Expandable run details

3. **Run Details**
   - Complete run information
   - Parameter table
   - Interactive metric plots
   - Artifact listing

4. **Compare Runs**
   - Side-by-side parameter comparison
   - Overlaid metric plots
   - Multi-run analysis

5. **Search**
   - Full-text search across runs
   - Filter by multiple criteria

## Configuration ⚙️

### Environment Variables

```bash
# Database
DATABASE_URL=postgresql://user:password@host:5432/dbname

# Storage
STORAGE_TYPE=local  # or 's3'
STORAGE_PATH=./artifacts

# S3 Storage (if STORAGE_TYPE=s3)
S3_BUCKET=my-ml-experiments
S3_PREFIX=experiments/
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1

# API
HOST=0.0.0.0
PORT=8000
CORS_ORIGINS=*

# Client
TRACKER_API_URL=http://localhost:8000
```

### Storage Backends

**Local Storage** (default):
```python
STORAGE_TYPE=local
STORAGE_PATH=/path/to/artifacts
```

**S3 Storage**:
```python
STORAGE_TYPE=s3
S3_BUCKET=my-experiments
S3_PREFIX=runs/
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1
```

## Integration Examples 🔗

### PyTorch

```python
from exp_tracker.client import Experiment
import torch
import torch.nn as nn

exp = Experiment()
exp.create_run("pytorch_cnn_training")

# Log model architecture
exp.log_param("model_type", "CNN")
exp.log_params({
    "num_layers": 5,
    "hidden_dim": 256,
    "dropout": 0.3
})

# Training loop
model = MyModel()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(100):
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = nn.functional.cross_entropy(output, target)
        loss.backward()
        optimizer.step()

        # Log metrics
        exp.log_metric("train_loss", loss.item(), step=epoch * len(train_loader) + batch_idx)

    # Validation
    val_acc = validate(model, val_loader)
    exp.log_metric("val_accuracy", val_acc, step=epoch)

# Save and log model
torch.save(model.state_dict(), "model.pt")
exp.log_artifact("model.pt", artifact_type="checkpoint")

exp.complete()
```

### TensorFlow/Keras

```python
from exp_tracker.client import Experiment
import tensorflow as tf

class ExperimentCallback(tf.keras.callbacks.Callback):
    def __init__(self, experiment):
        super().__init__()
        self.exp = experiment

    def on_epoch_end(self, epoch, logs=None):
        for metric_name, value in logs.items():
            self.exp.log_metric(metric_name, value, step=epoch)

exp = Experiment()
exp.create_run("keras_training")

exp.log_params({
    "optimizer": "adam",
    "loss": "categorical_crossentropy",
    "batch_size": 32
})

model = create_model()
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=50,
    callbacks=[ExperimentCallback(exp)]
)

model.save("model.h5")
exp.log_artifact("model.h5", artifact_type="model")
exp.complete()
```

### Scikit-learn

```python
from exp_tracker.client import Experiment
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import joblib

exp = Experiment()
exp.create_run("random_forest_classification")

# Log parameters
params = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 2,
    "random_state": 42
}
exp.log_params(params)

# Train model
clf = RandomForestClassifier(**params)
clf.fit(X_train, y_train)

# Evaluate and log metrics
y_pred = clf.predict(X_test)
exp.log_metrics({
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, average='weighted'),
    "recall": recall_score(y_test, y_pred, average='weighted')
})

# Save and log model
joblib.dump(clf, "model.pkl")
exp.log_artifact("model.pkl", artifact_type="model")

exp.complete()
```

## Development 🛠️

### Running Tests

```bash
pytest exp_tracker/tests/
```

### Code Formatting

```bash
black exp_tracker/
flake8 exp_tracker/
```

### Type Checking

```bash
mypy exp_tracker/
```

## Deployment 🚢

### Docker Compose (Production)

```yaml
# Override docker-compose.yml for production
version: '3.8'

services:
  api:
    environment:
      DATABASE_URL: postgresql://user:pass@prod-db:5432/exptracker
      STORAGE_TYPE: s3
      S3_BUCKET: prod-ml-experiments
    deploy:
      replicas: 3
      resources:
        limits:
          cpus: '2'
          memory: 2G
```

### Kubernetes

Helm charts and Kubernetes manifests can be added for cloud deployment.

## Roadmap 🗺️

- [ ] WebSocket support for real-time metric streaming
- [ ] Advanced search with Elasticsearch
- [ ] Automated hyperparameter comparison
- [ ] Integration with MLflow artifacts
- [ ] Authentication and authorization
- [ ] Multi-user support with teams
- [ ] Automated model versioning
- [ ] Export to common formats (TensorBoard, Weights & Biases)

## Contributing 🤝

Contributions are welcome! Please feel free to submit a Pull Request.

## License 📄

MIT License - See LICENSE file for details

## Support 💬

For issues, questions, or contributions, please open an issue on GitHub.

---

Built with ❤️ for the ML community
