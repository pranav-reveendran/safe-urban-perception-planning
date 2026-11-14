# Safe urban perception

Pedestrians are small, partly hidden, and often far away. This project trains an attention-enhanced U-Net to segment them, and compares that model with a plain U-Net on the same city scenes.

The result that matters is not the overall mIoU. It is the people the baseline misses, especially past 50 meters, where the scene gets sparse and a miss is the dangerous kind.

## Headline numbers

From `results/RESULTS_ANALYSIS.md`, attention plus a class-weighted loss versus the baseline U-Net:

| Metric | Baseline | This model | Change |
|---|---|---|---|
| Pedestrian mIoU | 55.4% | 71.4% | +28.9% relative |
| Overall mIoU | — | 68.2% | +11.8% vs baseline |
| Precision | — | 88.3% | +13.2 points |
| Recall | — | 82.1% | +16.9 points |
| F1 | — | 85.1% | +15.3 points |
| Missed pedestrians | — | — | false negatives down 42% |

The ablation is the actual finding. Attention and the loss are not substitutes.

| Model | Pedestrian mIoU | Gain vs baseline |
|---|---|---|
| Baseline U-Net | 55.4% | — |
| Better loss only | 60.2% | +4.8 points |
| Attention only | 65.5% | +10.1 points |
| Both | 71.4% | +16.0 points |

Distance is where the gap opens:

| Range | Baseline | Proposed | Gain |
|---|---|---|---|
| 0–30 m | 68.1% | 79.2% | +11.1 |
| 30–50 m | 51.5% | 70.1% | +18.6 |
| Beyond 50 m | 29.3% | 55.8% | +26.5 |

## Architecture

```mermaid
flowchart TB
  I["Urban scene"] --> E["U-Net encoder"]
  E --> A["Attention modules"]
  A --> D["Decoder"]
  L["Class-weighted loss"] --> D
  D --> M["Pedestrian mask"]
```

`models/baseline_unet.py` is the control. `models/attention_unet.py` and `models/attention_modules.py` are the model under test. Training entry points are `experiments/train.py` and `experiments/evaluate.py`. Configs live in `configs/`, including a memory-optimized setup and a fine-tune yaml.

## Figures

![Architecture](results/figures/architecture_diagram.png)

![Ablation](results/figures/ablation_study.png)

![Where the model looks](results/figures/attention_visualization.png)

![Baseline against the attention model](results/figures/performance_comparison.png)

![Example segmentations](results/figures/segmentation_examples.png)

## Repository map

| Path | What it is |
|---|---|
| `examples/basic_usage/train_baseline.py` | Train the control |
| `examples/inference/single_frame_inference.py` | One frame, one mask |
| `notebooks/data_exploration.ipynb` | What the scenes look like |
| `data/splits/` | Train, val, and test scene lists |
| `docs/getting_started.md` | Setup |
| `results/RESULTS_ANALYSIS.md` | The full write-up of the table above |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/train.py
python experiments/evaluate.py
python examples/inference/single_frame_inference.py
```

## What this signals

Vision work with an evaluation a safety team would recognize: a baseline, an ablation, and a slice (distance) where the improvement is largest because that is where people disappear.
