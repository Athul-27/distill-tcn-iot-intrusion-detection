# Distill-TCN for IoT Intrusion Detection

This repository contains the notebooks, preprocessing workflow, knowledge-distillation experiments, final trained weights, figures, results, and manuscript for **Distill-TCN: A Lightweight Anomaly-Based Intrusion Detection Model for IoT Networks**.

The project trains a high-capacity Temporal Convolutional Network teacher and transfers its knowledge to a compact student model for IoT anomaly detection.

## Repository structure

```text
.
├── merge-1m-rows.ipynb       # Combine and balance IoT-23 captures
├── preproc.ipynb             # Clean, transform, split, and save data
├── model.ipynb               # Baseline TCN and knowledge distillation
├── new_model.ipynb           # Attention TCN and distillation experiments
├── models/                   # Selected teacher and student weights
├── results/                  # Distillation experiment metrics
├── figures/                  # Architecture and evaluation figures
└── Paper.pdf                 # Project manuscript
```

## Dataset

The 50.8 MB balanced CSV and generated arrays are intentionally not committed.

1. Obtain the official **IoT-23** dataset from Stratos Lab: <https://www.stratoslab.com/iot23/>.
2. Place the source captures under `iot_23_datasets_small/opt/Malware-Project/BigDataset/IoTScenarios`, matching the path expected by `merge-1m-rows.ipynb`.
3. Run the notebooks below. The first notebook creates `IoT23_1M_balanced.csv`; the preprocessing notebook creates `processed_iot23/`.

Respect the dataset provider's terms when downloading or redistributing the source captures.

## Environment

The notebooks were developed with Python 3.11 and PyTorch. Install the required packages with:

```bash
python -m pip install -r requirements.txt
```

## Reproduction

Run the notebooks in this order:

1. `merge-1m-rows.ipynb`
2. `preproc.ipynb`
3. `model.ipynb`
4. `new_model.ipynb`

Intermediate checkpoints, the balanced CSV, fitted preprocessing objects, and processed splits are regenerated locally and excluded from Git. The repository tracks only the two final teacher/student weights.

## Selected results

The student with temperature `4.0` and distillation weight `0.5` has the highest reported test accuracy in the experiment table:

| Metric | Score |
| --- | ---: |
| Test accuracy | 0.875328 |
| Test precision | 0.878552 |
| Test recall | 0.875328 |
| Test F1 score | 0.875062 |
| Test AUC | 0.934270 |

See `results/kd_experiment_results.csv` for all three distillation configurations.

## Model weights

- `models/best_teacher_improved.pth`: attention-TCN teacher weights.
- `models/best_student_temp_4.0_alpha_0.5.pth`: selected attention-TCN student weights.

Both files contain PyTorch `state_dict` objects. Load them using the corresponding `TCNWithAttention` definitions in `new_model.ipynb` and `torch.load(..., weights_only=True)`.
