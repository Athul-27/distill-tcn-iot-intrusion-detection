# Distill-TCN: Lightweight IoT Intrusion Detection

<div align="center">

![Distill-TCN banner: attention TCN knowledge distillation for IoT intrusion detection](assets/readme_banner.png)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![IoT-23 Dataset](https://img.shields.io/badge/Dataset-IoT--23-0A66C2?style=for-the-badge)](https://www.stratoslab.com/iot23/)
[![Results Included](https://img.shields.io/badge/Status-Results%20included-22C55E?style=for-the-badge)](#results)

</div>

Research notebooks and artifacts for **Distill-TCN: A Lightweight Anomaly-Based Intrusion Detection Model for IoT Networks**. The project uses knowledge distillation to transfer anomaly-detection capability from a high-capacity Temporal Convolutional Network teacher into a compact student suitable for resource-constrained IoT environments.

## Overview

The workflow combines and balances one million IoT-23 traffic records, engineers 25 numerical features, trains an attention-based TCN teacher, and evaluates several knowledge-distillation configurations. The selected student preserves most of the teacher's classification performance while using substantially fewer parameters.

| Component | Architecture | Parameters |
| --- | --- | ---: |
| Teacher | TCN with channels `[128, 256]` and multi-head attention | 529,410 |
| Student | TCN with channels `[64, 128]` and multi-head attention | 133,634 |

The distillation loss combines cross-entropy with a temperature-scaled KL-divergence term. The notebook experiments evaluate temperatures `3.0`, `4.0`, and `6.0` with distillation weights `0.7`, `0.5`, and `0.3`, respectively.

### At a glance

<div align="center">

![Selected test accuracy: 0.875328](https://img.shields.io/badge/Test%20accuracy-0.875328-0891B2?style=for-the-badge)
![Selected test AUC: 0.934270](https://img.shields.io/badge/Test%20AUC-0.934270-059669?style=for-the-badge)
![Student parameters: 133,634](https://img.shields.io/badge/Student%20parameters-133%2C634-7C3AED?style=for-the-badge)
![Parameter reduction: 74.8%](https://img.shields.io/badge/Fewer%20parameters-74.8%25-C026D3?style=for-the-badge)

</div>

The selected student has **133,634 parameters**, approximately **4× fewer** than the 529,410-parameter teacher, while retaining competitive detection performance.

## Distillation sweep

<div align="center">

![Animated comparison of student accuracy, precision, recall, F1, and AUC across the three distillation configurations](assets/distillation_results.gif)

</div>

The animation cycles through all three experiments. Each frame uses the corresponding row from `results/kd_experiment_results.csv`.

## Results

All values below come from `results/kd_experiment_results.csv`. Precision, recall, and F1 are weighted metrics; AUC is computed for binary classification.

| Temperature | Distillation weight | Test accuracy | Test precision | Test recall | Test F1 | Test AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.0 | 0.7 | 0.875104 | 0.878304 | 0.875104 | 0.874839 | 0.934280 |
| **4.0** | **0.5** | **0.875328** | **0.878552** | **0.875328** | **0.875062** | **0.934270** |
| 6.0 | 0.3 | 0.875317 | 0.878537 | 0.875317 | 0.875052 | 0.934376 |

The configuration with temperature `4.0` and weight `0.5` is retained as the final student because it has the highest reported test accuracy. The `6.0` configuration has a marginally higher AUC.

## Repository map

```text
.
├── merge-1m-rows.ipynb
├── preproc.ipynb
├── model.ipynb
├── new_model.ipynb
├── requirements.txt
├── Paper.pdf
├── assets/
│   ├── readme_banner.png
│   └── distillation_results.gif
├── figures/
│   ├── Architecture.png
│   ├── confusion_matrix.png
│   ├── data_distribution.png
│   ├── inference_latency.png
│   └── model_size.png
├── models/
│   ├── best_teacher_improved.pth
│   └── best_student_temp_4.0_alpha_0.5.pth
└── results/
    └── kd_experiment_results.csv
```

| Path | Contents |
| --- | --- |
| `merge-1m-rows.ipynb` | Selects IoT-23 connection-log fields, merges captures, and creates a balanced dataset. |
| `preproc.ipynb` | Cleans values, creates missing-value indicators, applies log1p and scaling, encodes categories, and saves train/validation/test splits. |
| `model.ipynb` | Implements the baseline TCN and initial knowledge-distillation experiment. |
| `new_model.ipynb` | Implements the attention-based teacher and student, runs the distillation sweep, evaluates the models, and generates figures. |
| `models/` | Contains only the selected teacher and student `state_dict` checkpoints. |
| `results/` | Contains the complete numerical comparison of the three student configurations. |
| `figures/` | Contains the architecture diagram, class distribution, confusion matrix, latency comparison, and model-size comparison. |
| `Paper.pdf` | Project manuscript. |
| `assets/` | README banner and animated distillation results. |

<details>
<summary><strong>Dataset setup, quick start, and reproduction guide</strong></summary>

<br>

### Dataset setup

The source data and generated datasets are **not committed**. The repository excludes the 50.8 MB balanced CSV, processed `.npz` splits, fitted scaler/encoders, intermediate checkpoints, and notebook checkpoints.

1. Obtain the official [IoT-23 dataset from Stratos Lab](https://www.stratoslab.com/iot23/).
2. Place the downloaded captures so that the scenario directories are under the following path:

```text
iot_23_datasets_small/opt/Malware-Project/BigDataset/IoTScenarios/
```

3. Run the notebooks in order. The first notebook creates `IoT23_1M_balanced.csv`; preprocessing creates `processed_iot23/`.

The merge step uses 500,000 benign and 500,000 malicious records. Preprocessing creates 25 features and splits the data into 750,000 training, 156,250 validation, and 93,750 test records. Respect the dataset provider's terms when downloading or redistributing the captures.

### Quick start

#### Prerequisites

- Git
- Python 3.11
- Enough RAM and disk space for the source captures and generated arrays
- An NVIDIA GPU is useful for training, but the notebooks can select CPU when CUDA is unavailable

Clone the repository and create an isolated environment:

```bash
git clone https://github.com/Athul-27/distill-tcn-iot-intrusion-detection.git
cd distill-tcn-iot-intrusion-detection
python -m venv .venv
```

Activate the environment:

```text
Windows: .venv\Scripts\activate
macOS/Linux: source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start Jupyter:

```bash
jupyter lab
```

### Reproduction guide

Run the notebooks in this order:

1. **`merge-1m-rows.ipynb`** — create `IoT23_1M_balanced.csv` from the source captures.
2. **`preproc.ipynb`** — create `processed_iot23/` with the scaled feature arrays, labels, scaler, and encoders.
3. **`model.ipynb`** — reproduce the baseline TCN and initial knowledge-distillation experiment.
4. **`new_model.ipynb`** — train the teacher, run all three distillation configurations, evaluate the students, write `results/kd_experiment_results.csv`, and generate the evaluation figures.

The final loading and measurement cells in `new_model.ipynb` use the teacher checkpoint, the best student selected from the results table, CPU inference, and randomized sample tensors. Regenerating the figures can therefore produce slightly different latency values across hardware.

<br>
</details>

## Model weights

Both checkpoints are PyTorch `state_dict` files and expect the `TCNWithAttention` architecture defined in `new_model.ipynb`:

- `models/best_teacher_improved.pth`
- `models/best_student_temp_4.0_alpha_0.5.pth`

Use `torch.load(..., weights_only=True)` when loading them. If the classes are extracted into a Python module, instantiate the teacher with `[128, 256]` channels and the student with `[64, 128]` channels, both with attention enabled and two output classes.

## Figures

| Figure | Description |
| --- | --- |
| `Architecture.png` | Distillation and TCN architecture. |
| `data_distribution.png` | Distribution of traffic classes in the dataset. |
| `confusion_matrix.png` | Selected student confusion matrix on the test set. |
| `inference_latency.png` | Teacher-versus-student CPU inference latency. |
| `model_size.png` | Teacher-versus-student checkpoint sizes. |

## Citation

If this project is useful, please cite:

> S. Athul, Senthil Murugan Balakrishnan, Vyshnav Vinod, and Jacob Victor, “Distill-TCN: A Lightweight Anomaly-Based Intrusion Detection Model for IoT Networks.”

Also cite the official IoT-23 dataset when using or comparing against the source data.
