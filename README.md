# Pneumonia Detection from Chest X-rays

Educational binary image-classification project using PyTorch, MedMNIST, Streamlit and Grad-CAM. It classifies low-resolution 28×28 grayscale pediatric chest X-rays as Normal or Pneumonia. It is a research prototype, not a clinically validated diagnostic tool; displayed scores are not medically calibrated probabilities.

## Problem and objective

Demonstrate a reproducible medical-image classification workflow: use official dataset partitions, train a compact CNN, evaluate it on the independent test set, and visualize gradient-based attribution. This software is for education and research only, not patient care.

## Dataset

PneumoniaMNIST provides 4,708 train, 524 validation and 624 test images. MedMNIST downloads the official splits. Images are grayscale, resized to 28×28 and scaled to [0,1]. Training samples alone receive random horizontal flips and quarter-turn rotations. Source and dataset documentation: https://medmnist.com/.

## Model and method

Three convolution blocks use 32, 64 and 128 channels. Each has 3×3 convolution, batch normalization, ReLU and 2×2 max pooling. Adaptive average pooling, dropout and a two-class linear layer finish the model. Weighted cross-entropy, Adam (0.001), batch size 64, seed 42 and early stopping (patience 3, max 10 epochs) are used. The best validation-loss checkpoint is evaluated only on the held-out test split.

```mermaid
flowchart LR
 A[Official MedMNIST splits] --> B[Gray / resize / normalize]
 B --> C[Training-only augmentation]
 C --> D[CNN training]
 D --> E[Best validation checkpoint]
 E --> F[Independent test metrics]
 E --> G[Streamlit inference]
 G --> H[Gradient-based Grad-CAM]
```

## Setup and use (Windows PowerShell)

```powershell
& 'C:\Users\harsh\AppData\Local\Programs\Python\Python311\python.exe' -m venv 'C:\Users\harsh\venvs\pneumonia'
& 'C:\Users\harsh\venvs\pneumonia\Scripts\python.exe' -m pip install --upgrade pip setuptools wheel
& 'C:\Users\harsh\venvs\pneumonia\Scripts\python.exe' -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& 'C:\Users\harsh\venvs\pneumonia\Scripts\python.exe' -m pip install -r requirements.txt
& 'C:\Users\harsh\venvs\pneumonia\Scripts\python.exe' train.py --smoke-test
& 'C:\Users\harsh\venvs\pneumonia\Scripts\python.exe' train.py --epochs 5
& 'C:\Users\harsh\venvs\pneumonia\Scripts\python.exe' evaluate.py
& 'C:\Users\harsh\venvs\pneumonia\Scripts\python.exe' -m streamlit run app.py --server.port 8501
```

The dashboard is served at http://localhost:8501. The verified interpreter is `C:\Users\harsh\venvs\pneumonia\Scripts\python.exe`; `.vscode/settings.json` selects it for this workspace. This environment uses PyTorch CPU wheels. Data is stored under `data/`, weights at `models/best_model.pth`, and metric JSON, report and figures under `results/`. The Streamlit app caches model loading and never trains at startup. To regenerate metrics, run `evaluate.py` with the same interpreter after training.

## Results

On the fixed-seed five-epoch CPU run, the independent 624-image test split yielded accuracy **89.26%**, precision **88.00%**, recall/sensitivity **95.90%**, specificity **78.21%**, F1 **91.78%**, and ROC-AUC **0.9605**. Confusion matrix (actual rows Normal, Pneumonia; predicted columns Normal, Pneumonia): `[[183, 51], [16, 374]]`. These are observed results for this run and split, not evidence of clinical readiness. Full metrics are in `results/metrics.json`; per-class details are in `results/classification_report.txt`. Learning curves, ROC, confusion matrix, predictions, dataset samples and gradient-derived Grad-CAM examples are also in `results/`. See `docs/project_report.md` for discussion.

## Limitations and future work

The tiny pediatric images do not represent adult populations or other scanners and hospitals. Dataset bias, spurious correlations and limited resolution constrain generalization. Neither classification scores nor Grad-CAM are clinically validated. Future work includes external validation, higher-resolution data, subgroup and calibration studies, and clinical oversight.

## Structure

`app.py` dashboard; `train.py` training; `evaluate.py` metrics and visualizations; `model.py` CNN; `dataset.py` loading and preprocessing; `predict.py` inference; `gradcam.py` attribution; `docs/project_report.md` academic-style report.
