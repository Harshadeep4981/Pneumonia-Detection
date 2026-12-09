# Pneumonia Detection from Chest X-ray Images Using Deep Learning and Grad-CAM

## Abstract

This project implements an educational binary classifier for low-resolution chest X-ray images in PneumoniaMNIST. A compact convolutional neural network is trained using the official dataset partitions, evaluated on the held-out test partition, and exposed through a Streamlit interface. Grad-CAM visualizes gradient-weighted evidence from the final convolutional block. Numerical findings in `results/metrics.json` and this report's results section are populated only by an actual run; no performance value is assumed in advance.

## Introduction

Chest radiography is commonly used in the assessment of respiratory disease. Image classification provides a useful setting for learning deep-learning workflows, but an experimental classifier is not a substitute for clinical interpretation. This work focuses on a reproducible educational pipeline and transparent reporting.

## Problem statement

Given a grayscale chest X-ray from the provided dataset, classify it as Normal or Pneumonia while preserving official train, validation and test separation and providing a visualization of image regions influencing the model output.

## Objectives

- Load MedMNIST official splits without mixing partitions.
- Train a lightweight CNN with training-only augmentation and validation-based checkpoint selection.
- Report independent test metrics and visual diagnostics.
- Demonstrate inference and gradient-based Grad-CAM in a local dashboard.

## Methodology

Images are converted to grayscale, represented at 28×28 and scaled to [0, 1]. Random horizontal reflection and quarter-turn rotation are applied to training samples only. Class weights are calculated from training labels and supplied to cross-entropy. Adam uses learning rate 0.001; batches contain 64 samples; random seeds are fixed to 42. The checkpoint with the lowest validation loss is saved, with early stopping after three unimproved epochs and a ten-epoch maximum.

## Dataset description

PneumoniaMNIST is a MedMNIST binary image dataset based on pediatric chest X-rays. Its official split sizes are 4,708 training, 524 validation, and 624 test images. The source imagery is downsampled to 28×28 grayscale. The test split remains untouched by training and model selection.

## CNN architecture

The network accepts one image channel. Three sequential blocks each contain a 3×3 convolution, batch normalization, ReLU and 2×2 max pooling; channel widths are 32, 64 and 128. Adaptive average pooling reduces spatial dimensions, followed by flattening, dropout and a linear two-class head. Grad-CAM hooks the final convolutional block and combines activations with gradients of the selected class score.

## Implementation

Python and PyTorch implement training and inference; MedMNIST downloads the data; scikit-learn computes test statistics; Matplotlib and Seaborn create figures; Streamlit supplies the interface. `train.py --smoke-test` executes a short train/validation pass before a full run. The trained checkpoint is loaded once per Streamlit session cache. Input uploads are decoded as grayscale and passed through the same scaling and sizing function used for dataset images.

## Results and discussion

The fixed-seed, five-epoch CPU run selected the checkpoint with validation loss 0.1189 and validation accuracy 0.9466. On the untouched 624-image test partition, accuracy was 0.8926, precision 0.8800, recall/sensitivity 0.9590, specificity 0.7821, F1 0.9178, and ROC-AUC 0.9605. The confusion matrix was `[[183, 51], [16, 374]]` with Normal as the first class and Pneumonia as the second. The report shows Normal precision 0.9196, recall 0.7821, F1 0.8453 (234 images), and Pneumonia precision 0.8800, recall 0.9590, F1 0.9178 (390 images). Results and figures are saved to `results/`. This single dataset split and training run does not establish clinical performance; sensitivity for Pneumonia is higher than specificity, so Normal false positives are a notable error mode.

## Conclusion

The project provides a compact, reproducible demonstration of medical-image classification and explainability. Any model performance is limited to the dataset and experimental setup and should not be used in patient care.

## Future scope

Potential extensions include external-hospital validation, higher-resolution inputs, systematic subgroup analysis, uncertainty and calibration evaluation, stronger data governance, and prospective clinical review. Each would require suitable data and expert oversight.

## References

1. Yang, J. et al. “MedMNIST v2—A large-scale lightweight benchmark for 2D and 3D biomedical image classification.” *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
2. Selvaraju, R. R. et al. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.” *Proceedings of ICCV* (2017). https://doi.org/10.1109/ICCV.2017.74
