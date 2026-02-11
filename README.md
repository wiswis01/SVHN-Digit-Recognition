# SVHN Digit Recognition -- Deep Learning for Street View House Numbers

A comparative study of **ANN vs CNN architectures** for real-world digit classification on the SVHN dataset. This project implements 4 progressively complex models -- from a basic neural network (69% accuracy) to an advanced CNN with regularization (91% accuracy) -- demonstrating the impact of convolutional layers, dropout, and batch normalization on image recognition tasks.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00)
![Keras](https://img.shields.io/badge/Keras-Sequential-D00000)
![Dataset](https://img.shields.io/badge/Dataset-60K%20images-blue)
![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-91.37%25-brightgreen)

---

## Table of Contents

- [About the Dataset](#about-the-dataset)
- [Project Overview](#project-overview)
- [Results Summary](#results-summary)
- [Model Architectures](#model-architectures)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Per-Class Performance](#per-class-performance)
- [Key Findings](#key-findings)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [License](#license)

---

## About the Dataset

**SVHN (Street View House Numbers)** is a real-world image dataset collected by Google from house numbers visible in Street View imagery. It is used to improve map quality by automating address number recognition.

| Property | Value |
|----------|-------|
| Training images | 42,000 |
| Test images | 18,000 |
| Total | **60,000 images** |
| Image size | 32 x 32 pixels |
| Color channels | Grayscale (1 channel) |
| Classes | 10 (digits 0-9) |
| Format | HDF5 (.h5) |
| Source | Google Street View |

Unlike MNIST (clean handwritten digits), SVHN contains **real-world noise**: varying lighting, angles, fonts, backgrounds, and partial digit occlusion from actual street photos.

---

## Project Overview

This project answers a core deep learning question: **How much do convolutional layers matter for image classification?**

We train 4 models of increasing complexity on the same dataset and compare their performance:

| # | Model | Architecture | Test Accuracy |
|---|-------|-------------|---------------|
| 1 | Basic ANN | 2 hidden layers | 69.27% |
| 2 | Enhanced ANN | 5 hidden layers + Dropout + BatchNorm | 76.02% |
| 3 | Basic CNN | 2 Conv2D + MaxPool + Dense | 85.49% |
| 4 | **Advanced CNN** | **4 Conv2D + 2 MaxPool + BatchNorm + Dropout** | **91.37%** |

---

## Results Summary

```
Accuracy Progression
=====================

Model 1 (ANN)          ████████████████████░░░░░░░░░░  69.27%
Model 2 (ANN+Reg)      ███████████████████████░░░░░░░  76.02%
Model 3 (CNN)           ██████████████████████████░░░░  85.49%
Model 4 (CNN+Reg)       ████████████████████████████░░  91.37%
```

**Key Takeaway:** Switching from ANN to CNN improved accuracy by **+16.2%**. Adding regularization (BatchNorm + Dropout) pushed the CNN from 85% to **91%**.

---

## Model Architectures

### Model 1: Basic ANN

A simple fully-connected network that treats each pixel as an independent feature.

```
Input (1024) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(10, Softmax)
```

| Parameter | Value |
|-----------|-------|
| Input shape | 1,024 (flattened 32x32) |
| Trainable params | ~50,000 |
| Optimizer | Adam (lr=0.001) |
| Epochs | 20 |
| Batch size | 128 |
| **Test accuracy** | **69.27%** |
| Test loss | 1.0237 |

**Observation:** Underfitting -- the model lacks capacity to learn spatial patterns in digit images.

---

### Model 2: Enhanced ANN with Regularization

A deeper network with dropout and batch normalization to improve generalization.

```
Input (1024)
  -> Dense(256, ReLU)
  -> Dense(128, ReLU)
  -> Dropout(0.2)
  -> Dense(64, ReLU)
  -> Dense(64, ReLU)
  -> Dense(32, ReLU)
  -> BatchNormalization
  -> Dense(10, Softmax)
```

| Parameter | Value |
|-----------|-------|
| Trainable params | ~310,000 |
| Optimizer | Adam (lr=0.0005) |
| Epochs | 30 |
| Batch size | 128 |
| **Test accuracy** | **76.02%** |
| Test loss | 0.7702 |

**Improvement:** +6.75% over Model 1. Regularization helped, but ANNs fundamentally cannot capture spatial relationships.

---

### Model 3: Basic CNN

Introduces convolutional layers that learn spatial features (edges, corners, shapes).

```
Input (32, 32, 1)
  -> Conv2D(16, 3x3, same) -> LeakyReLU(0.1)
  -> Conv2D(32, 3x3, same) -> LeakyReLU(0.1)
  -> MaxPooling2D(2x2)
  -> Flatten
  -> Dense(32, LeakyReLU)
  -> Dense(10, Softmax)
```

| Parameter | Value |
|-----------|-------|
| Input shape | (32, 32, 1) |
| Optimizer | Adam (lr=0.001) |
| Epochs | 20 |
| Batch size | 32 |
| Training accuracy | 97.26% |
| **Test accuracy** | **85.49%** |
| Test loss | 0.9668 |

**Observation:** Significant overfitting (97% train vs 85% test), but still a +9.5% jump over the best ANN.

---

### Model 4: Advanced CNN with Regularization (Best Model)

A deeper CNN with progressive filter increase, batch normalization, and aggressive dropout.

```
Input (32, 32, 1)
  -> Conv2D(16, 3x3, same)  -> LeakyReLU(0.1)
  -> Conv2D(32, 3x3, same)  -> LeakyReLU(0.1)
  -> MaxPooling2D(2x2)
  -> BatchNormalization

  -> Conv2D(32, 3x3, same)  -> LeakyReLU(0.1)
  -> Conv2D(64, 3x3, same)  -> LeakyReLU(0.1)
  -> MaxPooling2D(2x2)
  -> BatchNormalization

  -> Flatten
  -> Dense(32, LeakyReLU)
  -> Dropout(0.5)
  -> Dense(10, Softmax)
```

| Parameter | Value |
|-----------|-------|
| Convolutional blocks | 2 (4 Conv2D layers total) |
| Filter progression | 16 -> 32 -> 32 -> 64 |
| Optimizer | Adam (lr=0.001) |
| Epochs | 30 |
| Batch size | 32 |
| Training accuracy | 95.40% |
| **Validation accuracy** | **91.37%** |
| Best epoch | 26 (91.57%) |

**Why it works:**
- Progressive filter increase (16->64) builds hierarchical features: edges -> shapes -> digit patterns
- BatchNormalization after each pooling block stabilizes gradients
- 50% Dropout in the classifier prevents over-reliance on any single feature
- LeakyReLU avoids dead neurons that standard ReLU can produce

---

## Preprocessing Pipeline

```
Raw images (32x32, uint8, 0-255)
  │
  ├─ For ANN models:
  │   └─ Flatten to 1D: (32,32) -> (1024,)
  │
  ├─ For CNN models:
  │   └─ Reshape to 4D: (32,32) -> (32, 32, 1)
  │
  ├─ Normalize: pixel / 255.0 -> [0, 1] float32
  │
  └─ Labels: One-hot encode (e.g., 3 -> [0,0,0,1,0,0,0,0,0,0])
```

| Step | Before | After |
|------|--------|-------|
| Pixel range | 0-255 (uint8) | 0.0-1.0 (float32) |
| ANN shape | (42000, 32, 32) | (42000, 1024) |
| CNN shape | (42000, 32, 32) | (42000, 32, 32, 1) |
| Labels | Integer [0-9] | One-hot vector (10-dim) |

---

## Exploratory Data Analysis

- **Class distribution:** Balanced across all 10 digits (0-9)
- **Image samples:** First 10 training images visualized in grayscale
- **Pixel statistics:** Full 0-255 range before normalization
- **Dataset characteristics:** Natural variations in font, rotation, lighting, and background typical of real-world street imagery

---

## Per-Class Performance

Classification report for the Enhanced ANN (Model 2):

| Digit | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| 0 | 0.77 | 0.79 | 0.78 | 1,814 |
| 1 | 0.73 | 0.81 | 0.77 | 1,828 |
| 2 | 0.80 | 0.78 | 0.79 | 1,812 |
| 3 | 0.74 | 0.76 | 0.75 | 1,818 |
| 4 | 0.78 | 0.76 | 0.77 | 1,806 |
| 5 | 0.75 | 0.75 | 0.75 | 1,782 |
| 6 | 0.85 | 0.87 | 0.86 | 1,800 |
| 7 | 0.79 | 0.82 | 0.81 | 1,820 |
| 8 | 0.68 | 0.65 | 0.66 | 1,810 |
| 9 | 0.75 | 0.72 | 0.73 | 1,819 |
| **Weighted Avg** | **0.76** | **0.76** | **0.76** | **18,000** |

**Hardest digit:** 8 (F1=0.66) -- often confused with 0 and 6 due to similar curves.
**Easiest digit:** 6 (F1=0.86) -- distinctive shape with few look-alikes.

---

## Key Findings

1. **CNNs dramatically outperform ANNs for image classification** (+16-22% accuracy) because convolutional layers capture spatial relationships that fully-connected layers treat as independent features.

2. **Regularization is critical.** Dropout (0.5) and BatchNormalization reduced the train-test accuracy gap from 12% (Model 3) to 4% (Model 4).

3. **LeakyReLU > ReLU** for this task. The 0.1 negative slope prevents "dead neurons" that can stall training with standard ReLU.

4. **Progressive filter increase** (16 -> 32 -> 64) allows the network to build hierarchical features: low-level edges in early layers, high-level digit shapes in later layers.

5. **Real-world data is harder than MNIST.** SVHN's street-level noise, varying fonts, and lighting conditions make it a more realistic benchmark for OCR systems.

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| TensorFlow 2.x / Keras | Model building and training |
| NumPy | Array operations and preprocessing |
| Pandas | Data manipulation |
| h5py | Loading HDF5 dataset (.h5) |
| Matplotlib | Training curves and image visualization |
| Seaborn | Confusion matrix heatmaps |
| scikit-learn | Classification reports and metrics |

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/wiswis01/SVHN-Digit-Recognition.git
cd SVHN-Digit-Recognition

# Install dependencies
pip install tensorflow numpy pandas h5py matplotlib seaborn scikit-learn

# Or using requirements.txt
pip install -r requirements.txt
```

### Run the Notebook

```bash
jupyter notebook High_Code_SVHN_Digit_Recognition_Final.ipynb
```

### Reproducibility

All random seeds are fixed for reproducible results:

```python
import numpy as np, random, tensorflow as tf
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)
```

---

## Project Structure

```
SVHN-Digit-Recognition/
├── High_Code_SVHN_Digit_Recognition_Final.ipynb  # Full implementation (4 models)
├── Low_Code_SVHN_Digit_Recognition.ipynb          # Template version for exercises
├── SVHN_single_grey1.h5                           # Dataset (32x32 grayscale)
├── README.md
└── requirements.txt
```

| File | Description |
|------|-------------|
| `High_Code_*` | Complete notebook: EDA, preprocessing, 4 models, evaluation |
| `Low_Code_*` | Skeleton notebook with fill-in-the-blank sections for learning |

---

## License

This project is licensed under the MIT License.

---

**Built by [Wissal Akkaoui](https://github.com/wiswis01)**
