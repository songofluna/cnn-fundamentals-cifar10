# CNN Fundamentals on CIFAR-10

<p align="center">
  <a href="README.md">한국어</a> |
  <b>English</b>
</p>

<p align="center">
  <img src="results/figures/hero.png" width="900">
</p>

<p align="center">
  <b>PyTorch · CIFAR-10 · Convolution · Pooling · Feature Maps · CNN Training</b>
</p>

## Overview

This project explores the fundamental mechanics of Convolutional Neural Networks (CNNs) and connects them to an end-to-end image classification task on CIFAR-10.

Rather than treating a CNN as a black-box model, the project first inspects how image tensors, multi-channel convolution, padding, stride, pooling, and handcrafted filters work in practice. It then implements and trains a small CNN from scratch using PyTorch and examines its training behavior, learned feature maps, and failure cases.

The project is organized into two Jupyter notebooks.

```text
cnn-fundamentals-cifar10/
├── README.md
├── README_EN.md
├── notebooks/
│   ├── 01_convolution_mechanics.ipynb
│   └── 02_cnn_training.ipynb
└── results/
    └── figures/
```

---

## 01. Convolution Mechanics

The first notebook focuses on understanding convolution before training a full CNN.

### CIFAR-10 and RGB Channels

A CIFAR-10 image has shape `(3, 32, 32)`. PyTorch represents images in `(C, H, W)` order, while a batch follows `(N, C, H, W)`.

<p align="center">
  <img src="results/figures/rgb_channels.png" width="850">
</p>

The RGB image is separated into its three channels to verify that each channel is a `32 × 32` matrix.

### Multi-Channel Convolution

The first convolution experiment uses:

```python
nn.Conv2d(
    in_channels=3,
    out_channels=8,
    kernel_size=3,
    stride=1,
    padding=0
)
```

For an input batch with shape `(8, 3, 32, 32)`, the output shape is `(8, 8, 30, 30)`.

The convolution weight tensor has shape `(8, 3, 3, 3)`. Each output channel is produced by a filter containing one `3 × 3` kernel for each RGB input channel. The channel-wise convolution responses are summed to produce a single output feature map.

One output pixel was also computed manually and compared with the corresponding PyTorch `Conv2d` result.

### Randomly Initialized Feature Maps

Feature maps produced by randomly initialized convolution filters were visualized before training.

<p align="center">
  <img src="results/figures/random_feature_maps.png" width="850">
</p>

Because the filters have not yet been optimized for classification, these activations are not assigned any specific semantic interpretation.

### Max Pooling vs Average Pooling

Max Pooling and Average Pooling were applied to the same feature map to compare their spatial downsampling behavior.

<p align="center">
  <img src="results/figures/pooling_comparison.png" width="780">
</p>

Max Pooling preserves the strongest activation within a local window, whereas Average Pooling summarizes the window using its mean value.

### Handcrafted Edge Filter

A manually defined convolution kernel was used to examine a vertical edge response.

```text
[ 1  0 -1 ]
[ 1  0 -1 ]
[ 1  0 -1 ]
```

<p align="center">
  <img src="results/figures/edge_detection.png" width="650">
</p>

This experiment provides an intuitive example of how a convolution filter can respond selectively to a local image pattern.

---

## 02. Basic CNN Training

The second notebook builds and trains a small CNN for CIFAR-10 classification.

### Dataset Split

| Split | Samples |
|---|---:|
| Train | 45,000 |
| Dev | 5,000 |
| Test | 10,000 |

Images are converted to tensors and normalized using mean `0.5` and standard deviation `0.5` for each RGB channel.

### Architecture

```mermaid
flowchart LR
    A["Input<br/>3 × 32 × 32"]
    B["Conv2d<br/>3 → 16, 3×3, p=1"]
    C["ReLU"]
    D["MaxPool<br/>2×2"]
    E["Conv2d<br/>16 → 32, 3×3, p=1"]
    F["ReLU"]
    G["MaxPool<br/>2×2"]
    H["Flatten<br/>2048"]
    I["Linear<br/>2048 → 10"]

    A --> B --> C --> D --> E --> F --> G --> H --> I
```

The model is implemented as follows.

```python
class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.fc = nn.Linear(2048, 10)

    def forward(self, x):
        z1 = self.conv1(x)
        a1 = self.relu(z1)
        p1 = self.pool(a1)

        z2 = self.conv2(p1)
        a2 = self.relu(z2)
        p2 = self.pool(a2)

        flattened = torch.flatten(p2, start_dim=1)
        logits = self.fc(flattened)

        return logits
```

### Shape Trace

| Stage | Output Shape |
|---|---|
| Input | `3 × 32 × 32` |
| Conv1 | `16 × 32 × 32` |
| MaxPool1 | `16 × 16 × 16` |
| Conv2 | `32 × 16 × 16` |
| MaxPool2 | `32 × 8 × 8` |
| Flatten | `2048` |
| Linear | `10` |

### Parameter Count

| Layer | Parameters |
|---|---:|
| Conv1 | 448 |
| Conv2 | 4,640 |
| Linear | 20,490 |
| **Total** | **25,578** |

### Training Setup

```text
Loss          : CrossEntropyLoss
Optimizer     : SGD
Learning rate : 0.01
Epochs        : 20
Batch size    : 128
Random seed   : 42
```

No explicit Softmax layer is added to the model because `CrossEntropyLoss` expects raw logits.

---

## Training Curves

### Loss

<p align="center">
  <img src="results/figures/training_loss.png" width="650">
</p>

### Accuracy

<p align="center">
  <img src="results/figures/training_accuracy.png" width="650">
</p>

Across 20 epochs, both training and development loss generally decrease while accuracy improves. Small fluctuations appear in later epochs, but there is no severe divergence between training and development performance.

---

## Final Results

| Metric | Result |
|---|---:|
| Final Train Accuracy | **61.55%** |
| Final Dev Accuracy | **58.44%** |
| Best Dev Accuracy | **59.28%** |
| Best Dev Epoch | **19** |
| Test Accuracy | **59.19%** |
| Test Loss | **1.1538** |
| Trainable Parameters | **25,578** |

Checkpointing was not used in this project, so the final model state after epoch 20 was used for test evaluation.

---

## Learned Feature Maps

After training, activations from the first convolutional layer were visualized again.

<p align="center">
  <img src="results/figures/learned_feature_maps.png" width="900">
</p>

The first convolutional layer contains 16 filters, producing 16 feature maps for each input image. The figure above shows eight of them.

Different filters produce different spatial responses to the same image. First-layer filters may respond to low-level patterns such as edges, color contrast, and local texture, but the individual filters are not assigned overly specific semantic labels.

---

## Misclassified Examples

To go beyond a single test accuracy value, several misclassified test samples were inspected.

<p align="center">
  <img src="results/figures/misclassified_examples.png" width="900">
</p>

Some errors occur between visually similar categories, such as `truck → automobile`, while others appear when object shape or texture is difficult to distinguish at CIFAR-10's low resolution.

These examples are intended as a qualitative inspection of model failures and should not be interpreted as a complete class-wise error analysis.

---

## What I Learned

- How PyTorch represents image tensors using the `NCHW` convention
- How multi-channel convolution combines RGB-specific kernels into output feature maps
- How convolution output size changes with padding and stride
- How convolutional parameter sharing affects parameter count
- The difference between Max Pooling and Average Pooling
- How handcrafted kernels can generate interpretable edge responses
- How to construct a basic `Conv2d → ReLU → Pooling` CNN
- How to train a CNN using `CrossEntropyLoss`, SGD, and autograd
- How to separate train, dev, and test sets for model evaluation
- How to visualize learned activations and inspect misclassified examples

---

## Limitations

The objective of this project is to understand CNN fundamentals rather than achieve state-of-the-art CIFAR-10 performance.

Therefore, the model does not use data augmentation, Batch Normalization, learning-rate scheduling, advanced optimizers, or deeper modern CNN architectures. Best-dev checkpointing is also not used; test performance is measured using the final epoch model.

These components can be explored in later projects focused on modern CNN architectures.

---

## Run

Install the main dependencies:

```bash
pip install torch torchvision matplotlib
```

Run the notebooks in the following order:

```text
1. notebooks/01_convolution_mechanics.ipynb
2. notebooks/02_cnn_training.ipynb
```

CIFAR-10 is downloaded through `torchvision.datasets.CIFAR10`.

---

## Project Scope

This repository focuses specifically on **CNN fundamentals**.

It covers convolution, pooling, feature maps, and basic CNN training in a compact end-to-end project. More advanced architecture design and modern CNN models are intentionally left for future work.
