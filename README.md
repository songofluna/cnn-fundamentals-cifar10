# CNN Fundamentals on CIFAR-10
<p align="center">
  <b>한국어</b> |
  <a href="README_EN.md">English</a>
</p>
<p align="center">
  <img src="results/figures/hero.png" width="900">
</p>

<p align="center">
  <b>PyTorch · CIFAR-10 · Convolution · Pooling · Feature Maps · CNN Training</b>
</p>

## Overview

이 프로젝트는 CNN의 기본 연산을 직접 확인한 뒤, CIFAR-10에서 작은 CNN classifier를 구현하고 학습하는 것을 목표로 한다.

단순히 model을 학습하는 데서 끝내지 않고, RGB channel과 NCHW tensor 구조, multi-channel convolution, convolution parameter shape, padding과 stride, pooling, handcrafted edge filter, 학습 전후 feature map을 순서대로 확인한다. 마지막에는 학습된 BasicCNN의 test performance와 실제 misclassified example을 살펴본다.

프로젝트는 두 개의 Jupyter Notebook으로 구성되어 있다.

```text
cnn-fundamentals-cifar10/
├── README.md
├── notebooks/
│   ├── 01_convolution_mechanics.ipynb
│   └── 02_cnn_training.ipynb
└── results/
    └── figures/
```

---

## 01. Convolution Mechanics

첫 번째 notebook은 CNN을 학습하기 전에 convolution이 실제 tensor에서 어떻게 동작하는지 확인한다.

### CIFAR-10과 RGB Channel

CIFAR-10 image의 shape는 `(3, 32, 32)`이며 PyTorch에서는 `(C, H, W)` 순서를 사용한다. Batch에서는 `(N, C, H, W)` 형태가 된다.

<p align="center">
  <img src="results/figures/rgb_channels.png" width="850">
</p>

RGB image를 channel별로 분리하여 각 channel이 하나의 `32 × 32` matrix라는 것을 확인했다.

### Multi-channel Convolution

첫 convolution layer는 다음과 같이 설정했다.

```python
nn.Conv2d(
    in_channels=3,
    out_channels=8,
    kernel_size=3,
    stride=1,
    padding=0
)
```

Input batch가 `(8, 3, 32, 32)`일 때 output은 `(8, 8, 30, 30)`이 된다.

Filter weight shape은 `(8, 3, 3, 3)`이다. 하나의 output channel을 만드는 filter는 RGB 각각에 대응하는 세 개의 `3 × 3` kernel을 가지며, 세 channel의 convolution 결과를 합쳐 하나의 output feature map을 만든다.

한 output pixel에 대해 convolution을 직접 계산하고 PyTorch `Conv2d`의 출력과 일치하는 것도 확인했다.

### Randomly Initialized Feature Maps

학습 전 random initialization 상태의 convolution filter가 생성한 feature map을 시각화했다.

<p align="center">
  <img src="results/figures/random_feature_maps.png" width="850">
</p>

이 단계의 filter는 아직 classification objective를 학습하지 않았기 때문에 각 feature map에 구체적인 semantic meaning을 부여하지 않는다.

### Max Pooling vs Average Pooling

동일한 feature map에 Max Pooling과 Average Pooling을 적용하여 spatial downsampling 결과를 비교했다.

<p align="center">
  <img src="results/figures/pooling_comparison.png" width="780">
</p>

Max Pooling은 local window의 가장 큰 activation을 보존하고, Average Pooling은 window 전체를 평균내어 보다 smooth한 representation을 만든다.

### Handcrafted Edge Filter

학습된 filter뿐 아니라 직접 정의한 convolution kernel도 확인했다.

사용한 vertical edge filter는 다음과 같다.

```text
[ 1  0 -1 ]
[ 1  0 -1 ]
[ 1  0 -1 ]
```

<p align="center">
  <img src="results/figures/edge_detection.png" width="650">
</p>

이를 통해 convolution filter가 local pattern에 특정한 response를 생성하는 과정을 직접 확인했다.

---

## 02. Basic CNN Training

두 번째 notebook에서는 CIFAR-10 classification을 위한 작은 CNN을 직접 구현하고 학습한다.

### Dataset Split

| Split | Samples |
|---|---:|
| Train | 45,000 |
| Dev | 5,000 |
| Test | 10,000 |

Image는 `ToTensor()` 이후 각 RGB channel에 대해 mean `0.5`, standard deviation `0.5`로 normalization하였다.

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

Model implementation:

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
Loss       : CrossEntropyLoss
Optimizer  : SGD
Learning rate : 0.01
Epochs     : 20
Batch size : 128
Random seed: 42
```

Softmax는 model의 마지막 layer에 따로 적용하지 않았다. `CrossEntropyLoss`가 raw logits를 입력으로 받기 때문이다.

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

20 epoch 동안 train/dev loss는 전반적으로 감소했고 accuracy는 증가했다. 마지막 몇 epoch에서는 작은 fluctuation이 존재하지만 심한 train-dev divergence는 관찰되지 않았다.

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

이 프로젝트에서는 checkpointing을 적용하지 않았기 때문에 test evaluation에는 20 epoch가 끝난 마지막 model state를 사용했다.

---

## Learned Feature Maps

학습이 끝난 뒤 첫 번째 convolution layer의 activation을 다시 시각화했다.

<p align="center">
  <img src="results/figures/learned_feature_maps.png" width="900">
</p>

`conv1`은 16개의 filter를 가지므로 한 image에서 16개의 feature map이 생성된다. 위 그림은 그중 8개를 보여준다.

각 filter는 동일한 input image에 대해 서로 다른 spatial response를 생성한다. 첫 layer의 feature map은 edge, color contrast, local texture와 같은 low-level pattern에 반응할 수 있지만, 개별 filter의 의미를 과도하게 해석하지는 않았다.

---

## Misclassified Examples

최종 test accuracy만으로는 model이 어떤 image에서 실패하는지 알 수 없으므로 일부 misclassified sample도 직접 확인했다.

<p align="center">
  <img src="results/figures/misclassified_examples.png" width="900">
</p>

`truck → automobile`처럼 visually similar한 class 사이의 confusion이 나타났고, 저해상도 때문에 object shape나 texture가 불분명한 sample에서도 오분류가 발생했다.

위 사례는 전체 error distribution을 대표하는 분석이 아니라 model failure를 정성적으로 확인하기 위한 예시이다.

---

## What I Learned

- PyTorch image tensor에서 `NCHW` shape을 추적하는 방법
- RGB multi-channel convolution에서 filter shape과 output channel의 관계
- convolution output size를 padding과 stride로 계산하는 방법
- convolution parameter sharing이 parameter count에 미치는 영향
- Max Pooling과 Average Pooling의 spatial downsampling 차이
- handcrafted kernel을 이용한 edge response 확인
- `Conv2d → ReLU → Pooling` block으로 기본 CNN 구성
- `CrossEntropyLoss`, SGD, autograd를 이용한 CNN training loop 구현
- train/dev/test split을 분리한 model evaluation
- 학습 전후 feature map과 misclassified example 시각화

---

## Limitations

이 프로젝트의 목적은 CIFAR-10 최고 성능을 얻는 것이 아니라 CNN fundamentals를 구현과 실험으로 확인하는 것이다.

따라서 data augmentation, Batch Normalization, learning-rate scheduling, advanced optimizer, deeper architecture 등은 사용하지 않았다. 또한 best-dev checkpoint를 저장하지 않고 마지막 epoch의 model을 test evaluation에 사용했다.

이러한 요소들은 이후 modern CNN architecture를 다룰 때 확장할 수 있다.

---

## Run

필요한 주요 package:

```bash
pip install torch torchvision matplotlib
```

Notebook 실행 순서:

```text
1. notebooks/01_convolution_mechanics.ipynb
2. notebooks/02_cnn_training.ipynb
```

CIFAR-10은 `torchvision.datasets.CIFAR10`을 통해 다운로드한다.

---

## Project Scope

이 repository는 **CNN fundamentals**에 집중한다.

복잡한 architecture comparison이나 modern CNN design은 포함하지 않았으며, convolution / pooling / feature map / basic CNN training을 하나의 작은 end-to-end project로 정리했다.
