# CNN Fundamentals on CIFAR-10

**한국어** · [English](README_EN.md)

## Overview

CNN을 직접 구현해 보고, 같은 이미지를 입력했을 때 필터에 따라 Feature Map이 어떻게 달라지는지 확인하고 싶어 이 실습을 진행했다.

실습은 두 단계로 나눴다. [첫 번째 노트북](notebooks/01_convolution_mechanics.ipynb)에서는 CIFAR-10 이미지에 Convolution과 Pooling을 적용하고 직접 계산한 값과 PyTorch의 출력을 비교했다. [두 번째 노트북](notebooks/02_cnn_training.ipynb)에서는 간단한 CNN을 구현해 CIFAR-10 이미지를 분류하도록 학습시킨 뒤, 첫 번째 층의 Feature Map을 필터별로 시각화했다.

이 과정에서 필터 하나가 RGB 세 채널의 정보를 합쳐 하나의 Feature Map을 만드는 원리를 이해했다. 또 같은 이미지를 입력해도 필터에 따라 물체의 윤곽이 두드러지거나 넓은 영역에서 강한 반응이 나타나는 것을 확인했다.

## 1. Convolution & Pooling

### Convolution

CIFAR-10의 32 × 32 이미지를 [RGB 채널별로 분리한 뒤](results/figures/rgb_channels.png), 첫 번째 Feature Map의 왼쪽 위 값을 직접 계산했다. 3 × 3 필터는 각 채널에서 9개씩, 총 27개의 입력값을 사용한다. 각 입력값에 해당하는 가중치를 곱해 모두 더하고 bias를 더한 결과가 `nn.Conv2d`의 출력과 일치했다.

```python
conv = nn.Conv2d(3, 8, kernel_size=3)
output = conv(images)

input_patch = images[0, :, :3, :3]
manual_output = (input_patch * conv.weight[0]).sum() + conv.bias[0]
torch.testing.assert_close(manual_output, output[0, 0, 0, 0])
```

Padding 없이 stride를 1로 설정하면 필터 하나당 30 × 30 크기의 Feature Map이 만들어진다. 아래는 배 사진에 무작위로 초기화한 필터 8개를 적용한 결과 중 4개다.

![학습 전 필터 4개가 같은 배 사진에서 만든 Feature Map](results/figures/random_feature_maps.png?v=2)

필터의 가중치와 출력의 관계를 살펴보기 위해 수직 경계를 검출하는 필터도 직접 만들었다. Red 채널에서 3 × 3 영역을 잡고 왼쪽 열의 합에서 오른쪽 열의 합을 뺐다. 좌우의 밝기 차이가 큰 부분에서 출력의 절댓값이 커졌다.

[필터 계산 예시](results/figures/hero.png) · [Edge Detection 결과](results/figures/edge_detection.png)

### Pooling

같은 Feature Map에 2 × 2 크기의 Max Pooling과 Average Pooling을 각각 적용했다. Max Pooling은 네 값 중 가장 큰 값을 남기고, Average Pooling은 네 값의 평균을 구한다.

![원본 Feature Map과 Max Pooling, Average Pooling 결과](results/figures/pooling_comparison.png?v=2)

두 연산 모두 stride를 2로 설정해 Feature Map의 크기가 30 × 30에서 15 × 15로 줄었다. 각 채널에 독립적으로 적용하므로 채널 수는 8개로 유지됐다.

## 2. CNN Implementation

PyTorch로 Convolution, ReLU, Max Pooling을 두 번 반복하는 `BasicCNN`을 구현했다. 각 Convolution에 padding을 1로 설정해 가로와 세로가 Pooling을 거칠 때만 절반으로 줄어들도록 했다. 마지막에는 32 × 8 × 8 크기의 출력을 길이 2,048의 벡터로 펼쳐 10개 클래스의 점수를 구했다.

| Layer | 이미지 한 장의 출력 크기 | 파라미터 수 |
| --- | ---: | ---: |
| Conv1 + ReLU | 16 × 32 × 32 | 448 |
| Max Pooling | 16 × 16 × 16 | 0 |
| Conv2 + ReLU | 32 × 16 × 16 | 4,640 |
| Max Pooling | 32 × 8 × 8 | 0 |
| Flatten + Linear | 10 | 20,490 |

첫 번째 Convolution의 출력값은 16,384개지만 학습하는 파라미터는 448개다. 필터를 한 칸씩 이동할 때마다 같은 가중치를 사용하기 때문이다. 전체 파라미터 25,578개 중 약 80%는 마지막 Linear layer에 쓰였다.

## 3. Results

### Image Classification

CIFAR-10의 학습 이미지 50,000장 중 45,000장은 학습에, 5,000장은 검증에 사용했다. RGB 값을 [−1, 1] 범위로 변환하고 별도의 Data Augmentation은 적용하지 않았다. Loss는 Cross-Entropy를 사용했고, batch size는 128, learning rate는 0.01로 설정해 SGD로 20 epoch 동안 학습했다.

![20 epoch 동안의 학습 정확도와 검증 정확도](results/figures/training_accuracy.png?v=2)

검증 정확도는 19번째 epoch에서 59.28%로 가장 높았다. 테스트에는 마지막 20번째 epoch의 모델을 사용했다. 테스트 이미지 10,000장 중 5,919장을 올바르게 분류해 **Test Accuracy는 59.19%**, Test Loss는 1.1538이었다.

[Loss 그래프](results/figures/training_loss.png) · [Epoch별 학습 기록](results/training_history.csv) · [오분류 사례](results/figures/misclassified_examples.png)

### Feature Map Visualization

학습한 모델에 고양이 사진을 입력하고 첫 번째 Convolution과 ReLU를 거친 직후의 Feature Map 16개 중 8개를 시각화했다.

![학습한 CNN의 첫 번째 층에서 고양이 사진으로 얻은 Feature Map 8개](results/figures/learned_feature_maps.png?v=2)

2번에서는 고양이의 윤곽이 가느다란 선으로 나타났고, 5번에서는 사진 오른쪽 아래의 넓은 영역이 두드러졌다. 각 그림의 밝기 범위는 따로 설정했기 때문에 필터별로 이미지의 어느 부분에 반응했는지를 중심으로 비교했다.

## Run

저장소 최상위 폴더에서 아래 명령을 실행한다.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

두 노트북은 각각 독립적으로 실행할 수 있다. 처음 실행하면 CIFAR-10을 `data/`에 내려받는다. 다시 실행하면 `results/`의 해당 그림과 학습 기록을 덮어쓴다.
