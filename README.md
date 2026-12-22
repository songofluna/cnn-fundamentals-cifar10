# CNN Fundamentals on CIFAR-10

**한국어** · [English](README_EN.md)

## 1. Feature Maps

아래 네 장은 모두 CIFAR-10에 있는 배 사진 한 장에서 나왔다. 사진은 그대로 두고 필터만 바꿨다.

![배 사진 한 장에 무작위로 초기화한 필터를 적용한 결과 중 네 장](results/figures/random_feature_maps.png?v=2)

첫 번째 그림에서 하얗게 보이던 배의 왼쪽 윗부분이 네 번째 그림에서는 거의 검게 보인다. 세 번째 그림에서는 배와 물이 맞닿은 경계가 꽤 선명하다. 그런데 여기까지는 모델을 한 번도 학습시키지 않았다.

CNN을 공부하면서 이미지가 Convolution과 Pooling을 거칠 때 실제로 어떤 값이 남는지 궁금했다. 그래서 [첫 번째 노트북](notebooks/01_convolution_mechanics.ipynb)에서는 Feature Map 한 칸을 직접 계산해 보고, [두 번째 노트북](notebooks/02_cnn_training.ipynb)에서는 간단한 CNN을 학습시킨 뒤 첫 번째 층의 출력을 꺼내 보았다.

## 2. Convolution

CIFAR-10 이미지 한 장은 가로세로 32픽셀이다. RGB 채널을 하나씩 꺼내 보면 같은 크기의 그림이 세 장 나온다. 아래는 training set의 첫 번째 사진이다. 오른쪽 세 그림에서는 각 채널의 픽셀 값이 클수록 노란색에 가깝게 표시했다.

![개구리 원본 사진과 Red, Green, Blue 채널별 픽셀 값](results/figures/rgb_channels.png?v=2)

이런 RGB 이미지에 3 × 3 필터를 8개 적용하면 Feature Map이 8장 나온다. **입력 채널은 세 개인데, 필터 하나에서 어떻게 맵 한 장이 나올까?**

우선 이미지의 왼쪽 위에서 3 × 3 영역을 잘라 냈다. 한 채널에 값이 9개씩 있으니 세 채널을 합하면 총 27개다. PyTorch에서 첫 번째 필터의 가중치인 `conv.weight[0]`을 꺼내 보니 크기가 똑같이 `(3, 3, 3)`이었다.

```python
conv = nn.Conv2d(3, 8, kernel_size=3)
output = conv(images)

input_patch = images[0, :, :3, :3]
manual_output = (input_patch * conv.weight[0]).sum() + conv.bias[0]
torch.testing.assert_close(manual_output, output[0, 0, 0, 0])
```

같은 자리에 있는 값끼리 곱하고, 27개를 모두 더한 뒤 bias를 한 번 더했다. 노트북에 저장된 실행에서는 직접 계산한 값과 PyTorch의 출력이 소수점 넷째 자리까지 `0.0743`으로 같았다. 이때는 이미지를 무작위로 섞고 필터도 무작위로 초기화했으므로 다시 실행하면 숫자는 달라진다.

필터를 오른쪽으로 한 칸 옮기면 바로 옆 칸이 채워진다. 32칸 안에서 폭이 3인 필터를 놓을 수 있는 자리는 30곳이다. 세로도 마찬가지이므로 필터 하나로 30 × 30 크기의 맵 한 장을 얻는다. 이 과정을 필터 8개에 대해 반복한 결과 중 앞의 네 장이 처음에 본 배 사진이다.

## 3. Edge Detection

그러면 어떤 필터를 쓰면 경계가 뚜렷하게 보일까? 이번에는 개구리 사진의 Red 채널만 꺼내서 필터의 왼쪽 열을 1, 가운데 열을 0, 오른쪽 열을 −1로 채웠다.

![개구리 사진의 3 × 3 영역과 수직 경계 필터, 각 위치의 곱](results/figures/hero.png?v=2)

그림은 필터가 가장 강하게 반응한 위치의 픽셀 값이다. 왼쪽 열의 합은 206 + 173 + 160 = 539, 오른쪽 열의 합은 71 + 33 + 53 = 157이다. 가운데 열은 0을 곱하므로 계산에서 빠진다. `ToTensor()`가 픽셀 값을 255로 나눴으니 이 위치의 출력은 (539 − 157) / 255 ≈ 1.4980이다.

![Red 채널과 수직 경계 필터의 출력](results/figures/edge_detection.png?v=2)

양쪽 열의 합이 비슷한 곳에서는 출력이 0에 가깝다. 반대로 왼쪽에서 오른쪽으로 가면서 밝기가 급격히 달라지는 곳에서는 절댓값이 커진다. 경계가 밝게 보이기도 하고 어둡게 보이기도 하는 이유는 어느 쪽이 더 밝은지에 따라 부호가 달라지기 때문이다.

## 4. Pooling

다시 맨 처음 배 사진의 첫 번째 Feature Map으로 돌아가 보자. 2 × 2 영역에 들어 있는 값 네 개를 하나로 줄인다면 어떤 값을 남기는 게 좋을까?

예를 들어 네 값이 0, 0, 0, 4라면 Max Pooling의 결과는 4이고 Average Pooling의 결과는 1이다. 한 곳에서만 크게 반응한 경우 두 연산의 차이가 잘 드러난다. 다만 4가 네 칸 중 어디에 있었는지는 두 결과 모두에서 알 수 없다.

![같은 Feature Map에 Max Pooling과 Average Pooling을 적용한 결과](results/figures/pooling_comparison.png?v=2)

세 그림을 같은 크기로 그렸지만 왼쪽은 30 × 30이고, 오른쪽 두 장은 15 × 15다. 두 칸씩 이동하면서 각 맵을 따로 처리했으므로 채널 수는 그대로 8개다.

## 5. BasicCNN

이번에는 필터가 어떤 값으로 채워질지를 학습에 맡겼다. Convolution, ReLU, Max Pooling을 한 묶음으로 두 번 반복하고, 마지막에 Linear layer를 붙여 10개 class의 점수를 구했다.

앞에서 32 × 32 이미지에 3 × 3 필터를 적용했을 때는 결과가 30 × 30으로 줄었다. 이번에는 가장자리에 0을 한 줄씩 덧대서 Convolution을 거쳐도 크기가 유지되도록 했다. 따라서 가로와 세로는 Pooling을 지날 때만 절반이 된다.

| Layer | 이미지 한 장의 출력 크기 | 파라미터 수 |
| --- | ---: | ---: |
| Conv1 + ReLU | 16 × 32 × 32 | 448 |
| Max Pooling | 16 × 16 × 16 | 0 |
| Conv2 + ReLU | 32 × 16 × 16 | 4,640 |
| Max Pooling | 32 × 8 × 8 | 0 |
| Flatten + Linear | 10 | 20,490 |

첫 번째 층에서만 16 × 32 × 32 = 16,384개의 값이 나오는데, 학습할 파라미터는 448개다. 앞에서 한 칸씩 옮겨 가며 계산할 때 **어느 위치에서든 같은 필터를 사용했기 때문**이다. 전체 파라미터 25,578개 중 약 80%가 마지막 Linear layer에 몰려 있다. 이 층에서는 입력 2,048개와 출력 10개가 각각 별도의 가중치로 연결된다.

## 6. Training

CIFAR-10의 training set 50,000장을 학습용 45,000장과 검증용 5,000장으로 나눴다. RGB 값을 [−1, 1] 범위로 바꾸고 별도의 Data Augmentation은 적용하지 않았다. Batch size는 128, learning rate는 0.01로 두고 20 epoch 동안 SGD로 학습했다. Loss는 Cross-Entropy를 사용했다.

![20 epochs 동안의 train accuracy와 dev accuracy](results/figures/training_accuracy.png?v=2)

첫 epoch에서 32.98%였던 dev accuracy는 10번째에 53.82%, 19번째에 59.28%까지 올랐다. 마지막에는 58.44%로 조금 내려갔다. 검증 이미지 5,000장 중 맞힌 개수로 따지면 42장이 줄었다. 같은 시점에 train accuracy도 62.34%에서 61.55%로 내려갔다.

19번째 모델의 가중치는 따로 저장하지 않았다. Test set은 20번째 epoch를 마친 모델로 평가했다. 10,000장 중 5,919장을 맞혔고, **test accuracy는 59.19%**, test loss는 1.1538이었다.

[Loss 그래프](results/figures/training_loss.png) · [Epoch별 학습 기록](results/training_history.csv)

## 7. Learned Feature Maps

학습을 마친 CNN에 test set의 첫 번째 이미지인 고양이 사진을 넣었다. 첫 번째 Convolution과 ReLU를 지나고 아직 Pooling을 거치지 않은 시점의 Feature Map 16장 중 8장이다.

![고양이 사진을 학습된 CNN에 넣어 얻은 첫 번째 층의 Feature Map 8장](results/figures/learned_feature_maps.png?v=2)

2번에서는 가는 선들이 눈에 띄고, 5번에서는 오른쪽 아래가 넓게 밝아진다. 각 그림의 밝기 범위는 따로 맞췄으므로 한 그림 안에서 어느 부분이 두드러지는지를 봤다.

처음 배 사진에서도 학습 없이 윤곽이 나타났다. 그러니 윤곽이 보인다는 사실만으로 학습 효과를 판단하기는 어렵다. 필터가 학습하면서 어떻게 바뀌었는지 보려면 같은 모델에 같은 사진을 넣고, 같은 층에서 학습 전후의 출력을 비교해야 한다.

마지막으로 test set을 순서대로 보면서 처음 틀린 사진 8장을 모았다.

![처음 틀린 CIFAR-10 이미지 8장의 정답과 예측](results/figures/misclassified_examples.png?v=2)

첫 번째와 일곱 번째 사진은 둘 다 비행기다. 하나는 배로, 다른 하나는 사슴으로 분류했다. 비행기를 어떤 물체로 가장 자주 착각했는지까지 알려면 맞힌 사진을 포함해 비행기 사진 전체의 예측을 집계해야 한다.

## Run

저장소 최상위 폴더에서 아래 명령을 실행한다.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

[01 · Convolution과 Pooling](notebooks/01_convolution_mechanics.ipynb)과 [02 · CNN 학습과 분류](notebooks/02_cnn_training.ipynb)는 각각 독립적으로 실행할 수 있다. 처음 실행하면 CIFAR-10을 `data/`에 내려받는다. 다시 실행하면 `results/`의 해당 그림과 학습 기록을 덮어쓴다.
