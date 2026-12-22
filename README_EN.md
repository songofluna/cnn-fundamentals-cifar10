# CNN Fundamentals on CIFAR-10

[한국어](README.md) · **English**

## Overview

I wanted to build a CNN and see how different filters respond to the same image by visualizing their feature maps.

I split the project into two notebooks. In the [first notebook](notebooks/01_convolution_mechanics.ipynb), I applied convolution and pooling to CIFAR-10 images and checked my own calculations against PyTorch’s outputs. In the [second notebook](notebooks/02_cnn_training.ipynb), I built and trained a small CNN to classify CIFAR-10 images, then visualized eight feature maps from its first layer.

Working through the calculations helped me understand how a single filter combines all three RGB channels into one feature map. On the same input image, some filters picked up fine outlines while others responded across wider areas.

## 1. Convolution & Pooling

### Convolution

I [split a 32 × 32 CIFAR-10 image into its RGB channels](results/figures/rgb_channels.png) and calculated the top-left entry of the first feature map. A 3 × 3 filter uses nine values from each channel, for a total of 27. I multiplied each value by its corresponding weight, summed the products and added the bias. The result matched the output of `nn.Conv2d`.

```python
conv = nn.Conv2d(3, 8, kernel_size=3)
output = conv(images)

input_patch = images[0, :, :3, :3]
manual_output = (input_patch * conv.weight[0]).sum() + conv.bias[0]
torch.testing.assert_close(manual_output, output[0, 0, 0, 0])
```

With a stride of one and no padding, each filter produces a 30 × 30 feature map. The figure shows four of the eight maps I obtained by applying randomly initialized filters to a photograph of a ship.

![Four feature maps from randomly initialized filters applied to the same ship image](results/figures/random_feature_maps.png?v=2)

To see how the weights affect the output, I also built a vertical edge filter. For each 3 × 3 patch in the red channel, I subtracted the sum of the right column from the sum of the left. The response was largest in magnitude where the intensity changed sharply from left to right.

[Example calculation](results/figures/hero.png) · [Edge detection results](results/figures/edge_detection.png)

### Pooling

I applied 2 × 2 max pooling and average pooling to the same feature map. Max pooling keeps the largest of the four values in each window. Average pooling takes their mean.

![The original feature map alongside the results of max pooling and average pooling](results/figures/pooling_comparison.png?v=2)

With a stride of two, both operations reduced the spatial dimensions from 30 × 30 to 15 × 15. The number of channels stayed at eight because pooling acts on each channel independently.

## 2. CNN Implementation

I implemented `BasicCNN` in PyTorch using two blocks of convolution, ReLU and max pooling. I used one pixel of padding in each convolution so that only the pooling layers halved the height and width. I flattened the final 32 × 8 × 8 output into a vector of 2,048 values and passed it through a linear layer to get a score for each of the ten classes.

| Layer | Output per image | Parameters |
| --- | ---: | ---: |
| Conv1 + ReLU | 16 × 32 × 32 | 448 |
| Max Pooling | 16 × 16 × 16 | 0 |
| Conv2 + ReLU | 32 × 16 × 16 | 4,640 |
| Max Pooling | 32 × 8 × 8 | 0 |
| Flatten + Linear | 10 | 20,490 |

The first convolution produces 16,384 values with just 448 trainable parameters because each filter reuses its weights at every position. The final linear layer accounts for about 80% of the model’s 25,578 parameters.

## 3. Results

### Image Classification

I split the 50,000 CIFAR-10 training images into 45,000 for training and 5,000 for validation. I scaled the RGB values to [−1, 1] and used no data augmentation. I trained the model for 20 epochs using cross-entropy loss, SGD, a batch size of 128 and a learning rate of 0.01.

![Training and validation accuracy over 20 epochs](results/figures/training_accuracy.png?v=2)

Validation accuracy peaked at 59.28% in epoch 19. I used the model at the end of epoch 20 for testing. It correctly classified 5,919 of the 10,000 images, with **59.19% test accuracy** and a test loss of 1.1538.

[Loss curves](results/figures/training_loss.png) · [Metrics by epoch](results/training_history.csv) · [Misclassified examples](results/figures/misclassified_examples.png)

### Feature Map Visualization

I passed a cat image through the trained CNN and plotted eight of the sixteen feature maps immediately after the first convolution and ReLU.

![Eight feature maps from the first layer of the trained CNN for a single cat image](results/figures/learned_feature_maps.png?v=2)

Map 2 traced the cat’s outline in thin lines, while map 5 showed a broad response in the lower right. Each map has its own intensity scale, so I compared where the filters responded within the image.

## Run

Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

The notebooks run independently. The first run downloads CIFAR-10 to `data/`. Rerunning a notebook overwrites its figures and any training history it generates in `results/`.
