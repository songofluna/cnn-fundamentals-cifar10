# CNN Fundamentals on CIFAR-10

[한국어](README.md) · **English**

## 1. Feature Maps

All four images below came from a single photograph of a ship in CIFAR-10. Only the filter changed.

![Four of the feature maps produced by randomly initialized filters on one ship image](results/figures/random_feature_maps.png?v=2)

The bright patch at the upper left of the ship in the first map is almost black in the fourth. In the third, the outline of the ship against the water is quite sharp. At this point, the network hadn't seen a single training step.

I wanted to see what happens to an image as it passes through convolution and pooling. In the [first notebook](notebooks/01_convolution_mechanics.ipynb), I worked out one entry of a feature map by hand. In the [second](notebooks/02_cnn_training.ipynb), I trained a small CNN and looked at the output of its first layer.

## 2. Convolution

Each CIFAR-10 image is 32 pixels wide and 32 pixels tall. Splitting it into red, green and blue channels gives three arrays of the same size. Here’s the first image in the training set. In the three panels on the right, yellow indicates higher values within each channel.

![The original frog image and the intensities in its red, green and blue channels](results/figures/rgb_channels.png?v=2)

Applying eight 3 × 3 filters to an RGB image gives eight feature maps. **How does one filter turn three input channels into a single map?**

I took a 3 × 3 patch from the top left of an image. Each channel contributes nine values, for a total of 27. The weights of the first filter, `conv.weight[0]`, have exactly the same shape as the patch, `(3, 3, 3)`.

```python
conv = nn.Conv2d(3, 8, kernel_size=3)
output = conv(images)

input_patch = images[0, :, :3, :3]
manual_output = (input_patch * conv.weight[0]).sum() + conv.bias[0]
torch.testing.assert_close(manual_output, output[0, 0, 0, 0])
```

I multiplied each value by its corresponding weight, summed all 27 products and added the bias once. In the saved run, my calculation and the PyTorch output both came to `0.0743` to four decimal places. The images are shuffled and the weights are randomly initialized, so the number changes between runs.

Moving the filter one pixel to the right fills the next entry. A filter three pixels wide fits in 30 positions across a row of 32 pixels. The same holds vertically, so each filter produces a 30 × 30 map. The four pictures of the ship at the top are the first four of eight such maps.

## 3. Edge Detection

What kind of filter would pick out an edge? I took just the red channel of the frog image and filled the three columns of a filter with 1, 0 and −1, from left to right.

![A 3 × 3 patch of the frog image, the vertical edge filter and their elementwise product](results/figures/hero.png?v=2)

The patch above gave the strongest response in absolute value. The left column sums to 206 + 173 + 160 = 539 and the right to 71 + 33 + 53 = 157. The zeros in the filter cancel out the middle column. Since `ToTensor()` divides each pixel value by 255, the output here is (539 − 157) / 255 ≈ 1.4980.

![The red channel and the response of the vertical edge filter](results/figures/edge_detection.png?v=2)

Where the column sums are similar, the output is close to zero. Where the intensity changes sharply from left to right, the response is large in magnitude. Some edges look bright and others dark because the sign depends on which side is brighter.

## 4. Pooling

Back to the first feature map of the ship. If we keep just one number from each 2 × 2 window, which number should we keep?

Take a window with values 0, 0, 0 and 4. Max pooling returns 4 and average pooling returns 1. The difference is particularly clear when just one position has a strong response. Either way, we lose track of which of the four positions held the 4.

![Max pooling and average pooling applied to the same feature map](results/figures/pooling_comparison.png?v=2)

The panels are drawn at the same size, but the map on the left is 30 × 30 and the other two are 15 × 15. I used a stride of two and pooled each map separately, so all eight channels remain.

## 5. BasicCNN

This time I let the model learn the filter weights. I stacked two blocks of convolution, ReLU and max pooling, then added a linear layer to produce a score for each of the ten classes.

Earlier, a 3 × 3 filter reduced a 32 × 32 image to 30 × 30. Here I added a one-pixel border of zeros around the input of each convolution to preserve its spatial dimensions. Only the pooling layers halve the height and width.

| Layer | Output per image | Parameters |
| --- | ---: | ---: |
| Conv1 + ReLU | 16 × 32 × 32 | 448 |
| Max Pooling | 16 × 16 × 16 | 0 |
| Conv2 + ReLU | 32 × 16 × 16 | 4,640 |
| Max Pooling | 32 × 8 × 8 | 0 |
| Flatten + Linear | 10 | 20,490 |

The first layer produces 16 × 32 × 32 = 16,384 values with just 448 trainable parameters. Moving a filter across an image means **reusing the same weights at every position**. The final linear layer accounts for about 80% of the model’s 25,578 parameters. Each of its 2,048 inputs has a separate weight for each of the ten outputs.

## 6. Training

I split the 50,000 training images into 45,000 for training and 5,000 for validation. I scaled the RGB values to [−1, 1] and used no data augmentation. I trained the network for 20 epochs with cross-entropy loss, SGD, a learning rate of 0.01 and a batch size of 128.

![Training and validation accuracy over 20 epochs](results/figures/training_accuracy.png?v=2)

Validation accuracy rose from 32.98% after one epoch to 53.82% after ten. It peaked at 59.28% in epoch 19 and slipped to 58.44% in epoch 20. That works out to 42 fewer correct predictions on the 5,000 validation images. Training accuracy also fell over that last epoch, from 62.34% to 61.55%.

I didn’t save a checkpoint at epoch 19. I evaluated the model from the end of epoch 20 on the test set. It got 5,919 of the 10,000 images right, for **59.19% test accuracy** and a test loss of 1.1538.

[Loss curves](results/figures/training_loss.png) · [Metrics by epoch](results/training_history.csv)

## 7. Learned Feature Maps

I passed the first test image, a cat, through the trained CNN. Here are eight of the sixteen maps after the first convolution and ReLU, just before pooling.

![Eight feature maps from the first block of the trained CNN for a single cat image](results/figures/learned_feature_maps.png?v=2)

Thin lines stand out in map 2, while a broad region at the lower right lights up in map 5. Each panel has its own intensity scale, so I looked at where the responses stood out within each map.

Even the untrained filters picked up outlines in the ship image. Seeing an outline alone tells us little about the effect of training. To isolate that effect, I’d need to pass the same image through the same model before and after training and compare the outputs at the same point in the network.

Finally, I went through the test set in order and collected the first eight mistakes.

![True and predicted classes for the first eight misclassified test images](results/figures/misclassified_examples.png?v=2)

The first and seventh images both show airplanes. The model called one a ship and the other a deer. To find out which class it most often confuses with airplanes, I’d need to tally the predictions across all airplane images in the test set.

## Run

From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

[01 · Convolution and pooling](notebooks/01_convolution_mechanics.ipynb) and [02 · Training and classification](notebooks/02_cnn_training.ipynb) run independently. The first run downloads CIFAR-10 to `data/`. Rerunning a notebook overwrites its figures and any training history it generates in `results/`.
