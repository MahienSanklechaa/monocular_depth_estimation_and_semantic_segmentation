# Joint depth estimation and segmentation from one camera image

A small PyTorch network that looks at one street photo and predicts two things: how far away each pixel is, and what it shows (road, car, person and so on). It has **2.51M parameters**.

It is a re-implementation based on Chiu et al., *Real-time Monocular Depth Estimation with Extremely Light-Weight Neural Network* (ICPR 2020), with changes. It uses a bigger MobileNetV2 encoder, a different dataset and different loss weights, so these results **cannot be compared with the paper's KITTI results**.

## Results
500 test images from cities not used in training. Average of 3 seeds ± standard deviation, 40 epochs each.

| Model | AbsRel ↓ | RMSE, m ↓ | δ<1.25 ↑ | mIoU ↑ | Pixel accuracy ↑ |
|---|---|---|---|---|---|
| Baseline (ignores the image) | 0.329 | 11.365 | 62.2% | 9.7% | 59.9% |
| Joint | 0.136 ± 0.002 | 7.398 ± 0.017 | 81.7% ± 0.1 | 32.8% ± 1.7 | 87.6% ± 0.3 |
| Depth only | 0.134 ± 0.000 | 7.397 ± 0.051 | 82.1% ± 0.1 | - | - |
| Seg only | - | - | - | 38.5% ± 0.2 | 88.7% ± 0.0 |

The baseline always predicts the average depth and the most common class at each pixel, without looking at the image.

**Does learning both tasks together help?** Differences smaller than the spread between seeds are called "about the same".

- **Depth RMSE in metres:** joint training (7.398) is about the same as depth only (7.397).
- **Segmentation mIoU:** joint training (32.8%) is worse than seg only (38.5%).

![Depth error by distance](error_by_distance.png)
![Predictions on test images](predictions.png)

Speed: 9.5 ms per 128 x 256 image on Tesla T4. It was not tested on an edge device.

## Method
```mermaid
flowchart LR
  A[Street photo<br/>128 x 256] --> B[MobileNetV2 encoder]
  B --> C[4 PixelShuffle blocks<br/>with skip connections]
  C --> D[Depth head<br/>4-80 m, log scale]
  C --> E[Segmentation head<br/>19 classes]
  D --> F[BerHu loss x 6]
  E --> G[Cross-entropy x 0.75]
```

1. **Encoder:** MobileNetV2, starting from ImageNet weights.
2. **Decoder:** four PixelShuffle blocks with skip connections and inverted-residual bottlenecks, then one small block for each task.
3. **Heads:** depth on a log scale (4-80 m) and 19 classes.
4. **Loss:** 6 x BerHu loss on normalised log depth + 0.75 x cross-entropy. The depth weight was chosen on two held-out training cities.

## Limits
- The true depth comes from stereo cameras, not LiDAR, so it has errors of its own.
- Images are small (128 x 256), and depth is scored only up to 80 m.
- Pixels with no depth reading, and the car's own bonnet, are not scored.

## Run it
Open `depth_seg.ipynb` on Kaggle, add the dataset "CityScapes - Depth and Segmentation", switch on the GPU and run all cells. The dataset is not included here: its licence allows non-commercial use but not re-sharing.

## Credits
Paper: Chiu et al., ICPR 2020. Encoder: MobileNetV2 (Sandler et al., 2018) from torchvision. Data: Cityscapes (Cordts et al., CVPR 2016), pre-processed by the authors of MTAN.
