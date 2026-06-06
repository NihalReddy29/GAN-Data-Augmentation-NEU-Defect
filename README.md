# GAN-Based Synthetic Data Augmentation for NEU Surface Defect Classification

## Overview
This project investigates whether GAN-generated synthetic images can improve
classification performance under low-data constraints using the NEU Surface
Defect dataset.

## Dataset
- **NEU Surface Defect Database** — 6 defect classes
- Classes: Crazing, Inclusion, Patches, Pitted, Rolled, Scratches
- Low-data splits: 10%, 20%, 30% of training data

## Models
| Model   | Type                  | Purpose                    |
|---------|-----------------------|----------------------------|
| ResNet-18 | Classifier          | Defect classification      |
| DCGAN   | GAN baseline          | Unconditional generation   |
| cGAN    | Conditional GAN       | Class-specific generation  |
| WGAN-GP | Wasserstein GAN       | Stable, high-quality generation |

## Results Summary

### Experiment 1 — Baseline (no augmentation)
| Split | Accuracy |
|-------|----------|
| 10%   | 95.56%   |
| 20%   | 96.94%   |
| 30%   | 98.33%   |

### Experiment 2 — Augmentation Comparison
| Split | Baseline | Mild Aug | GAN Aug |
|-------|----------|----------|---------|
| 10%   | 95.56%   | 91.67%   | 85.83%  |
| 20%   | 96.94%   | 96.94%   | 90.83%  |
| 30%   | 98.33%   | 95.56%   | 93.89%  |

### Experiment 3 — Synthetic Ratio
| Split | +25%   | +50%   | +100%  | +200%  |
|-------|--------|--------|--------|--------|
| 10%   | 94.44% | 95.00% | 93.89% | 91.94% |
| 20%   | 97.22% | 97.22% | 95.00% | 93.89% |
| 30%   | 98.06% | 96.67% | 95.28% | 93.61% |

### Experiment 4 — Class-wise Augmentation
| Split | Accuracy | Baseline | Δ      |
|-------|----------|----------|--------|
| 10%   | 93.89%   | 95.56%   | -1.67% |
| 20%   | 96.94%   | 96.94%   | +0.00% |
| 30%   | 98.06%   | 98.33%   | -0.27% |

### GAN Quality
- **FID Score (WGAN-GP): 0.9010** — Excellent quality

## Key Findings
1. Pretrained ResNet-18 achieves strong baseline even with low data
2. Traditional augmentation hurts structured defect image classification
3. WGAN-GP achieves near-perfect FID score of 0.90
4. Despite excellent FID, GAN augmentation reduced classification accuracy
5. **Finding: High perceptual similarity (low FID) does not guarantee classification utility**
6. Optimal synthetic ratio is +25% to +50% — more synthetic data degrades performance

## Project Structure
├── checkpoints/       # Trained model weights
├── results/           # CSVs and comparison plots
├── samples/
│   ├── cgan/          # cGAN generated samples
│   ├── dcgan/         # DCGAN generated samples
│   └── wgan/          # WGAN-GP generated samples
└── src/               # Source notebook

## Tech Stack
- Python, PyTorch, torchvision
- DCGAN, cGAN, WGAN-GP
- ResNet-18, FID score
- Google Colab (T4 GPU)

## How to Run
1. Open the notebook in Google Colab
2. Enable T4 GPU runtime
3. Run cells sequentially from Cell 1

## References
- NEU Surface Defect Database
- Goodfellow et al. — Generative Adversarial Networks (2014)
- Mirza & Osindero — Conditional GAN (2014)
- Gulrajani et al. — WGAN-GP (2017)
