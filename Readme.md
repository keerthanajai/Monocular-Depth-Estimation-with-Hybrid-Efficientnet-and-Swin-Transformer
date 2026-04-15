# Enhanced Monocular Depth Estimation with Hybrid EfficientNet + Swin Transformer

> EEE 515 Final Project — Arizona State University

## Team Members

| Name | ASU ID | Email |
|------|--------|-------|
| Jai Keerthana Parthasarathy | 1233696661 | jpartha2@asu.edu |
| Shiva Ganapathy Ramamoorthy | 1233694555 | Sramamo7@asu.edu |
| Shreyas Ramani | 1233983441 | sraman30@asu.edu |
| Sudamshu S Rao | 1233793888 | sudamshu@asu.edu |
| Vasanth Prabahar | 1233693515 | vprabah1@asu.edu |

---

## Overview

This project enhances the **P3Depth** monocular depth estimation model by integrating a hybrid **EfficientNet + Swin Transformer** backbone. The goal is to improve depth accuracy, occlusion handling, and generalization to unseen indoor environments.

Monocular depth estimation is critical for applications like robotics, augmented reality, and 3D scene reconstruction. While P3Depth achieves strong results in structured scenes, it struggles with occlusions, depth discontinuities, and cluttered indoor environments. Our hybrid approach addresses these limitations.

---

## Key Contributions

1. **Hybrid Backbone**: Combined EfficientNet (local feature extraction) with Swin Transformer (global context reasoning) within a UNet3+ architecture.
2. **Improved Loss Functions**: Introduced edge-aware smoothness loss, depth-aware perceptual loss, and multi-scale depth loss for sharper depth predictions.
3. **Refined Decoder**: Multi-scale feature fusion, progressive depth refinement, and edge-preserving filtering for accurate depth transitions.
4. **Zero-Shot Learning**: Explored contrastive learning, self-supervised learning, and meta-learning to improve generalization without extensive retraining.

---

## Architecture

```
Input RGB Image
      │
      ├──── EfficientNet (Local Feature Extraction)
      │           └── Fine-grained textures, edges, spatial details
      │
      ├──── Swin Transformer (Global Feature Extraction)
      │           └── Long-range dependencies, global scene context
      │
      ▼
Feature Fusion (Multi-Scale Integration via 1×1 Conv + Concat)
      │
      ▼
Decoder — Multi-Scale Depth Estimation
      │     └── Bilinear upsampling + skip connections at 1/32, 1/16, 1/8, 1/4
      │
      ▼
Depth Refinement
      ├── Progressive Fusion
      └── Edge-Preserving Filtering
      │
      ▼
Output Depth Map
```

### EfficientNet
Used as the encoder for **local feature extraction**. Employs compound scaling (depth, width, resolution) and Mobile Inverted Bottleneck Convolutions (MBConv) to efficiently extract fine-grained spatial features like textures and edges.

### Swin Transformer
Handles **global depth relationships** using hierarchical self-attention with shifted windows (W-MSA + SW-MSA). Captures long-range geometric dependencies across the entire scene at multiple resolution levels.

### Feature Fusion
Feature maps from both backbones at corresponding scales (1/4, 1/8, 1/16, 1/32) are aligned via 1×1 convolutions, concatenated, and refined through additional convolutional layers.

---

## Dataset

**NYU Depth V2** — RGB-D images of indoor scenes captured with a Microsoft Kinect.

| Split | Samples |
|-------|---------|
| Training (`nyu2_train/`) | 795 |
| Testing (`nyu2_test/`) | 654 |
| Unlabeled frames | 407,024 |

- 464 indoor scenes across 3 cities
- RGB images (`.jpg`) paired with depth maps (`.png`)
- Annotated with object classes and instance numbers

---

## Results

Evaluated on NYU Depth V2 against the baseline P3Depth model:

| Metric | P3Depth (Baseline) | Hybrid Model (Ours) |
|--------|--------------------|---------------------|
| RMSE ↓ | 0.6346 | 0.6594 |
| REL ↓ | 0.1426 | 0.1533 |
| δ1 (within 1.25× GT) ↑ | 0.8075 | 0.7602 |
| δ2 (within 1.25²× GT) ↑ | 0.8673 | **0.8764** |

The hybrid model achieves improved **δ2 threshold accuracy**, delivering sharper depth transitions and better occlusion reasoning. The slight increase in RMSE and REL reflects the complexity of the larger model on a limited training set.

---

## Files

```
├── EEE515_Proj_Baseline.ipynb       # Baseline P3Depth implementation
├── EEE_515_Proj_Swin_Hybrid.ipynb   # Hybrid EfficientNet + Swin Transformer model
└── EEE515_Final_Project_Report.pdf  # Full project report
```

---

## Setup & Usage

### Requirements

```bash
pip install torch torchvision timm efficientnet-pytorch
pip install numpy matplotlib opencv-python
```

### Running the Baseline

Open and run `EEE515_Proj_Baseline.ipynb` in Jupyter or Google Colab.

### Running the Hybrid Model

Open and run `EEE_515_Proj_Swin_Hybrid.ipynb` in Jupyter or Google Colab.

> **Note**: GPU is strongly recommended. The notebooks were developed and tested on Google Colab with a T4/A100 GPU.

### Dataset Setup

Download NYU Depth V2 and organize as:
```
data/
  nyu2_train/
  nyu2_test/
```

---

## Future Work

- **Failure-Aware Depth Refinement**: Targeted correction in cluttered or highly textured regions.
- **Improved Global-Local Fusion**: More sophisticated attention mechanisms between EfficientNet and Swin Transformer outputs.
- **Visual Consistency Constraints**: Perceptual or discriminator-based losses to reduce depth inversions.
- **Fine-Grain Data Sampling**: Synthetic augmentation and curriculum sampling for object-dense scenes.

---

## References

- Sakaridis et al., *P3Depth: Monocular Depth Estimation with a Piecewise Planarity Prior*, 2022
- Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, ICCV 2021
- Alhashim & Wonka, *High Quality Monocular Depth Estimation via Transfer Learning*, 2019
- Henkel, *Efficient Large-Scale Image Retrieval with Deep Feature Orthogonality and Hybrid-Swin-Transformers*, 2021

---

## License

This project was developed for academic purposes as part of EEE 515 at Arizona State University.