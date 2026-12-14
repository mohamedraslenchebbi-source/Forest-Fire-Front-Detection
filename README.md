# Forest Fire Front Detection and Segmentation Using Deep Learning

An AI-based approach for detecting and segmenting forest fire fronts through synthetic data generation and deep learning-based semantic segmentation.

## Project Report

The complete final-year project report is available in French.

📄 **[Read the Final-Year Project Report (PDF – French)](docs/PFE_VERSION_FINALE.pdf)**

## Overview

This project investigates the use of artificial intelligence and computer vision for forest fire front detection and segmentation.

A major challenge in this field is the limited availability of real annotated images for training semantic segmentation models.

To address this limitation, a synthetic data generation pipeline was developed using **Stable Diffusion v1.5**, adapted to the forest fire domain through **Low-Rank Adaptation (LoRA)** fine-tuning.

Generated images were associated with automatically created segmentation masks using HSV color-space thresholding. The resulting dataset was used to train and compare three deep learning architectures:

- U-Net
- DeepLabV3-based architecture
- SegFormer-B2

Experimental results showed that U-Net achieved the best segmentation performance among the evaluated architectures. The contribution of synthetic data was also investigated through experiments involving real and synthetic images.

## Methodology

### 1. Synthetic Data Generation

- Stable Diffusion v1.5 fine-tuning using LoRA.
- Domain adaptation to forest fire imagery.
- Image generation and augmentation.
- Image filtering and dataset preparation.

### 2. Automatic Mask Generation

- HSV color-space thresholding.
- Extraction of fire-related regions.
- Binary segmentation mask generation.
- Pairing of generated images with their corresponding masks.

*Note: Automatically generated masks are pseudo-labels and may contain annotation errors.*

### 3. Semantic Segmentation

Three architectures were investigated:

| Architecture | Description |
|---|---|
| U-Net | Custom encoder-decoder convolutional architecture |
| DeepLabV3-based | ResNet-50 backbone, ASPP module and custom decoder |
| SegFormer-B2 | Transformer-based segmentation architecture using MiT-B2 |

### 4. Evaluation

The experimental evaluation included:

- Segmentation performance comparison.
- Analysis of the contribution of synthetic data.
- Image similarity assessment using SSIM and PSNR.

## Repository Structure

```text
Forest-Fire-Front-Detection/
│
├── dataset_generation/
│   ├── generation_dataset.py
│   ├── generation_dataset_round2.py
│   ├── generation_masques.py
│   └── filtrage_ciel.py
│
├── segmentation/
│   ├── unet/
│   ├── deeplab/
│   └── segformer/
│
├── evaluation/
│   ├── generation/
│   └── segmentation/
│
├── results/
│   └── figures/
│
├── docs/
│   └── PFE_VERSION_FINALE.pdf
│
├── slurm/
│
└── README.md
```

## Technologies

- **Programming:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Generative AI:** Stable Diffusion v1.5, LoRA, Hugging Face Diffusers
- **Computer Vision:** OpenCV, NumPy
- **Transformer Models:** Hugging Face Transformers
- **Image Processing:** PIL, Albumentations
- **Computing:** Linux, SLURM, GPU-accelerated computing

## High-Performance Computing (HPC)

The deep learning experiments were conducted using the computing cluster of the LIS laboratory (*Laboratoire d'Informatique et des Systèmes*).

The cluster provided access to GPU-accelerated computing resources, enabling computationally intensive tasks such as synthetic image generation, model training and experimental evaluation.

### Computing Environment

- **GPU acceleration:** NVIDIA RTX 3090, NVIDIA A40 (48 GB) and NVIDIA A100 (up to 80 GB).
- **Job scheduling:** SLURM for submitting and managing computational jobs.
- **Deep learning framework:** PyTorch.
- **Experiment management:** Dedicated batch scripts for dataset generation, model training and evaluation.

### HPC Workflow

1. Prepare datasets and experiment configurations.
2. Submit computational jobs through SLURM.
3. Execute GPU-intensive workloads on cluster nodes.
4. Monitor job execution and retrieve experimental outputs.
5. Analyze model performance and compare experimental results.

This experience provided practical knowledge of GPU-accelerated computing environments, HPC resource management and SLURM-based job scheduling for AI research.

## Experimental Results

### Synthetic Dataset Generation

The synthetic data generation pipeline produced the following results:

| Metric | Result |
|---|---:|
| Real images used as the initial dataset | 450 |
| Accepted synthetic images | 3,446 |
| Rejected synthetic images | 154 |
| Synthetic image acceptance rate | 95.7% |

### Segmentation Performance

The reported experimental results include the following IoU values:

| Experimental configuration | IoU |
|---|---:|
| Real-data experiment | 0.6170 |
| Synthetic-data experiment | 0.8157 |

The absolute difference between these reported IoU values is **0.1987**, equivalent to 19.87 percentage points.

*Note: These values correspond to different experimental configurations and should be interpreted in the context of the evaluation protocols described in the project report.*

### Model Comparison

Three segmentation architectures were evaluated:

- **U-Net**
- **DeepLabV3-based architecture (ResNet-50 + ASPP + custom decoder)**
- **SegFormer-B2**

Among the evaluated architectures, **U-Net achieved the best overall segmentation performance**, according to the experimental results.

### Main Findings

- Stable Diffusion v1.5 with LoRA enabled the generation of additional forest fire imagery.
- Automatic HSV-based pseudo-labeling provided segmentation masks for generated images.
- U-Net achieved the best results among the evaluated architectures.
- Synthetic data demonstrated promising potential for addressing the scarcity of annotated real-world images.

## Key Contributions

- Development of a synthetic image generation pipeline for forest fire imagery.
- Adaptation of Stable Diffusion v1.5 using LoRA.
- Automatic generation of segmentation pseudo-labels.
- Implementation and comparison of three semantic segmentation architectures.
- Investigation of synthetic data as a means of addressing limited annotated training data.
- Practical experience with GPU-accelerated computing and HPC cluster workflows.

## Keywords

Forest Fire Detection · Fire Front Segmentation · Artificial Intelligence · Generative AI · Stable Diffusion · LoRA · Semantic Segmentation · U-Net · DeepLab · SegFormer · Computer Vision

## Academic Project

Final-Year Engineering Project (PFE) and Master's Research Project (M2).

**Field:** Mechatronics Engineering, Artificial Intelligence and Computer Vision.