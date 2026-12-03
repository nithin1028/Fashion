# FashionNet: Real-Time Virtual Try-On

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-0097A7?style=for-the-badge&logo=google&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-PIL-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorBoard](https://img.shields.io/badge/TensorBoard-Logging-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/PyTorch_Lightning-2.x-792EE5?style=for-the-badge&logo=lightning&logoColor=white)
![Albumentations](https://img.shields.io/badge/Albumentations-2.x-FF4F00?style=for-the-badge)
![CUDA](https://img.shields.io/badge/CUDA-Optional_GPU-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![YAML](https://img.shields.io/badge/YAML-Config-CB171E?style=for-the-badge&logo=yaml&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**FashionNet** is an end-to-end deep learning **Virtual Try-On** system that captures a live webcam feed, detects body pose and person silhouette in real time using **MediaPipe**, builds a 22-channel person-agnostic representation, warps a selected garment with a **Geometric Matching Module (GMM)**, synthesizes the try-on result with a **Try-On Module (TOM)**, and blends the fitted garment smoothly onto the live camera frame.

---

## Table of Contents

1. [Tech Stack](#tech-stack)
2. [Complete Live Pipeline](#complete-live-pipeline)
3. [Models & Research Papers](#models--research-papers)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Dataset Preparation](#dataset-preparation)
7. [Training & Testing (GMM, TOM & Cloth Segmentation)](#training--testing-gmm-tom--cloth-segmentation)
8. [Running the Live Virtual Try-On App](#running-the-live-virtual-try-on-app)
9. [Troubleshooting](#troubleshooting)

---

## Tech Stack

| Tool / Library | Icon | Role in FashionNet |
|---|---|---|
| **Python 3.10+** | <img src="https://cdn.simpleicons.org/python" alt="Python" height="26"> | Core language across training, evaluation, and live inference |
| **PyTorch** | <img src="https://cdn.simpleicons.org/pytorch" alt="PyTorch" height="26"> | `GMM` (TPS spatial transformer) and `TOM` (U-Net generator) |
| **OpenCV** | <img src="https://cdn.simpleicons.org/opencv" alt="OpenCV" height="26"> | Webcam capture, affine pose snap, mask erosion, live blending & UI |
| **MediaPipe** | <img src="https://cdn.simpleicons.org/google" alt="MediaPipe" height="26"> | Real-time 33-keypoint pose tracking & person segmentation (`pose_landmarker_heavy.task`) |
| **NumPy & Pillow** | <img src="https://cdn.simpleicons.org/numpy" alt="NumPy" height="26"> | Image normalization, mask generation, and tensor conversion |
| **TensorBoard** | <img src="https://cdn.simpleicons.org/tensorflow" alt="TensorBoard" height="26"> | Loss and visual sample logging during `GMM` and `TOM` training/testing |
| **PyTorch Lightning & timm** | <img src="https://cdn.simpleicons.org/lightning" alt="Lightning" height="26"> | Clothing segmentation U-Net (`timm-efficientnet-b3`) training & inference |
| **Albumentations & Pandas** | <img src="https://cdn.simpleicons.org/pandas" alt="Pandas" height="26"> | Data augmentations and RLE CSV dataset preprocessing |
| **CUDA** | <img src="https://cdn.simpleicons.org/nvidia" alt="CUDA" height="26"> | Optional GPU acceleration (automatic CPU fallback included) |

---

## Complete Live Pipeline

`live_tryon.py` runs pose detection and pose-snap alignment on the main display thread while executing `GMM + TOM` in a background worker thread (`AsyncTryOnWorker`) for smooth live video even on CPU:

```mermaid
flowchart TD
    A["Webcam Frame (OpenCV)"] --> B["MediaPipe Pose + Segmentation Mask"]
    B --> C["Person Detection (3:4 VITON Crop)"]
    C --> D["Head Mask + Optional U-Net Cloth Segmentation"]
    D --> E["22-Channel Agnostic Representation (Shape 1 + Head 3 + Pose 18)"]
    F["Selected Garment (Cloth + Mask)"] --> G["GMM (TPS Warping)"]
    E --> G
    G --> H["Warped Garment & Warped Mask"]
    E --> I["TOM (26-Channel U-Net Synthesis)"]
    H --> I
    I --> J["Pose-Snap Affine Alignment + 2px Defringing"]
    J --> K["Camera Frame Blending"]
    K --> L["Live Display + Interactive Dress Selector"]
```

### How the 22-Channel & 26-Channel Representations Work

| Stage | Channels | Contents |
|---|---|---|
| **Person Representation (`agnostic`)** | `22` (`1 + 3 + 18`) | Blurred person silhouette (`1`), head-only RGB (`3`), and 18-keypoint OpenPose-mapped pose heatmaps (`18`, mapped from MediaPipe's 33 landmarks) |
| **GMM Input** | `22` + `1` (or `3`) | `agnostic` + target garment mask (`models/gmm_final.pth`) or RGB cloth -> predicts 50-D TPS parameters (`grid_size=5`) |
| **TOM Input** | `26` (`22 + 3 + 1`) | `agnostic` + `warped_cloth` (`3`) + `warped_mask` (`1`) -> outputs `p_rendered` (`3`) and composition mask `m_composite` (`1`) |

---

## Models & Research Papers

| Module | Architecture | Checkpoint | Research Paper |
|---|---|---|---|
| **GMM (Geometric Matching Module)** | Dual `FeatureExtraction` + L2 Norm + Correlation + `FeatureRegression` + `TpsGridGen` (`5x5` grid) | `models/gmm_final.pth` | [CP-VTON (Wang et al., ECCV 2018)](https://arxiv.org/abs/1807.07688) & [CP-VTON+ (Minar et al., CVPRW 2020)](https://github.com/minar09/cp-vton-plus) |
| **TOM (Try-On Module)** | 6-scale `UnetGenerator` with bilinear upsampling + `InstanceNorm2d` (`25` or `26` input channels -> `4` outputs) | `models/tom_final.pth` | [CP-VTON (arXiv:1807.07688)](https://arxiv.org/abs/1807.07688) & [CP-VTON+ (Semantic Scholar)](https://www.semanticscholar.org/paper/CP-VTON%2B%3A-Clothing-Shape-and-Texture-Preserving-Minar-Tuan/36d2174ceaf40317c79e33e1028c0ab94da2be61) |
| **Cloth Segmentation (Optional)** | `Unet` (`timm-efficientnet-b3` encoder) via `segmentation-models-pytorch` | `model/best.ckpt` | [U-Net (Ronneberger et al., MICCAI 2015)](https://arxiv.org/abs/1505.04597) |
| **Body Pose & Silhouette** | MediaPipe Pose Landmarker Heavy (`33` landmarks + segmentation mask) | `models/pose_landmarker_heavy.task` | [BlazePose (Bazarevsky et al., 2020)](https://arxiv.org/abs/2006.10204) |

---

## Project Structure

```text
FashionNet/
|-- live_tryon.py                  # Complete real-time webcam virtual try-on pipeline
|-- run_tryon.sh                   # WSL launcher that invokes Windows Python for webcam access
|-- run_dataset.sh                 # Helper script for iMaterialist dataset preprocessing
|-- requirements.txt               # Training & segmentation dependencies
|-- config/
|   `-- settings.yaml              # Training/validation config for cloth segmentation U-Net
|-- GMM/
|   |-- load_data.py               # Downloads & extracts VITON dataset (viton_resize.tar.gz)
|   |-- dataset.py                 # CPDataset / CPDataLoader (22-ch agnostic + cloth/warp-cloth)
|   |-- network.py                 # GMM, TpsGridGen, UnetGenerator, VGGLoss, checkpoint helpers
|   |-- train.py                   # Training entry point for --stage GMM and --stage TOM
|   |-- test.py                    # Inference entry point for --stage GMM and --stage TOM
|   |-- visual.py                  # TensorBoard & image saving helpers
|   |-- train_sagemaker.py         # AWS SageMaker wrapper for GMM/TOM training
|   `-- data/                      # Ignored by git: train/, test/, train_pairs.txt, test_pairs.txt
|-- cloths_segments/
|   |-- run.py                     # Single-image cloth mask inference & erase_cloth helper
|   |-- training.py                # PyTorch Lightning training script for EfficientNet-B3 U-Net
|   |-- inference.py               # Batch/distributed mask inference
|   |-- data_process.py            # Segmentation dataset loader
|   |-- metrics_score.py           # Binary IoU metric
|   |-- u_net.py                   # Standalone U-Net definition
|   `-- utils.py                   # File/sample helpers
|-- ImageProcessing/
|   `-- dataset.py                 # Converts iMaterialist RLE CSV annotations into images/ & labels/
|-- tools/
|   `-- make_sample_dresses.py     # Generates sample RGBA flat-lay PNG garments in dresses/
`-- models/
    |-- gmm_final.pth              # Pretrained GMM weights
    |-- tom_final.pth              # Pretrained TOM weights
    `-- pose_landmarker_heavy.task # MediaPipe Pose Landmarker model
```

---

## Installation

### 1. Clone the repository
```bash
git clone <repository-url>
cd FashionNet
```

### 2. Create a virtual environment and install dependencies
For **training** (`GMM`, `TOM`, and `cloths_segments`):
```bash
python -m venv .venv
# Linux / WSL
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install pillow tensorboard requests
```

For **live webcam inference** (`live_tryon.py` on Windows Python):
```powershell
pip install torch opencv-python mediapipe pillow numpy
```

---

## Dataset Preparation

### A. VITON Dataset (for GMM & TOM)
Run `GMM/load_data.py` from inside `GMM/` to download and extract `viton_resize.tar.gz` into `GMM/data/train/` and `GMM/data/test/`:

```bash
cd GMM
python load_data.py
```

Expected layout after extraction:
```text
GMM/data/
|-- train_pairs.txt
|-- test_pairs.txt
|-- train/ (cloth/, cloth-mask/, image/, image-parse/, pose/)
`-- test/  (cloth/, cloth-mask/, image/, image-parse/, pose/)
```

### B. iMaterialist Fashion Dataset (for Cloth Segmentation U-Net)
Convert Kaggle RLE CSV annotations into `images/` and binary `labels/` masks using [ImageProcessing/dataset.py](file:///c:/Users/nithi/Desktop/Nithin/DL/FashionNet/ImageProcessing/dataset.py):

```bash
python ImageProcessing/dataset.py \
  -i <path-to-raw-images> \
  -l <path-to-train.csv> \
  -o <output-processed-dir>
```

Or edit the paths in [run_dataset.sh](file:///c:/Users/nithi/Desktop/Nithin/DL/FashionNet/run_dataset.sh) and run:
```bash
bash run_dataset.sh
```

---

## Training & Testing (GMM, TOM & Cloth Segmentation)

> Run all `GMM` and `TOM` commands from inside the `GMM/` directory (`cd GMM`). Both `train.py` and `test.py` automatically use CUDA if available and fall back to CPU otherwise.

### Stage 1: GMM (Geometric Matching Module)

**Train GMM:**
```bash
cd GMM
python train.py \
  --name gmm_train \
  --stage GMM \
  --workers 4 \
  --batch-size 4 \
  --datamode train \
  --data_list train_pairs.txt \
  --save_count 1000 \
  --keep_step 100000 \
  --decay_step 100000
```
Checkpoints are saved under `GMM/checkpoints/gmm_train/` (final weights: `gmm_final.pth`).

**Test GMM (generates `warp-cloth/` and `warp-mask/`):**
```bash
python test.py \
  --name gmm_test \
  --stage GMM \
  --workers 4 \
  --batch-size 4 \
  --datamode test \
  --data_list test_pairs.txt \
  --checkpoint ../models/gmm_final.pth
```
Warped garments and masks are saved to `GMM/result/gmm_final.pth/test/warp-cloth/` and `warp-mask/`.

---

### Stage 2: TOM (Try-On Module)

Before training or testing `TOM`, generate and copy `warp-cloth/` and `warp-mask/` into `GMM/data/train/` (for training) or `GMM/data/test/` (for testing):

```bash
# 1) For TOM testing (using GMM test output)
cp -r result/gmm_final.pth/test/warp-cloth data/test/
cp -r result/gmm_final.pth/test/warp-mask data/test/

# 2) For TOM training, first generate warped training pairs with GMM:
python test.py --name gmm_train_warp --stage GMM --workers 4 --batch-size 4 --datamode train --data_list train_pairs.txt --checkpoint ../models/gmm_final.pth
cp -r result/gmm_final.pth/train/warp-cloth data/train/
cp -r result/gmm_final.pth/train/warp-mask data/train/
```

**Train TOM:**
```bash
python train.py \
  --name tom_train \
  --stage TOM \
  --workers 4 \
  --batch-size 4 \
  --datamode train \
  --data_list train_pairs.txt \
  --save_count 1000 \
  --keep_step 100000 \
  --decay_step 100000
```
Checkpoints are saved under `GMM/checkpoints/tom_train/` (final weights: `tom_final.pth`).

**Test TOM (generates final try-on images):**
```bash
python test.py \
  --name tom_test_new \
  --stage TOM \
  --workers 4 \
  --batch-size 4 \
  --datamode test \
  --data_list test_pairs.txt \
  --checkpoint ../models/tom_final.pth
```
Final try-on outputs are saved to `GMM/result/tom_final.pth/test/try-on/`.

*(Tip: Monitor TensorBoard logs during training/testing with `tensorboard --logdir GMM/tensorboard`.)*

---

### Optional: Cloth Segmentation U-Net (`cloths_segments`)

**Train U-Net (`timm-efficientnet-b3`):**
Set `IMAGE_PATH` and `MASK_PATH` (or in `.env`), configure [config/settings.yaml](file:///c:/Users/nithi/Desktop/Nithin/DL/FashionNet/config/settings.yaml), and run:
```bash
python -m cloths_segments.training -c config/settings.yaml
```

**Batch Inference:**
```bash
python -m cloths_segments.inference \
  -i <input-images-dir> \
  -c config/settings.yaml \
  -w <path-to-best.ckpt> \
  -o <output-masks-dir> \
  -b 4 \
  -j 4
```

**Single-Image Quick Check:**
```bash
python cloths_segments/run.py
```

---

## Running the Live Virtual Try-On App

### Option 1: Live Webcam on Windows (Recommended)
WSL cannot access the Windows webcam directly, so run `live_tryon.py` with Windows Python:

```powershell
C:\Users\nithi\AppData\Local\Programs\Python\Python310\python.exe live_tryon.py
```

Or launch directly from **WSL** using [run_tryon.sh](file:///c:/Users/nithi/Desktop/Nithin/DL/FashionNet/run_tryon.sh):
```bash
bash run_tryon.sh
```

### Option 2: Generate Extra Sample Dresses (`dresses/*.png`)
```powershell
C:\Users\nithi\AppData\Local\Programs\Python\Python310\python.exe tools/make_sample_dresses.py
```
`live_tryon.py` automatically loads any RGBA `.png` files in `dresses/` along with garments from `GMM/data/test/cloth/`.

### Option 3: Offline Single-Image Test
```powershell
C:\Users\nithi\AppData\Local\Programs\Python\Python310\python.exe live_tryon.py `
  --image GMM\data\test\image\000028_0.jpg `
  --dress_idx 2 `
  --output tryon_output.png
```

### Live Controls

| Control | Action |
|---|---|
| **`1` – `9`** or **Left-Click thumbnail** | Switch selected garment live |
| **`n` / `p`** | Next / previous garment |
| **`w`** | Toggle warped-garment inset preview |
| **`s`** | Save snapshot (`tryon_snapshot.png`) |
| **`q` / `Esc`** | Quit |

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `Could not open webcam 0` in WSL | Run with Windows Python (`bash run_tryon.sh` or `python.exe live_tryon.py`) instead of WSL Python. |
| `Checkpoint does not exist: models/...` | When running inside `GMM/`, pass `--checkpoint ../models/gmm_final.pth` or `../models/tom_final.pth`. |
| `FileNotFoundError: data/test/warp-cloth/...` | Run `GMM` test first and copy `result/gmm_final.pth/test/warp-cloth` & `warp-mask` into `GMM/data/test/`. |
| `No module named 'tensorboardX'` | Handled automatically in `GMM/train.py` and `GMM/test.py` via fallback to `torch.utils.tensorboard`. |
| `Found no NVIDIA driver` | Handled automatically via `get_device(opt)` CPU fallback in `GMM/train.py`, `GMM/test.py`, and `live_tryon.py`. |

# Copy right by Nithin
