# Classification of Multiple Eye Diseases Using Retinal Fundus Images

A CNN-based pipeline that classifies retinal fundus images into four
categories — **Normal**, **Glaucoma**, **Diabetic Retinopathy**, and **ARMD**
— based on the B.E. dissertation *"Classification of multiple eye disease
using retinal fundus images"* (Ramaiah Institute of Technology, Dept. of
Electronics & Communication, 2025).

## ⚠️ Scope of this repository

The dissertation describes a **two-stage pipeline**: U-Net segmentation
(optic disc / vessels) feeding into an EfficientNetB3 / CNN classifier, plus
a Flask WebUI for deployment. **Only the custom CNN classifier code
(the "before segmentation" stage) was available in the source files provided
for this repo** — that's what's implemented here, cleaned up and organized
into modules. The EfficientNetB3, U-Net segmentation, and Flask WebUI
components described in the report are **not yet implemented in this repo**.
See [Extending this project](#extending-this-project) below if you'd like
help adding them.

## Project structure

```
eye-disease-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md              # dataset layout instructions
├── models/                    # trained .h5 models get saved here (gitignored)
├── outputs/                   # plots, logs, reports get saved here (gitignored)
├── notebooks/
│   └── original_cnn_sequential.ipynb   # original exploratory notebook, for reference
└── src/
    ├── config.py               # paths & hyperparameters
    ├── gpu_setup.py            # GPU memory-growth configuration
    ├── data_preprocessing.py   # clean/load/normalize/split the dataset
    ├── cdr_analysis.py         # classical Cup-to-Disc Ratio feature extraction
    ├── model.py                # CNN architecture (2-5 conv blocks, configurable)
    ├── train.py                # training entry point
    ├── evaluate.py             # test-set metrics, confusion matrix, report
    ├── feature_maps.py         # visualize intermediate conv activations
    └── predict.py               # single-image inference
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the OIA-ODIR dataset and arrange it as described in
[`data/README.md`](data/README.md), then point the project at it:

```bash
export EYE_DATA_DIR=/path/to/data/dataset      # Windows: set EYE_DATA_DIR=...
```

## Usage

**Train:**

```bash
python -m src.train --epochs 40 --conv-blocks 4
```

This cleans invalid images, builds train/val/test splits, trains the CNN,
saves `outputs/loss_graph.png` and `outputs/accuracy_graph.png`, and writes
the trained model to `models/cnn_eye_disease_model.h5`.

**Evaluate:**

```bash
python -m src.evaluate --model-path models/cnn_eye_disease_model.h5
```

Prints precision/recall/accuracy, saves a confusion matrix image and a
`classification_report.txt` to `outputs/`.

**Predict on a single image:**

```bash
python -m src.predict --model-path models/cnn_eye_disease_model.h5 \
    --image-path path/to/fundus_image.jpg
```

**Visualize intermediate feature maps:**

```bash
python -m src.feature_maps --model-path models/cnn_eye_disease_model.h5 \
    --image-path path/to/fundus_image.jpg
```

**Estimate Cup-to-Disc Ratio for a single image (classical CV, not deep learning):**

```bash
python -m src.cdr_analysis path/to/fundus_image.jpg
```

## Results (from the dissertation)

| Conv blocks | Train Accuracy | Val Accuracy | Test Accuracy |
|:-----------:|:---------------:|:------------:|:--------------:|
| 2           | 91.16%          | 89.88%       | –              |
| 3           | 91.16%          | 89.88%       | –              |
| **4**       | **97.32%**      | **92.26%**   | **90.49%**     |

4 convolutional blocks gave the best overall trade-off and is the default
in `src/model.py`.

## Extending this project

The dissertation additionally covers, none of which are implemented here yet:

- **EfficientNetB3 transfer-learning classifier** (Chapter 3.3.3 of the report)
- **U-Net segmentation** of the optic disc / vessels as a pre-processing stage
  (Chapter 3.4.1)
- **Flask WebUI** for real-time upload-and-predict deployment (Chapter 4.4)

If you'd like these added, they can be built out as `src/efficientnet_model.py`,
`src/unet_model.py`, and a top-level `webapp/` Flask app, following the
architectures documented in the report.

## Citation

If you use this code, please cite the original dissertation:

> Raj, A., Jha, D., Saraswat, R., & Kumar, V. (2025). *Classification of
> multiple eye disease using retinal fundus images.* B.E. Dissertation,
> Department of Electronics & Communication, Ramaiah Institute of Technology.
