# Generative Craniofacial Reconstruction

> **Identity-Preserving Craniofacial Reconstruction with Diffusion Models**

This repository contains the codebase for a research project focused on generating high-fidelity, identity-preserving human faces from skull structures. By leveraging **ControlNet** built on top of **Realistic Vision V5 (Stable Diffusion v1.5)**, the model is conditioned on skull geometry while enforcing strict facial identity retention using a custom hybrid loss function (ArcFace + LPIPS).

---

## 🏗 Architecture Overview

The core generation pipeline abandons traditional GAN Discriminator approaches in favor of a pure **Diffusion + Identity Guidance** framework:
- **Base Model:** Realistic Vision V5 (Stable Diffusion v1.5)
- **Conditioning:** ControlNet (ingests 2D aligned skull images)
- **Identity Loss:** Integrated directly into the training loop, extracting facial embeddings via ArcFace (InceptionResnetV1) and enforcing perceptual similarity via LPIPS (AlexNet).

---

## 📂 Project Structure

The repository is modularized into core logic (`src/`) and an execution pipeline (`scripts/`) for clean deployment.

```text
Generative_Craniofacial_Reconstruction/
├── README.md                  # This documentation
├── .gitignore                 # Excludes heavy data and checkpoints
├── src/                       # Core PyTorch Models & Engine
│   ├── cldm/                  # ControlNet latent diffusion modules
│   ├── ldm/                   # Stable diffusion modules
│   ├── annotator/             # Preprocessing annotators
│   ├── muti_control/          # Contains MyControlNet (The core LightningModule)
│   └── share.py               # Initialization utilities
├── scripts/                   # End-to-end Execution Pipeline
│   ├── step0_fullframe_align.py
│   ├── step1_prepare_dataset.py
│   ├── step2_download_weights.sh
│   ├── step3_train.py
│   ├── step4_inference.py
│   ├── step5_evaluate.py
│   ├── step6_tsne_test.py
│   └── step7_tsne_training.py
├── data/                      # Structured JSON splits and paired images
├── checkpoints/               # Saved model epochs (Excluded from zip due to size)
└── outputs/                   # Generated inference images and evaluation metrics
```

---

## 🚀 Execution Pipeline

The scripts are designed to be run sequentially from the **repository root directory**. 

### 1. Data Preparation
Run these scripts to align the raw data, extract valid pairs, apply geometric augmentations, and generate `train.json` and `test.json` split files.
```bash
python scripts/step0_fullframe_align.py
python scripts/step1_prepare_dataset.py
```

### 2. Model Initialization
Downloads the base Realistic Vision V5 model and initializes the ControlNet weights (`models/control_rv5_ini.ckpt`).
```bash
bash scripts/step2_download_weights.sh
```

### 3. Training
Fine-tunes the `MyControlNet` model. Training logs to `lightning_logs/` and automatically saves best/last epochs to `checkpoints/`. It utilizes a dynamic identity loss weight (`lambda_identity`).
```bash
python scripts/step3_train.py
```

### 4. Inference
Generates faces for the unseen test set using DDIM sampling. Outputs are saved to `outputs/generated_Images/`.
```bash
python scripts/step4_inference.py --ckpt auto_identity
```

### 5. Evaluation
Computes quantitative metrics including PSNR, SSIM, LPIPS, and FaceNet/InsightFace Identity scores comparing the generated faces against the ground truth.
```bash
python scripts/step5_evaluate.py
```

### 6. Visualizations
Generates chronological and final t-SNE scatter plots projecting the ArcFace embeddings into 2D space to visualize the mathematical distance between generated identities and real target identities.
```bash
python scripts/step6_tsne_test.py
python scripts/step7_tsne_training.py
```

---

## 📝 Note for Evaluation

**To the Evaluating Guide:**
- The raw dataset (`raw_dataset/`) and pre-cropped datasets (`cropped_dataset_256x256/`) must be placed in the parent directory relative to this project folder for Step 0 and Step 1 to function.
- The `checkpoints/` directory and base `models/` directory have been intentionally excluded from this zipped submission due to massive file size constraints (>30GB).
- To run Inference (`step4`) or Evaluation (`step5`), the checkpoints must either be retrained locally using `step3`, or the pre-trained weights must be placed manually into the respective directories.
- The repository relies on `pytorch_lightning`, `insightface`, `facenet_pytorch`, and standard data science libraries (scikit-learn, seaborn).
