"""
STEP 3: Fine-tune ControlNet with Realistic Vision V5 on paired no-hair skull/face data.

Run from the repository root:
  conda run -p /DATA/Naresh_37/envs/diffusion python step3_train.py
"""

import sys
import ssl
from pathlib import Path

# Fix for SSL certificate verification error during weight download
ssl._create_default_https_context = ssl._create_unverified_context

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from share import *
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
import cv2
import json
import numpy as np
import os
import random
from cldm.logger import ImageLogger
from muti_control.my_control_net import MyControlNet

import torch
torch.set_float32_matmul_precision('medium')
torch.backends.cudnn.benchmark = True



# ──── CONFIG ───────────────────────────────────────────────────────────────────
BATCH_SIZE = 14
MAX_EPOCHS = 400
LOG_FREQ   = 20

USE_IDENTITY_LOSS = True     # ArcFace + LPIPS, weighted inside model

SD_FILE  = str(PROJECT_ROOT / 'models' / 'control_rv5_ini.ckpt')
TRAIN_JSON = PROJECT_ROOT / 'data' / 'splits' / 'train.json'
VAL_JSON = PROJECT_ROOT / 'data' / 'splits' / 'test.json'
SKULL_DIR = PROJECT_ROOT / 'data' / 'paired' / 'skulls'
FACE_DIR = PROJECT_ROOT / 'data' / 'paired' / 'craniofacial'

# Keep orientation always. Only broad attributes are occasionally dropped so the
# model cannot memorize demographics while still learning front vs side reliably.
ATTRIBUTE_DROPOUT = 0.45
AUGMENT_TRAIN = True        # Now using online augmentations during training.

# Checkpoints saved inside realistic_vision folder — step4 will find them here
CKPT_DIR = str(PROJECT_ROOT / 'checkpoints')


# ─── DATASET ──────────────────────────────────────────────────────────────────
class NareshDataset(Dataset):
    """
    Loads (skull, face, prompt) triples from JSONL.
    Returns tensors normalised to [-1, 1].
    """
    def __init__(self, json_path, skull_dir, face_dir, augment=False, attribute_dropout=0.0):
        self.data = []
        self.augment = augment
        self.skull_dir = Path(skull_dir)
        self.face_dir = Path(face_dir)
        self.attribute_dropout = attribute_dropout
        with open(json_path, 'rt') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def _apply_augmentation(self, skull, face):
        h, w = skull.shape[:2]
        
        # Define base operations
        def op_contrast(s, f):
            alpha = random.uniform(0.8, 1.2)
            s = np.clip(s.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            f = np.clip(f.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            return s, f
            
        def op_brightness(s, f):
            # Brightness jitter is usually applied by adding a value or scaling. 
            # If scaling by 0.85-1.15, it acts like contrast. 
            # We will use alpha=1.0 and beta from -38 to +38 (which is 15% of 255)
            # Or multiply by 0.85-1.15
            alpha = random.uniform(0.85, 1.15)
            s = np.clip(s.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            f = np.clip(f.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            return s, f
            
        def op_flip(s, f):
            return cv2.flip(s, 1), cv2.flip(f, 1)
            
        def op_rotate(s, f):
            angle = random.uniform(-5.0, 5.0)
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
            s = cv2.warpAffine(s, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            f = cv2.warpAffine(f, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            return s, f
            
        def op_noise(s, f):
            # sigma = 0.01 for normalized images (0-1), which means 2.55 for 0-255 scale
            sigma = 0.01 * 255
            noise = np.random.normal(0, sigma, s.shape).astype(np.float32)
            s = np.clip(s.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            f = np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            return s, f
            
        def op_erase(s, f):
            # max area 5%
            max_area = 0.05 * h * w
            area = random.uniform(0, max_area)
            # random aspect ratio
            aspect_ratio = random.uniform(0.3, 3.3)
            eh = int(np.sqrt(area * aspect_ratio))
            ew = int(np.sqrt(area / aspect_ratio))
            if eh > 0 and ew > 0 and eh < h and ew < w:
                y = random.randint(0, h - eh)
                x = random.randint(0, w - ew)
                s_copy, f_copy = s.copy(), f.copy()
                # Use mean value or 0
                s_copy[y:y+eh, x:x+ew] = 0
                f_copy[y:y+eh, x:x+ew] = 0
                return s_copy, f_copy
            return s, f

        # Select 1 of the 9 augmentations
        aug_idx = random.randint(1, 9)
        
        if aug_idx == 1:
            return op_contrast(skull, face)
        elif aug_idx == 2:
            return op_brightness(skull, face)
        elif aug_idx == 3:
            return op_flip(skull, face)
        elif aug_idx == 4:
            s, f = op_rotate(skull, face)
            return op_noise(s, f)
        elif aug_idx == 5:
            return op_erase(skull, face)
        elif aug_idx == 6:
            s, f = op_contrast(skull, face)
            return op_rotate(s, f)
        elif aug_idx == 7:
            s, f = op_brightness(skull, face)
            return op_noise(s, f)
        elif aug_idx == 8:
            s, f = op_flip(skull, face)
            return op_contrast(s, f)
        elif aug_idx == 9:
            s, f = op_erase(skull, face)
            s, f = op_brightness(s, f)
            return op_rotate(s, f)
        
        return skull, face

    def _training_prompt(self, item):
        prompt = item.get("prompt", "")
        if self.attribute_dropout > 0 and random.random() < self.attribute_dropout:
            # The prompt format is always "{orientation} neutral {age} {gender} {face_shape}"
            # Dropout everything after "neutral"
            if "neutral" in prompt:
                return prompt.split("neutral")[0] + "neutral"
        return prompt

    def __getitem__(self, idx):
        item = self.data[idx]

        skull = cv2.imread(str(self.skull_dir / item["source"]))
        face  = cv2.imread(str(self.face_dir / item["target"]))

        if skull is None:
            raise ValueError(f'Cannot read skull: {item["source"]}')
        if face is None:
            raise ValueError(f'Cannot read face: {item["target"]}')

        # Convert BGR to RGB
        skull = cv2.cvtColor(skull, cv2.COLOR_BGR2RGB)
        face  = cv2.cvtColor(face,  cv2.COLOR_BGR2RGB)

        if self.augment:
            skull, face = self._apply_augmentation(skull, face)

        # Normalise to [-1, 1] — ControlNet expected range
        skull = (skull.astype(np.float32) / 127.5) - 1.0
        face  = (face.astype(np.float32)  / 127.5) - 1.0

        prompt = self._training_prompt(item)
        view = item.get("view", "front")

        return dict(jpg=face, txt=prompt, hint=skull, view=view)


# ─── BUILD MODEL ────────────────────────────────────────────────────────────
import sys; sys.stdout.flush()
print("[DEBUG] Building model...", flush=True)
model = MyControlNet(
    bs=BATCH_SIZE,
    use_identity_loss=USE_IDENTITY_LOSS,
    sd_file=SD_FILE,
    lambda_noise=1.0,
    lambda_identity=0.20,
)
print("[DEBUG] Model built OK.")
print("[DEBUG] Identity loss: ArcFace (VGGFace2) + LPIPS (VGG)")


# ─── DATASETS ───────────────────────────────────────────────────────────────
train_dataset = NareshDataset(
    TRAIN_JSON, SKULL_DIR, FACE_DIR,
    augment=AUGMENT_TRAIN,
    attribute_dropout=ATTRIBUTE_DROPOUT,
)
val_dataset = NareshDataset(
    VAL_JSON, SKULL_DIR, FACE_DIR,
    augment=False,
    attribute_dropout=0.0,
)

print(f"[DEBUG] Train samples : {len(train_dataset)}")
print(f"[DEBUG] Val samples   : {len(val_dataset)}")

train_loader = DataLoader(
    train_dataset,
    num_workers=4,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True,
    persistent_workers=True
)
val_loader = DataLoader(
    val_dataset,
    num_workers=4,
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    persistent_workers=True
)
print("[DEBUG] DataLoaders created OK.")


# ─── CALLBACKS ──────────────────────────────────────────────────────────────
logger = ImageLogger(batch_frequency=LOG_FREQ)

# Save every 10 epochs + always keep last.ckpt updated
checkpoint_every = pl.callbacks.ModelCheckpoint(
    dirpath=CKPT_DIR,
    every_n_epochs=10,
    save_top_k=-1,
    save_last=True,
    filename='epoch_{epoch:03d}'
)

# Save best checkpoint by validation identity loss
checkpoint_best = pl.callbacks.ModelCheckpoint(
    dirpath=CKPT_DIR,
    save_top_k=1,
    monitor='val_loss_identity',
    mode='min',
    filename='best_{epoch:03d}'
)


# ─── AUTO RESUME FROM LAST CHECKPOINT ───────────────────────────────────────
resume_ckpt = None
os.makedirs(CKPT_DIR, exist_ok=True)

last_ckpt = os.path.join(CKPT_DIR, 'last.ckpt')
if os.path.exists(last_ckpt):
    resume_ckpt = last_ckpt
    print(f"[INFO] Resuming from last checkpoint: {resume_ckpt}")
else:
    ckpts = sorted([
        f for f in os.listdir(CKPT_DIR)
        if f.startswith('epoch_') and f.endswith('.ckpt')
    ])
    if ckpts:
        resume_ckpt = os.path.join(CKPT_DIR, ckpts[-1])
        print(f"[INFO] Resuming from: {resume_ckpt}")
    else:
        print("[INFO] No checkpoint found — starting fresh.")


# ─── TRAINER ────────────────────────────────────────────────────────────────
trainer = pl.Trainer(
    devices=[0],
    accelerator='gpu',
    max_epochs=MAX_EPOCHS,
    precision=16,
    callbacks=[checkpoint_every, checkpoint_best, logger],
    log_every_n_steps=1,
    check_val_every_n_epoch=10,
)

print(f"[INFO] Training for {MAX_EPOCHS} epochs.")
print(f"[INFO] Checkpoints will be saved to: {CKPT_DIR}")
print("[INFO] Stop anytime and re-run — training resumes automatically.")
print("[INFO] Starting training...")

trainer.fit(model, train_loader, val_loader, ckpt_path=resume_ckpt)

print("[DONE] Training complete.")
print(f"[INFO] Best checkpoint : {CKPT_DIR}/best_*.ckpt")
print(f"[INFO] Last checkpoint : {CKPT_DIR}/last.ckpt")
print(f"\nNext step:")
print(f"  conda run -p /DATA/Naresh_37/envs/diffusion \\")
print(f"    python {PROJECT_ROOT / 'step4_inference.py'} \\")
print(f"    --ckpt {CKPT_DIR}/last.ckpt")