"""
STEP 4: Generate faces from test skulls using fine-tuned ControlNet checkpoint.

Run from the repository root:
  conda run -p /DATA/Naresh/envs/diffusion python step4_inference.py \
      --ckpt auto_identity
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

import argparse
import os
import json
import torch
import cv2
import numpy as np
import einops
from PIL import Image, ImageEnhance, ImageFilter
from pytorch_lightning import seed_everything

from muti_control.my_control_net import MyControlNet
from cldm.model import load_state_dict
from cldm.ddim_hacked import DDIMSampler

# ─── ARGS ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument(
    '--ckpt',
    type=str,
    default='auto_identity',
    help=(
        "Checkpoint path, or one of: auto_identity, auto_g_loss, last. "
        "auto_identity selects the epoch with the lowest logged loss_identity."
    ),
)
parser.add_argument(
    '--ckpt_strategy',
    type=str,
    default='min_row',
    choices=['min_row', 'avg_epoch'],
    help=(
        "How auto checkpoints are selected from valid_loss.json. "
        "min_row reproduces the epoch-289 selection; avg_epoch averages each epoch."
    ),
)
parser.add_argument('--device',     type=str,   default='cuda:0')
parser.add_argument('--ddim_steps', type=int,   default=50)
parser.add_argument('--seed',       type=int,   default=17027)
parser.add_argument('--cfg_scale',  type=float, default=4.0)
parser.add_argument('--batch_size', type=int,   default=16, help="Batch size for generation.")
parser.add_argument('--out_dir',    type=str,   default='outputs', help="Output folder name inside project root.")
args = parser.parse_args()

DEVICE  = args.device
OUTPUT_DIR = PROJECT_ROOT / args.out_dir
GEN_DIR  = OUTPUT_DIR / 'generated_Images'
REAL_DIR = OUTPUT_DIR / 'test_images'
os.makedirs(GEN_DIR,  exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)

SD_FILE = str(PROJECT_ROOT / 'models' / 'control_rv5_ini.ckpt')
TEST_JSON = PROJECT_ROOT / 'data' / 'splits' / 'test.json'
SKULL_DIR = PROJECT_ROOT / 'data' / 'paired' / 'skulls'
FACE_DIR = PROJECT_ROOT / 'data' / 'paired' / 'craniofacial'
CKPT_DIR = PROJECT_ROOT / "checkpoints"
VALID_LOSS_JSON = PROJECT_ROOT / 'lightning_logs' / 'image_log' / 'valid_loss.json'


def checkpoint_for_epoch(epoch):
    candidates = [
        CKPT_DIR / f'epoch_epoch={epoch:03d}.ckpt',
        CKPT_DIR / f'epoch_epoch={epoch}.ckpt',
        CKPT_DIR / f'epoch_{epoch:03d}.ckpt',
        CKPT_DIR / f'epoch_{epoch}.ckpt',
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f'Best epoch from logs is {epoch}, but no matching checkpoint was found in {CKPT_DIR}'
    )


def select_checkpoint_from_log(metric_name):
    if not VALID_LOSS_JSON.exists():
        raise FileNotFoundError(f'Cannot auto-select checkpoint; missing {VALID_LOSS_JSON}')

    rows = []
    with open(VALID_LOSS_JSON, 'rt') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if metric_name in item and 'epoch' in item:
                rows.append((int(item['epoch']), float(item[metric_name])))

    if not rows:
        raise ValueError(f'No metric {metric_name!r} found in {VALID_LOSS_JSON}')

    if args.ckpt_strategy == 'avg_epoch':
        grouped = {}
        for epoch, value in rows:
            grouped.setdefault(epoch, []).append(value)
        epoch, value = min(
            ((epoch, sum(values) / len(values)) for epoch, values in grouped.items()),
            key=lambda item: item[1],
        )
        label = f'lowest average {metric_name}'
    else:
        epoch, value = min(rows, key=lambda item: item[1])
        label = f'lowest single-row {metric_name}'

    ckpt = checkpoint_for_epoch(epoch)
    print(f"[INFO] Auto-selected {ckpt} ({label}: {value:.6f} at epoch {epoch})")
    return str(ckpt)


def resolve_checkpoint(ckpt_arg):
    if ckpt_arg == 'auto_identity':
        return select_checkpoint_from_log('loss_identity')
    if ckpt_arg == 'auto_g_loss':
        return select_checkpoint_from_log('G_loss')
    if ckpt_arg == 'last':
        return str(CKPT_DIR / 'last.ckpt')
    return ckpt_arg


args.ckpt = resolve_checkpoint(args.ckpt)

# ─── ENHANCEMENT FUNCTIONS ────────────────────────────────────────────────────
def image_to_float(img):
    return np.asarray(img).astype(np.float32) / 255.0

def float_to_image(arr):
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")

def channel_stats(arr):
    flat = arr.reshape(-1, 3)
    return flat.mean(axis=0), flat.std(axis=0) + 1e-6

def collect_dataset_stats(paths):
    means = []
    stds = []
    for path in paths:
        arr = image_to_float(Image.open(path).convert("RGB"))
        mean, std = channel_stats(arr)
        means.append(mean)
        stds.append(std)
    return np.mean(means, axis=0), np.mean(stds, axis=0)

def mean_std_match(src, target_mean, target_std):
    src_mean, src_std = channel_stats(src)
    matched = (src - src_mean) / src_std
    matched = matched * target_std + target_mean
    return np.clip(matched, 0.0, 1.0)

def apply_final_tone(img, brightness=1.03, contrast=1.04, sharpness=1.05):
    if brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    if sharpness != 1.0:
        img = ImageEnhance.Sharpness(img).enhance(sharpness)
    return img

# ─── LOAD MODEL ───────────────────────────────────────────────────────────────
print(f"[INFO] Loading ControlNet model from checkpoint: {args.ckpt}")
controlnet_model = MyControlNet(
    bs=args.batch_size,
    use_identity_loss=True,
    sd_file=SD_FILE,
)
sd = load_state_dict(args.ckpt, location=DEVICE)
new_sd = {}
for k, v in sd.items():
    if k.startswith("generator.cond_stage_model.transformer.") and not k.startswith("generator.cond_stage_model.transformer.text_model."):
        new_k = k.replace("generator.cond_stage_model.transformer.", "generator.cond_stage_model.transformer.text_model.")
        new_sd[new_k] = v
    else:
        new_sd[k] = v
controlnet_model.load_state_dict(new_sd, strict=False)
controlnet_model = controlnet_model.to(DEVICE)
controlnet_model.eval()
print("[INFO] Model loaded successfully.")


# ─── SKULL LOADER ─────────────────────────────────────────────────────────────
def load_skull(path, size=256):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = (img.astype(np.float32) / 127.5) - 1.0          # → [-1, 1]
    t   = torch.tensor(img).unsqueeze(0)                   # (1, H, W, C)
    t   = einops.rearrange(t, 'b h w c -> b c h w').to(DEVICE)  # (1, 3, H, W)
    return t.contiguous().float()


# ─── GENERATE ─────────────────────────────────────────────────────────────────
def generate(skull_tensor, prompt_list, negative_prompt_list):
    B = skull_tensor.shape[0]
    cld = controlnet_model.generator
    cld.control_scales = [1.0] * 13
    ddim   = DDIMSampler(controlnet_model)
    
    # Calculate latent shape dynamically (SD v1.5 VAE uses 8x downsampling)
    _, _, H, W = skull_tensor.shape
    shape = (4, H // 8, W // 8)
    with torch.no_grad():
        cond   = {"c_concat":   [skull_tensor],
                  "c_crossattn": [cld.get_learned_conditioning(prompt_list)]}
        uncond = {"c_concat":   [skull_tensor],
                  "c_crossattn": [cld.get_learned_conditioning(negative_prompt_list)]}
        samples, _ = ddim.sample(
            args.ddim_steps, B, shape, cond,
            verbose=False, eta=1.0,
            unconditional_guidance_scale=args.cfg_scale,
            unconditional_conditioning=uncond
        )
        x = cld.decode_first_stage(samples)
        x = torch.clamp(x, -1., 1.)
        x = x.detach().cpu().permute(0, 2, 3, 1).numpy()
        x = (((x + 1.0) / 2.0) * 255).astype(np.uint8)
    return x


# ─── RUN INFERENCE ────────────────────────────────────────────────────────────
with open(TEST_JSON, 'rt') as f:
    test_entries = [json.loads(line) for line in f if line.strip()]

print("[INFO] Collecting target style stats from real images for enhancement...")
real_paths = [FACE_DIR / entry["target"] for entry in test_entries]
target_mean, target_std = collect_dataset_stats(real_paths)

print("[INFO] Checking for existing generated images to skip...")
pending_entries = []
for entry in test_entries:
    target = entry["target"]
    if target.startswith('/'):
        parts = Path(target).parts
        try:
            sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
            rel_stem = os.path.join(*parts[sub_idx:]).replace('.png', '')
        except StopIteration:
            rel_stem = Path(target).stem
    else:
        rel_stem = target.replace('.png', '')

    gen_out_path = os.path.join(GEN_DIR, f'{rel_stem}.png')
    real_out_path = os.path.join(REAL_DIR, f'{rel_stem}.png')
    
    if not os.path.exists(gen_out_path) or not os.path.exists(real_out_path):
        pending_entries.append(entry)

test_entries = pending_entries
print(f"[INFO] {len(test_entries)} images remaining to be generated.")

print(f"[INFO] Generating {len(test_entries)} images with batch size {args.batch_size}...")
seed_everything(args.seed)

for i in range(0, len(test_entries), args.batch_size):
    batch_entries = test_entries[i:i+args.batch_size]
    B = len(batch_entries)

    skull_paths = [SKULL_DIR / entry["source"] for entry in batch_entries]
    
    stems = []
    for entry in batch_entries:
        target = entry["target"]
        if target.startswith('/'):
            parts = Path(target).parts
            try:
                sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
                rel_stem = os.path.join(*parts[sub_idx:]).replace('.png', '')
            except StopIteration:
                rel_stem = Path(target).stem
        else:
            rel_stem = target.replace('.png', '')
        stems.append(rel_stem)

    prompts = [entry.get("prompt", "") for entry in batch_entries]
    neg_prompts = ["creepy eyes, distorted face, ugly, deformed, noisy, blurry, low contrast, oversaturated, bad anatomy, artifacts"] * B

    skull_tensors = [load_skull(str(p)) for p in skull_paths]
    skull_tensor = torch.cat(skull_tensors, dim=0)
    
    gen_faces = generate(skull_tensor, prompt_list=prompts, negative_prompt_list=neg_prompts)

    for j in range(B):
        stem = stems[j]
        face_path = FACE_DIR / batch_entries[j]["target"]
        gen_face = gen_faces[j]

        # No extra contrast enhancement (for better FID score)
        out_img = Image.fromarray(gen_face)

        gen_out_path = os.path.join(GEN_DIR, f'{stem}.png')
        real_out_path = os.path.join(REAL_DIR, f'{stem}.png')
        
        os.makedirs(os.path.dirname(gen_out_path), exist_ok=True)
        os.makedirs(os.path.dirname(real_out_path), exist_ok=True)

        out_img.save(gen_out_path)

        real_face = cv2.cvtColor(cv2.imread(str(face_path)), cv2.COLOR_BGR2RGB)
        Image.fromarray(real_face).save(real_out_path)

    print(f"  [{min(i+args.batch_size, len(test_entries))}/{len(test_entries)}] Done")

print(f"\n[DONE] Generated faces saved to: {GEN_DIR}")
print("Next step: conda run -p /DATA/Naresh/envs/diffusion python step5_evaluate.py")
