#!/bin/bash
# STEP 2: Download Realistic Vision V5 weights
# Run from inside /DATA/Naresh_37/realistic_vision_12/
# Usage: bash step2_download_weights.sh

set -e
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "========================================"
echo " Realistic Vision V5 Weight Setup"
echo "========================================"

mkdir -p ./models

# ── 1. Download safetensors ───────────────────────────────────────────────────
RV5_SF="./models/realisticVisionV5.safetensors"
if [ -f "$RV5_SF" ]; then
    echo "[SKIP] Already downloaded: $RV5_SF"
else
    echo "[DOWNLOAD] Downloading Realistic Vision V5 (~2GB)..."
    conda run -p /DATA/Naresh_37/envs/diffusion \
        python -c "
from huggingface_hub import hf_hub_download
import shutil
path = hf_hub_download(
    repo_id='SG161222/Realistic_Vision_V5.1_noVAE',
    filename='Realistic_Vision_V5.1.safetensors',
    cache_dir='./models/hf_cache'
)
shutil.copy(path, './models/realisticVisionV5.safetensors')
print('Downloaded.')
"
    echo "[OK] Downloaded: $RV5_SF"
fi

# ── 2. Convert safetensors → ckpt ────────────────────────────────────────────
RV5_CKPT="./models/realisticVisionV5.ckpt"
if [ -f "$RV5_CKPT" ]; then
    echo "[SKIP] Already converted: $RV5_CKPT"
else
    echo "[CONVERT] Converting safetensors to ckpt..."
    conda run -p /DATA/Naresh_37/envs/diffusion \
        python -c "
from safetensors.torch import load_file
import torch
sd = load_file('./models/realisticVisionV5.safetensors')
torch.save({'state_dict': sd}, './models/realisticVisionV5.ckpt')
print('Converted.')
"
    echo "[OK] Converted: $RV5_CKPT"
fi

# ── 3. Download cldm_v15.yaml if missing ─────────────────────────────────────
YAML_FILE="./models/cldm_v15.yaml"
if [ ! -f "$YAML_FILE" ]; then
    echo "[DOWNLOAD] Downloading cldm_v15.yaml..."
    wget -qO "$YAML_FILE" "https://raw.githubusercontent.com/lllyasviel/ControlNet/main/models/cldm_v15.yaml"
    echo "[OK] Downloaded: $YAML_FILE"
fi

# ── 4. Removed tool download (now exists in scripts/tool_add_control.py) ───

# ── 5. Build ControlNet init ckpt ────────────────────────────────────────────
CTRL_CKPT="./models/control_rv5_ini.ckpt"
if [ -f "$CTRL_CKPT" ]; then
    echo "[SKIP] Already exists: $CTRL_CKPT"
else
    echo "[BUILD] Running tool_add_control.py..."
    conda run -p /DATA/Naresh_37/envs/diffusion \
        python ./scripts/tool_add_control.py \
        ./models/realisticVisionV5.ckpt \
        ./models/control_rv5_ini.ckpt
    echo "[OK] Created: $CTRL_CKPT"
fi


echo ""
echo "========================================"
echo " Summary"
echo "========================================"
echo "RV5 safetensors  : $([ -f $RV5_SF    ] && echo OK || echo MISSING)"
echo "RV5 ckpt         : $([ -f $RV5_CKPT  ] && echo OK || echo MISSING)"
echo "Control init ckpt: $([ -f $CTRL_CKPT ] && echo OK || echo MISSING)"
echo ""
echo "[NOTE] PiPNet removed. Identity loss = ArcFace (VGGFace2) + LPIPS (auto-downloaded at training start)."
echo ""
echo "Next: conda run -p /DATA/Naresh_37/envs/diffusion python step3_train.py"
