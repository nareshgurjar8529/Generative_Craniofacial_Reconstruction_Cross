#!/bin/bash

# Array of checkpoints to evaluate
CKPTS=(
    "best_epoch=229.ckpt"
    "last.ckpt"
    "epoch_epoch=289.ckpt"
    "epoch_epoch=149.ckpt"
)

# Array of output folder names (must match the order above)
OUTDIRS=(
    "outputs_ep229"
    "outputs_last"
    "outputs_ep289"
    "outputs_ep149"
)

# Loop through each checkpoint
for i in ${!CKPTS[@]}; do
    ckpt=${CKPTS[$i]}
    outdir=${OUTDIRS[$i]}
    
    echo ""
    echo "=========================================================="
    echo "🚀 STARTING RUN FOR CHECKPOINT: $ckpt"
    echo "=========================================================="
    
    # 1. Run Inference
    echo "[1/2] Running Inference..."
    python scripts/step4_inference.py --ckpt checkpoints/$ckpt --out_dir $outdir
    
    # 2. Run Evaluation
    echo "[2/2] Running Evaluation..."
    python scripts/step5_evaluate.py \
        --gen_dir $outdir/generated_Images \
        --real_dir $outdir/test_images \
        --out_dir $outdir
        
    echo "✅ Completed $ckpt. Results are in $outdir/"
done

echo ""
echo "🎉 ALL CHECKPOINTS COMPLETED!"
