import os
import json
import csv
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import subprocess
import sys
import ssl
import argparse
from pathlib import Path

# Fix for SSL certificate verification error during weight download
ssl._create_default_https_context = ssl._create_unverified_context

# --- DEPENDENCY AUTO-INSTALLER ---
try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    import seaborn as sns
    from facenet_pytorch import InceptionResnetV1
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "matplotlib", "seaborn", "facenet-pytorch"])
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    import seaborn as sns
    from facenet_pytorch import InceptionResnetV1

# --- ARGUMENTS ---
parser = argparse.ArgumentParser()
parser.add_argument('--mode', type=str, default='full', choices=['full', 'pairs'], 
                    help="Visualization mode: 'full' for full Train vs Test vs Generated distributions, 'pairs' for connected pairs.")
parser.add_argument('--out_dir', type=str, default='outputs_best', 
                    help="Directory containing the evaluation outputs (e.g. outputs_best).")
parser.add_argument('--reduction', type=str, default='tsne', choices=['tsne', 'pca'], 
                    help="Dimensionality reduction algorithm to use.")
parser.add_argument('--perplexity', type=int, default=30, 
                    help="Perplexity parameter for t-SNE.")
parser.add_argument('--num_best', type=int, default=6, 
                    help="Number of best-performing test images to plot.")
parser.add_argument('--no_train', action='store_true',
                    help="Do not load/plot training images background.")
parser.add_argument('--out_name', type=str, default=None,
                    help="Custom filename for the output plot (e.g. tsne_test.png).")
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Initializing Visualizer on {device}...")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / args.out_dir
GEN_FACES = OUT_DIR / 'generated_Images'

# Resolve paths of splits JSON files
if (PROJECT_ROOT / "data" / "splits" / "test.json").exists():
    TEST_JSON = PROJECT_ROOT / "data" / "splits" / "test.json"
    TRAIN_JSON = PROJECT_ROOT / "data" / "splits" / "train.json"
else:
    TEST_JSON = PROJECT_ROOT / "data" / "no_hair_split_data" / "test.json"
    TRAIN_JSON = PROJECT_ROOT / "data" / "no_hair_split_data" / "train.json"

def resolve_path(p, project_root):
    path_obj = Path(p)
    if path_obj.exists():
        return path_obj
    parts = path_obj.parts
    if "updt_dataset_project_on_my_pipeline" in parts:
        idx = parts.index("updt_dataset_project_on_my_pipeline")
        rel_path = Path(*parts[idx+1:])
        resolved = project_root / rel_path
        if resolved.exists():
            return resolved
    elif "iccr_baseline" in parts:
        idx = parts.index("iccr_baseline")
        rel_path = Path(*parts[idx+1:])
        resolved = project_root / rel_path
        if resolved.exists():
            return resolved
    elif "update_cross" in parts:
        idx = parts.index("update_cross")
        rel_path = Path(*parts[idx+1:])
        resolved = project_root / rel_path
        if resolved.exists():
            return resolved
    p_str = str(p)
    if p_str.startswith("/DATA/Naresh/"):
        p_str = p_str.replace("/DATA/Naresh/", "/DATA/Naresh_37/")
        resolved2 = Path(p_str)
        if resolved2.exists():
            return resolved2
            
    # Try local craniofacial directory matching subject_*
    try:
        sub_idx = next(i for i, part in enumerate(parts) if part.startswith("subject_"))
        local_resolved = project_root / "data" / "paired" / "craniofacial" / Path(*parts[sub_idx:])
        if local_resolved.exists():
            return local_resolved
    except StopIteration:
        pass
        
    return path_obj

def get_rel_stem(p_str):
    p = Path(p_str)
    parts = p.parts
    try:
        sub_idx = next(i for i, part in enumerate(parts) if part.startswith("subject_"))
        return os.path.join(*parts[sub_idx:]).replace(".png", "").replace(".jpg", "")
    except StopIteration:
        return p.stem

# Load the ArcFace model with GPU out-of-memory fallback
try:
    model_arcface = InceptionResnetV1(pretrained='vggface2').eval().to(device)
except RuntimeError as e:
    if 'CUDA error' in str(e) or 'out of memory' in str(e):
        print(f"[WARNING] GPU CUDA error or Out of Memory. Falling back to CPU...")
        device = torch.device('cpu')
        model_arcface = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    else:
        raise e

def get_embedding(path):
    img = Image.open(path).convert('RGB')
    tensor = torch.tensor(np.array(img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    tensor = F.interpolate(tensor, size=(160, 160), mode='bilinear')
    tensor = tensor.to(device)
    tensor = (tensor - 0.5) * 2.0 
    
    with torch.no_grad():
        emb = model_arcface(tensor)
    return emb.cpu().numpy()[0]

embeddings = []
labels = []

if args.mode == 'full':
    print("\n" + "=" * 55)
    print(" LOADING DATASETS AND SELECTING BEST GENERATED IMAGES")
    print("=" * 55)
    
    # 1. Load Train Real paths (deduplicated)
    train_paths = []
    seen_train = set()
    if not args.no_train:
        if TRAIN_JSON.exists():
            with open(TRAIN_JSON, 'rt') as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        p = resolve_path(item["target"], PROJECT_ROOT)
                        p_str = str(p).replace("\\", "/")
                        if p.exists() and p_str not in seen_train:
                            seen_train.add(p_str)
                            train_paths.append(p)
        print(f"  Found {len(train_paths)} unique Train target faces.")

    # 2. Parse per_image_metrics.csv to select the best num_best images based on LPIPS
    csv_path = OUT_DIR / "per_image_metrics.csv"
    if not csv_path.exists():
        print(f"[ERROR] {csv_path} does not exist. Please run step5_evaluate.py first.")
        sys.exit(1)
        
    best_entries = []
    seen_stems = set()
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            lpips_val = float(row['lpips'])
            target_path = row['filename']
            stem = get_rel_stem(target_path)
            
            gen_p = GEN_FACES / f"{stem}.png"
            real_p = resolve_path(target_path, PROJECT_ROOT)
            
            if real_p.exists() and gen_p.exists() and stem not in seen_stems:
                seen_stems.add(stem)
                best_entries.append({
                    'real_path': real_p,
                    'gen_path': gen_p,
                    'lpips': lpips_val
                })
                
    best_entries.sort(key=lambda x: x['lpips'])
    best_selected = best_entries[:args.num_best]
    print(f"  Selected top {len(best_selected)} test images with lowest LPIPS scores:")
    for idx, item in enumerate(best_selected):
        print(f"    {idx+1}. {item['real_path'].name} (LPIPS: {item['lpips']:.4f})")

    # 3. Extract Embeddings
    print("\n" + "=" * 55)
    print(" EXTRACTING ARCFACE EMBEDDINGS (512-dim)")
    print("=" * 55)

    if not args.no_train:
        print(f"[INFO] Extracting Train Real embeddings ({len(train_paths)})...")
        for idx, p in enumerate(train_paths):
            embeddings.append(get_embedding(p))
            labels.append("Train Real")
            if (idx + 1) % 100 == 0 or (idx + 1) == len(train_paths):
                print(f"  Extracted Train: {idx + 1}/{len(train_paths)}")

    print(f"[INFO] Extracting Best {len(best_selected)} Test Real embeddings...")
    for item in best_selected:
        embeddings.append(get_embedding(item['real_path']))
        labels.append("Test Real (Best)")

    print(f"[INFO] Extracting Best {len(best_selected)} Test AI-Generated embeddings...")
    for item in best_selected:
        embeddings.append(get_embedding(item['gen_path']))
        labels.append("Test AI-Generated (Best)")

    embeddings = np.array(embeddings)

else:
    # pairs mode (legacy 5-pair visualization with connecting lines)
    print("\n" + "=" * 55)
    print(" RUNNING IN PAIRS MODE (5 Connected Pairs)")
    print("=" * 55)

    with open(TEST_JSON, 'rt') as f:
        test_entries = [json.loads(line) for line in f if line.strip()]
    
    seen_test = set()
    test_real_paths = []
    test_gen_paths = []
    for entry in test_entries:
        p = resolve_path(entry["target"], PROJECT_ROOT)
        p_str = str(p).replace("\\", "/")
        if p.exists() and p_str not in seen_test:
            seen_test.add(p_str)
            stem = get_rel_stem(entry["target"])
            gen_p = GEN_FACES / f"{stem}.png"
            if gen_p.exists():
                test_real_paths.append(p)
                test_gen_paths.append(gen_p)
                if len(test_real_paths) == 5:
                    break

    print(f"  Found {len(test_real_paths)} pairs for visualization.")
    
    print("[INFO] Extracting embeddings...")
    for p in test_real_paths:
        embeddings.append(get_embedding(p))
        labels.append("Real Target Face")

    for p in test_gen_paths:
        embeddings.append(get_embedding(p))
        labels.append("AI Generated Face")

    embeddings = np.array(embeddings)

# --- DIMENSIONALITY REDUCTION ---
print("\n" + "=" * 55)
print(f" RUNNING DIMENSIONALITY REDUCTION ({args.reduction.upper()})")
print("=" * 55)

if args.reduction == 'tsne':
    perp = min(args.perplexity, len(embeddings) - 1)
    print(f"[INFO] Running t-SNE with perplexity={perp}...")
    reducer = TSNE(n_components=2, perplexity=perp, random_state=42)
else:
    print("[INFO] Running PCA...")
    reducer = PCA(n_components=2, random_state=42)

embeddings_2d = reducer.fit_transform(embeddings)

# --- PLOTTING ---
print("\n" + "=" * 55)
print(" PLOTTING GRAPHIC")
print("=" * 55)

plt.figure(figsize=(11, 9))
sns.set_theme(style="whitegrid")

if args.mode == 'full':
    # Indices helper
    num_train = len(train_paths)
    num_best = len(best_selected)
    
    if args.no_train:
        test_real_2d = embeddings_2d[:num_best]
        test_gen_2d = embeddings_2d[num_best:]
    else:
        train_2d = embeddings_2d[:num_train]
        test_real_2d = embeddings_2d[num_train : num_train + num_best]
        test_gen_2d = embeddings_2d[num_train + num_best :]
        
        # Plot Train Real as background cloud
        plt.scatter(
            train_2d[:, 0], train_2d[:, 1],
            c="#10B981", label="Train Real",
            s=35, alpha=0.35, edgecolors="none"
        )
    
    # Plot Test Real
    plt.scatter(
        test_real_2d[:, 0], test_real_2d[:, 1],
        c="#3B82F6", label="Test Real",
        s=120, alpha=0.9, edgecolors="k", linewidths=1.2
    )
    
    # Plot Test AI-Generated
    plt.scatter(
        test_gen_2d[:, 0], test_gen_2d[:, 1],
        c="#EF4444", label="Test AI-Generated",
        s=120, alpha=0.9, edgecolors="k", linewidths=1.2
    )
    
    # Connect matching pairs with dashed lines
    for i in range(num_best):
        plt.plot(
            [test_real_2d[i, 0], test_gen_2d[i, 0]],
            [test_real_2d[i, 1], test_gen_2d[i, 1]],
            'k--', alpha=0.6, linewidth=1.5
        )
        
    title_suffix = "" if args.no_train else " (Train vs Test Pairs)"
    plt.title(f'Embedding Space {args.reduction.upper()} Distribution{title_suffix}', fontsize=16, pad=15)
    plt.xlabel(f'{args.reduction.upper()} Dimension 1', fontsize=12)
    plt.ylabel(f'{args.reduction.upper()} Dimension 2', fontsize=12)
    plt.legend(title='Category', fontsize='11', loc='best')
    
    if args.out_name:
        out_plot = OUT_DIR / args.out_name
    else:
        out_name = f'{args.reduction}_test.png' if args.no_train else f'{args.reduction}_train_test.png'
        out_plot = OUT_DIR / out_name
else:
    palette = {
        "Real Target Face": "blue",
        "AI Generated Face": "red"
    }
    sns.scatterplot(
        x=embeddings_2d[:, 0], 
        y=embeddings_2d[:, 1],
        hue=labels,
        palette=palette,
        s=120,
        alpha=0.9,
        edgecolor="k",
        linewidth=1.2
    )
    
    N = len(test_real_paths)
    for i in range(N):
        idx_real = i
        idx_gen  = N + i
        plt.plot([embeddings_2d[idx_real, 0], embeddings_2d[idx_gen, 0]], 
                 [embeddings_2d[idx_real, 1], embeddings_2d[idx_gen, 1]], 
                 'k--', alpha=0.4, linewidth=1.5)
                 
    plt.title(f'Connected Pair Identity embedding Distance ({args.reduction.upper()})', fontsize=16, pad=15)
    plt.xlabel(f'{args.reduction.upper()} Dimension 1', fontsize=12)
    plt.ylabel(f'{args.reduction.upper()} Dimension 2', fontsize=12)
    plt.legend(title='Identity Status', fontsize='11', loc='best')
    
    if args.out_name:
        out_plot = OUT_DIR / args.out_name
    else:
        out_plot = OUT_DIR / f'tsne_test_pairs_{args.reduction}.png'

plt.savefig(out_plot, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n[SUCCESS] Plot saved to: {out_plot}")
print("=" * 55)
