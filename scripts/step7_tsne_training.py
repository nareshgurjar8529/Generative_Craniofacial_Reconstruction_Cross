import os
import glob
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import re
import subprocess
import sys
import ssl
import argparse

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
    print("[INFO] Installing required dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "matplotlib", "seaborn", "facenet-pytorch"])
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    import seaborn as sns
    from facenet_pytorch import InceptionResnetV1

# --- ARGUMENTS ---
parser = argparse.ArgumentParser()
parser.add_argument('--reduction', type=str, default='tsne', choices=['tsne', 'pca'], 
                    help="Dimensionality reduction algorithm to use.")
parser.add_argument('--perplexity', type=int, default=5, 
                    help="Perplexity parameter for t-SNE (default: 5 because of 8 samples per grid).")
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Initializing Training Progression Visualizer on {device}...")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Check for lightning_logs or lighting_logs
LOG_DIR = os.path.join(BASE_DIR, 'lightning_logs/image_log/train')
if not os.path.exists(LOG_DIR):
    LOG_DIR = os.path.join(BASE_DIR, 'lighting_logs/image_log/train')

OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'training_progression_tsne')
os.makedirs(OUT_DIR, exist_ok=True)

# Find all training grid images
grid_files = glob.glob(os.path.join(LOG_DIR, "gs-*.png"))

if not grid_files:
    print(f"[ERROR] No grid images found in {LOG_DIR}!")
    sys.exit(1)

# Parse epoch numbers and sort
parsed_files = []
for fpath in grid_files:
    fname = os.path.basename(fpath)
    match = re.search(r'e-(\d+)_', fname)
    if match:
        epoch = int(match.group(1))
        parsed_files.append((epoch, fpath))
    else:
        parsed_files.append((999999, fpath))

# Sort by epoch ascending
parsed_files.sort(key=lambda x: x[0])

# Select exactly 6 representative epochs in ascending order
num_files = len(parsed_files)
if num_files <= 6:
    selected_files = parsed_files
else:
    # Select 6 evenly spaced files from first to last
    indices = np.round(np.linspace(0, num_files - 1, 6)).astype(int)
    selected_files = [parsed_files[idx] for idx in indices]

print("\n" + "=" * 55)
print(f" SELECTED {len(selected_files)} EPOCHS FOR GRID VISUALIZATION:")
for epoch, fpath in selected_files:
    print(f"  - Epoch {epoch:03}: {os.path.basename(fpath)}")
print("=" * 55)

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

def get_embedding(img_crop):
    tensor = torch.tensor(np.array(img_crop)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    tensor = F.interpolate(tensor, size=(160, 160), mode='bilinear')
    tensor = tensor.to(device)
    tensor = (tensor - 0.5) * 2.0 
    with torch.no_grad():
        emb = model_arcface(tensor)
    return emb.cpu().numpy()[0]

# Setup matplotlib figure for 2x3 grid
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()
sns.set_theme(style="whitegrid")

for idx, (epoch, fpath) in enumerate(selected_files):
    ax = axes[idx]
    print(f"  [Processing] Subplot {idx+1}/6: Epoch {epoch:03}...")
    
    img = Image.open(fpath).convert('RGB')
    W, H = img.size
    
    cell_w = W // 4
    cell_h = H // 4
    
    # Apply a 5% margin buffer to avoid slicing any white/black grid boundary lines
    mx = int(cell_w * 0.05)
    my = int(cell_h * 0.05)
    
    embeddings = []
    labels = []
    
    # Extract the 4 distinct columns (Identities)
    for i in range(4):
        # Top Row (Real Face)
        box_real = (i*cell_w + mx, 0*cell_h + my, (i+1)*cell_w - mx, 1*cell_h - my)
        img_real = img.crop(box_real)
        
        # Bottom Row (Generated Face)
        box_gen = (i*cell_w + mx, 3*cell_h + my, (i+1)*cell_w - mx, 4*cell_h - my)
        img_gen = img.crop(box_gen)
        
        embeddings.append(get_embedding(img_real))
        labels.append("Real Target Face")
        
        embeddings.append(get_embedding(img_gen))
        labels.append("AI Generated Face")
        
    embeddings = np.array(embeddings)
    
    # Dimensionality Reduction
    if args.reduction == 'tsne':
        perp = min(args.perplexity, len(embeddings) - 1)
        reducer = TSNE(n_components=2, perplexity=perp, random_state=42)
    else:
        reducer = PCA(n_components=2, random_state=42)
        
    embeddings_2d = reducer.fit_transform(embeddings)
    
    # Plot on its respective subplot ax
    palette = {"Real Target Face": "blue", "AI Generated Face": "red"}
    
    # Custom scatter plot for high quality representation
    for label_type, color in palette.items():
        mask = np.array(labels) == label_type
        ax.scatter(
            embeddings_2d[mask, 0], 
            embeddings_2d[mask, 1],
            c=color,
            label=label_type if idx == 0 else "", # only add legend label on first subplot to prevent duplication
            s=120, alpha=0.9, edgecolor="k", linewidth=1.2
        )
        
    # Connect paired identities
    for i in range(4):
        idx_r = i * 2
        idx_g = i * 2 + 1
        ax.plot(
            [embeddings_2d[idx_r, 0], embeddings_2d[idx_g, 0]], 
            [embeddings_2d[idx_r, 1], embeddings_2d[idx_g, 1]], 
            'k--', alpha=0.5, linewidth=1.5
        )
        
        # Identity labels offset slightly
        offset_y = (embeddings_2d[idx_r, 1] + embeddings_2d[idx_g, 1]) / 2
        offset_x = (embeddings_2d[idx_r, 0] + embeddings_2d[idx_g, 0]) / 2
        ax.annotate(
            f"Identity {i+1}", 
            (offset_x, offset_y), 
            textcoords="offset points", 
            xytext=(0, 6), 
            ha='center', 
            fontsize=8, 
            alpha=0.7,
            weight='bold'
        )
        
    ax.set_title(f'Progression at Epoch {epoch:03}: Mathematical Distance', fontsize=12, pad=8, weight='bold')
    ax.set_xlabel(f'{args.reduction.upper()} Projected Dimension 1', fontsize=9)
    ax.set_ylabel(f'{args.reduction.upper()} Projected Dimension 2', fontsize=9)

# If we have empty subplots (e.g. fewer than 6 epochs), hide them
for idx in range(len(selected_files), len(axes)):
    axes[idx].axis('off')

# Single legend for the entire figure at the top or bottom
fig.legend(["Real Target Face", "AI Generated Face"], loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=2, fontsize=12)

plt.suptitle(f't-SNE Plot of Embeddings During Training at Different Epochs ({args.reduction.upper()})', fontsize=18, y=0.99, weight='bold')
plt.tight_layout(rect=[0, 0.03, 1, 0.94])

# Save the grid image
out_grid_path = os.path.join(OUT_DIR, f'training_progression_grid_{args.reduction}.png')
plt.savefig(out_grid_path, dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "=" * 55)
print(f"[SUCCESS] Grid visualization image generated successfully!")
print(f"Saved to: {out_grid_path}")
print("=" * 55)
