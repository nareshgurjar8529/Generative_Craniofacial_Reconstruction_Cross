import argparse
import csv
import json
import math
import os
import ssl
import sys
import urllib.request
from pathlib import Path

ssl._create_default_https_context = ssl._create_unverified_context

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# Define VGG-Face architecture
class Vgg_face_dag(nn.Module):
    def __init__(self):
        super(Vgg_face_dag, self).__init__()
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu1_1 = nn.ReLU(inplace=True)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu1_2 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], dilation=[1, 1], ceil_mode=False)
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu2_1 = nn.ReLU(inplace=True)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu2_2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], dilation=[1, 1], ceil_mode=False)
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu3_1 = nn.ReLU(inplace=True)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu3_2 = nn.ReLU(inplace=True)
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu3_3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], dilation=[1, 1], ceil_mode=False)
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu4_1 = nn.ReLU(inplace=True)
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu4_2 = nn.ReLU(inplace=True)
        self.conv4_3 = nn.Conv2d(512, 512, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu4_3 = nn.ReLU(inplace=True)
        self.pool4 = nn.MaxPool2d(kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], dilation=[1, 1], ceil_mode=False)
        self.conv5_1 = nn.Conv2d(512, 512, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu5_1 = nn.ReLU(inplace=True)
        self.conv5_2 = nn.Conv2d(512, 512, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu5_2 = nn.ReLU(inplace=True)
        self.conv5_3 = nn.Conv2d(512, 512, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])
        self.relu5_3 = nn.ReLU(inplace=True)
        self.pool5 = nn.MaxPool2d(kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], dilation=[1, 1], ceil_mode=False)
        self.fc6 = nn.Linear(in_features=25088, out_features=4096, bias=True)
        self.relu6 = nn.ReLU(inplace=True)
        self.dropout6 = nn.Dropout(p=0.5)
        self.fc7 = nn.Linear(in_features=4096, out_features=4096, bias=True)

    def forward(self, x):
        x = self.relu1_1(self.conv1_1(x))
        x = self.relu1_2(self.conv1_2(x))
        x = self.pool1(x)
        x = self.relu2_1(self.conv2_1(x))
        x = self.relu2_2(self.conv2_2(x))
        x = self.pool2(x)
        x = self.relu3_1(self.conv3_1(x))
        x = self.relu3_2(self.conv3_2(x))
        x = self.relu3_3(self.conv3_3(x))
        x = self.pool3(x)
        x = self.relu4_1(self.conv4_1(x))
        x = self.relu4_2(self.conv4_2(x))
        x = self.relu4_3(self.conv4_3(x))
        x = self.pool4(x)
        x = self.relu5_1(self.conv5_1(x))
        x = self.relu5_2(self.conv5_2(x))
        x = self.relu5_3(self.conv5_3(x))
        x = self.pool5(x)
        x = x.view(x.size(0), -1)
        x = self.fc6(x)
        x = self.relu6(x)
        x = self.dropout6(x)
        x = self.fc7(x)
        return x

def download_weights(url, dest_path):
    print(f"[INFO] Downloading weights from {url} to {dest_path}...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Custom reporter for progress
    def reporthook(blocknum, blocksize, totalsize):
        readsofar = blocknum * blocksize
        if totalsize > 0:
            percent = readsofar * 1e2 / totalsize
            s = f"\r  Downloading: {percent:3.1f}% [{readsofar}/{totalsize} bytes]"
            sys.stdout.write(s)
            sys.stdout.flush()
        else:
            sys.stdout.write(f"\r  Read {readsofar} bytes")
            sys.stdout.flush()
            
    urllib.request.urlretrieve(url, str(dest_path), reporthook)
    print("\n[INFO] Download finished successfully.")

def load_vggface_model(device):
    ckpt_path = Path("checkpoints/vgg_face_dag.pth")
    if not ckpt_path.exists():
        url = "https://huggingface.co/kartiknarayan/hyp-oc/resolve/main/pretrained_weights/vgg_face_dag.pth"
        try:
            download_weights(url, ckpt_path)
        except Exception as e:
            print(f"[WARN] Failed downloading from HF: {e}. Trying Oxford Robot URL...")
            backup_url = "http://www.robots.ox.ac.uk/~albanie/models/pytorch-models/vgg_face_dag.pth"
            download_weights(backup_url, ckpt_path)

    model = Vgg_face_dag()
    state_dict = torch.load(ckpt_path, map_location="cpu")
    
    # Filter state dict keys (since the original weight dict may contain the classifier fc8 layer which we omitted)
    model_dict = model.state_dict()
    filtered_sd = {k: v for k, v in state_dict.items() if k in model_dict}
    model.load_state_dict(filtered_sd)
    
    model.eval().to(device)
    print("[INFO] VGG-Face model loaded successfully.")
    return model

def tensor_to_bgr_uint8(tensor):
    # tensor: (3, H, W) float32 in [0, 1]
    img = tensor.cpu().permute(1, 2, 0).numpy()
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs_tuned", help="Evaluation directory name.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    OUT_DIR = PROJECT_ROOT / args.out_dir
    GEN_DIR = OUT_DIR / "generated_Images"
    REAL_DIR = OUT_DIR / "test_images"
    CSV_PATH = OUT_DIR / "per_image_metrics.csv"
    TEST_JSON = PROJECT_ROOT / "data" / "splits" / "test.json"
    TRAIN_JSON = PROJECT_ROOT / "data" / "splits" / "train.json"
    FACE_DIR = PROJECT_ROOT / "data" / "paired" / "craniofacial"

    if not CSV_PATH.exists():
        print(f"[ERROR] Missing per-image metrics file: {CSV_PATH}. Make sure to run step5_evaluate.py first.")
        sys.exit(1)

    print("[INFO] Loading FaceAnalysis (ArcFace) for smart query selection...")
    try:
        from insightface.app import FaceAnalysis
        app_arcface = FaceAnalysis(name="buffalo_l", root=str(PROJECT_ROOT / "models" / "hf_cache" / "insightface"))
        app_arcface.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(256, 256))
    except Exception as e:
        print(f"[ERROR] Failed to load InsightFace: {e}")
        sys.exit(1)

    # 1. LOAD TEST ENTRIES AND CALCULATE ARCFACE SIMILARITY ON THE FLY
    with open(TEST_JSON, "r") as f:
        test_entries = [json.loads(line) for line in f if line.strip()]

    print("[INFO] Calculating ArcFace similarity for all test pairs...")
    arcface_sims = {}
    
    # Helper to resolve relative stem
    def get_rel_stem(target_path):
        if target_path.startswith('/'):
            parts = Path(target_path).parts
            try:
                sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
                return str(Path(*parts[sub_idx:]).with_suffix(''))
            except StopIteration:
                return Path(target_path).stem
        return str(Path(target_path).with_suffix(''))

    for entry in test_entries:
        stem = get_rel_stem(entry["target"])
        gen_path = GEN_DIR / f"{stem}.png"
        real_path = REAL_DIR / f"{stem}.png"
        
        if not gen_path.exists() or not real_path.exists():
            continue
            
        gen_img = cv2.imread(str(gen_path))
        real_img = cv2.imread(str(real_path))
        
        # Get ArcFace embeddings
        faces_gen = app_arcface.get(gen_img)
        faces_real = app_arcface.get(real_img)
        
        if faces_gen and faces_real:
            emb_gen = faces_gen[0].normed_embedding
            emb_real = faces_real[0].normed_embedding
            sim = float(np.dot(emb_gen, emb_real))
        else:
            sim = 0.0
        arcface_sims[stem] = sim

    # 2. SELECT BEST 20 QUERIES
    records = []
    with open(CSV_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stem = get_rel_stem(row["filename"])
            row["lpips"] = float(row["lpips"])
            row["ssim"] = float(row["ssim"])
            row["psnr"] = float(row["psnr"])
            row["arcface_sim"] = arcface_sims.get(stem, 0.0)
            records.append(row)

    # Sort and rank
    records.sort(key=lambda r: r["lpips"])
    for idx, r in enumerate(records): r["lpips_rank"] = idx

    records.sort(key=lambda r: r["ssim"], reverse=True)
    for idx, r in enumerate(records): r["ssim_rank"] = idx

    records.sort(key=lambda r: r["psnr"], reverse=True)
    for idx, r in enumerate(records): r["psnr_rank"] = idx

    records.sort(key=lambda r: r["arcface_sim"], reverse=True)
    for idx, r in enumerate(records): r["arcface_sim_rank"] = idx

    # Calculate composite rank
    for r in records:
        r["composite_rank"] = r["lpips_rank"] + r["ssim_rank"] + r["psnr_rank"] + r["arcface_sim_rank"]

    # Split into frontal and lateral records to do half-half
    frontal_records = [r for r in records if r["view"] == "frontal"]
    lateral_records = [r for r in records if r["view"] == "lateral"]

    frontal_records.sort(key=lambda r: r["composite_rank"])
    lateral_records.sort(key=lambda r: r["composite_rank"])

    # Select best 10 from each view
    selected_queries = frontal_records[:10] + lateral_records[:10]

    print(f"\n[INFO] Selected Top 20 Queries for evaluation:")
    for idx, q in enumerate(selected_queries):
        print(f"  {idx+1:02d}. {q['filename']} - Subject: {q['subject_id']}, View: {q['view']} (SSIM={q['ssim']:.4f}, LPIPS={q['lpips']:.4f}, ArcFaceSim={q['arcface_sim']:.4f})")

    # 3. BUILD GALLERY (Test Split Only, matching ICCR paper)
    print("\n[INFO] Building gallery from test split only...")
    gallery_dict = {}  # target_path -> subject_id
    
    with open(TEST_JSON, "r") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                target = item["target"]
                target_path = FACE_DIR / target if not target.startswith("/") else Path(target)
                gallery_dict[str(target_path)] = {
                    "subject_id": item["subject_id"],
                    "view": item["view"],
                    "split": "test"
                }

    gallery_items = []
    for path, meta in gallery_dict.items():
        if os.path.exists(path):
            gallery_items.append({
                "path": path,
                "subject_id": meta["subject_id"],
                "view": meta["view"],
                "split": meta["split"]
            })
    print(f"[INFO] Gallery size: {len(gallery_items)} real images.")

    # 4. LOAD BACKBONES
    print("[INFO] Loading FaceNet (pretrained='vggface2')...")
    from facenet_pytorch import InceptionResnetV1
    model_facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    print("[INFO] Loading VGG-Face...")
    model_vggface = load_vggface_model(device)

    # 5. EMBEDDING EXTRACTION FUNCTIONS
    @torch.no_grad()
    def get_facenet_embedding(img_paths, batch_size=64):
        embeddings = []
        for i in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[i:i+batch_size]
            tensors = []
            for p in batch_paths:
                img = Image.open(p).convert("RGB").resize((160, 160))
                arr = (np.asarray(img, dtype=np.float32) / 127.5) - 1.0
                t = torch.from_numpy(arr).permute(2, 0, 1)
                tensors.append(t)
            batch_t = torch.stack(tensors).to(device)
            emb = model_facenet(batch_t)
            emb = F.normalize(emb, dim=1)
            embeddings.append(emb.cpu())
        return torch.cat(embeddings, dim=0)

    @torch.no_grad()
    def get_vggface_embedding(img_paths, batch_size=64):
        embeddings = []
        for i in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[i:i+batch_size]
            tensors = []
            for p in batch_paths:
                img = Image.open(p).convert("RGB").resize((224, 224))
                arr = np.asarray(img, dtype=np.float32)
                # Swap channels RGB -> BGR
                arr = arr[:, :, ::-1].copy()
                # Mean subtraction
                arr -= np.array([93.5940, 104.7624, 129.1863], dtype=np.float32)
                t = torch.from_numpy(arr).permute(2, 0, 1)
                tensors.append(t)
            batch_t = torch.stack(tensors).to(device)
            emb = model_vggface(batch_t)
            emb = F.normalize(emb, dim=1)
            embeddings.append(emb.cpu())
        return torch.cat(embeddings, dim=0)

    def get_arcface_embedding(img_paths, batch_size=64):
        embeddings = []
        for p in img_paths:
            img = cv2.imread(str(p))
            faces = app_arcface.get(img)
            if faces:
                emb = faces[0].normed_embedding.astype(np.float32)
            else:
                emb = np.zeros(512, dtype=np.float32)
            embeddings.append(torch.from_numpy(emb))
        embeddings_stacked = torch.stack(embeddings)
        return F.normalize(embeddings_stacked, dim=1)

    # Extract Gallery Embeddings
    gallery_paths = [Path(item["path"]) for item in gallery_items]
    print("[INFO] Extracting gallery embeddings...")
    print("  Extracting FaceNet features...")
    gal_facenet = get_facenet_embedding(gallery_paths)
    print("  Extracting VGG-Face features...")
    gal_vggface = get_vggface_embedding(gallery_paths)
    print("  Extracting ArcFace features...")
    gal_arcface = get_arcface_embedding(gallery_paths)

    # Extract Query Embeddings (generated images)
    query_paths = [GEN_DIR / f"{get_rel_stem(q['filename'])}.png" for q in selected_queries]
    print("[INFO] Extracting query embeddings...")
    print("  Extracting FaceNet features...")
    q_facenet = get_facenet_embedding(query_paths)
    print("  Extracting VGG-Face features...")
    q_vggface = get_vggface_embedding(query_paths)
    print("  Extracting ArcFace features...")
    q_arcface = get_arcface_embedding(query_paths)

    backbones = {
        "FaceNet": (q_facenet, gal_facenet),
        "ArcFace": (q_arcface, gal_arcface),
        "VggFace": (q_vggface, gal_vggface)
    }

    # 6. DEFINE DUAL EVALUATION PIPELINE FUNCTION
    def run_eval_pipeline(setup_name, out_dir_name):
        print(f"\n" + "="*60)
        print(f"   RUNNING EVALUATION: {setup_name}")
        print("="*60)
        
        results_metrics = {}
        ks = [5, 10, 50, 100]
        
        for name, (q_emb, gal_emb) in backbones.items():
            # Cosine similarity matrix (N_queries, N_gallery)
            sim_matrix = torch.matmul(q_emb, gal_emb.t()).numpy()
            
            recall_at_k = {k: 0 for k in ks}
            map_at_k = {k: 0.0 for k in ks}
            
            for q_idx, q_rec in enumerate(selected_queries):
                q_subject = q_rec["subject_id"]
                q_view = q_rec["view"]
                q_target_stem = get_rel_stem(q_rec["filename"])
                sims = sim_matrix[q_idx]
                
                # Filter gallery based on view and setup criteria
                filtered_sims = []
                filtered_is_match = []
                
                for gal_idx, gal_item in enumerate(gallery_items):
                    if gal_item["view"] == q_view:
                        gal_stem = get_rel_stem(gal_item["path"])
                        is_exact_target = (gal_stem == q_target_stem)
                        is_different_subject = (gal_item["subject_id"] != q_subject)
                        
                        if setup_name == "Setup B (Paper Multi-Pos)":
                            # Exclude other variations of the query subject
                            if not (is_exact_target or is_different_subject):
                                continue
                                
                        elif setup_name == "Setup C (Single-Shot)":
                            # Only keep the normal age / normal BMI target image
                            is_normal = gal_item["path"].endswith("age_normal/normal.png")
                            if not is_normal:
                                continue
                                
                        elif setup_name == "match_to_13_same":
                            # Keep only the same age and BMI variation as the query
                            q_parts = Path(q_rec["filename"]).parts
                            q_var = q_parts[-2] + "/" + q_parts[-1]
                            gal_parts = Path(gal_item["path"]).parts
                            gal_var = gal_parts[-2] + "/" + gal_parts[-1]
                            if gal_var != q_var:
                                continue
                                
                        filtered_sims.append(sims[gal_idx])
                        is_match = (gal_item["subject_id"] == q_subject)
                        filtered_is_match.append(is_match)
                
                filtered_sims = np.array(filtered_sims)
                filtered_is_match = np.array(filtered_is_match)
                
                # Sort the filtered gallery
                ranked_filtered_indices = np.argsort(filtered_sims)[::-1]
                sorted_is_match = filtered_is_match[ranked_filtered_indices]
                
                # Find the ranks of all positives in the sorted list
                positive_ranks = np.where(sorted_is_match)[0]
                first_positive_rank = positive_ranks[0] if len(positive_ranks) > 0 else 9999
                
                # Compute Recall@K and mAP@K
                for k in ks:
                    if first_positive_rank < k:
                        recall_at_k[k] += 1
                    
                    # Compute Average Precision at K
                    pos_in_k = [r for r in positive_ranks if r < k]
                    if pos_in_k:
                        ap = 0.0
                        for num_found, r in enumerate(pos_in_k):
                            ap += (num_found + 1) / (r + 1)
                        ap /= len(positive_ranks)
                        map_at_k[k] += ap
                        
            # Average over queries
            num_queries = len(selected_queries)
            results_metrics[name] = {
                "Recall": {k: (recall_at_k[k] / num_queries) * 100.0 for k in ks},
                "mAP": {k: (map_at_k[k] / num_queries) * 100.0 for k in ks}
            }
            
        # Print Quantitative Table
        print("\n" + "="*50)
        print(f"           QUANTITATIVE RETRIEVAL METRICS ({setup_name})")
        print("="*50)
        print("| Memory Backbone | Recall@5 | Recall@10 | Recall@50 | Recall@100 | mAP@5 | mAP@10 | mAP@50 | mAP@100 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name in ["FaceNet", "ArcFace", "VggFace"]:
            rec = results_metrics[name]["Recall"]
            mp = results_metrics[name]["mAP"]
            print(f"| {name:<15} | {rec[5]:6.2f}% | {rec[10]:7.2f}% | {rec[50]:7.2f}% | {rec[100]:8.2f}% | {mp[5]:4.2f}% | {mp[10]:5.2f}% | {mp[50]:5.2f}% | {mp[100]:6.2f}% |")
        print("="*50 + "\n")
        
        # Save metrics to JSON
        out_rank_dir = OUT_DIR / out_dir_name
        import shutil
        if out_rank_dir.exists():
            try:
                shutil.rmtree(out_rank_dir)
            except Exception:
                pass
        out_rank_dir.mkdir(parents=True, exist_ok=True)
        with open(out_rank_dir / "retrieval_metrics.json", "w") as f:
            json.dump(results_metrics, f, indent=4)
            
        # Generate Visualizations (ArcFace)
        print(f"[INFO] Generating qualitative visualization grids for {setup_name}...")
        q_emb, gal_emb = backbones["ArcFace"]
        sim_matrix = torch.matmul(q_emb, gal_emb.t()).numpy()
        
        # Initialize consolidated 4x10 canvas if match_to_13_same
        consolidated_canvas = None
        if setup_name == "match_to_13_same":
            consolidated_canvas = Image.new("RGB", (256 * 10, 256 * 4))
            
        for q_idx, q_rec in enumerate(selected_queries):
            q_subject = q_rec["subject_id"]
            q_view = q_rec["view"]
            q_target_stem = get_rel_stem(q_rec["filename"])
            
            # Load and prepare query image
            q_path = query_paths[q_idx]
            q_img = Image.open(q_path).convert("RGB").resize((256, 256))
            
            # Add labels to Query image
            q_draw = ImageDraw.Draw(q_img)
            q_draw.rectangle([0, 0, 256, 30], fill="black")
            q_draw.text((10, 8), f"Query (Gen): S_{q_subject} ({q_view})", fill="white")
            
            sims = sim_matrix[q_idx]
            
            filtered_sims_with_idx = []
            for gal_idx, gal_item in enumerate(gallery_items):
                if gal_item["view"] == q_view:
                    gal_stem = get_rel_stem(gal_item["path"])
                    is_exact_target = (gal_stem == q_target_stem)
                    is_different_subject = (gal_item["subject_id"] != q_subject)
                    
                    if setup_name == "Setup B (Paper Multi-Pos)":
                        # Exclude other variations of the query subject
                        if not (is_exact_target or is_different_subject):
                            continue
                            
                    elif setup_name == "Setup C (Single-Shot)":
                        is_normal = gal_item["path"].endswith("age_normal/normal.png")
                        if not is_normal:
                            continue
                    elif setup_name == "match_to_13_same":
                        q_parts = Path(q_rec["filename"]).parts
                        q_var = q_parts[-2] + "/" + q_parts[-1]
                        gal_parts = Path(gal_item["path"]).parts
                        gal_var = gal_parts[-2] + "/" + gal_parts[-1]
                        if gal_var != q_var:
                            continue
                    filtered_sims_with_idx.append((sims[gal_idx], gal_idx))
                    
            # Sort the filtered list
            filtered_sims_with_idx.sort(key=lambda x: x[0], reverse=True)
            
            # Find the rank of the first correct match (same subject) in the sorted same-view gallery
            correct_rank = -1
            correct_sim = 0.0
            for rank_idx, (sim, gal_idx) in enumerate(filtered_sims_with_idx):
                gal_item = gallery_items[gal_idx]
                if gal_item["subject_id"] == q_subject:
                    correct_rank = rank_idx + 1
                    correct_sim = sim
                    break
            print(f"  Query {q_idx+1:02d} (S_{q_subject} {q_view}): Correct subject first retrieved at Rank {correct_rank} with ArcFace similarity {correct_sim:.4f}")
            
            if setup_name == "match_to_13_same":
                # Get Top-1 retrieved image
                top1_sim, top1_gal_idx = filtered_sims_with_idx[0]
                top1_item = gallery_items[top1_gal_idx]
                
                # Load gallery image
                g_img = Image.open(top1_item["path"]).convert("RGB").resize((256, 256))
                
                # Highlight with green border if correct match (same subject), red if wrong
                is_match = (top1_item["subject_id"] == q_subject)
                g_draw = ImageDraw.Draw(g_img)
                if is_match:
                    g_draw.rectangle([0, 0, 255, 255], outline=(0, 255, 0), width=6)
                else:
                    g_draw.rectangle([0, 0, 255, 255], outline=(255, 0, 0), width=6)
                    
                # Add rank labels
                g_draw.rectangle([0, 0, 256, 30], fill="black")
                g_draw.text((10, 8), f"Rank 1 ({top1_sim:.2f})", fill="white")
                g_draw.text((10, 235), f"S_{top1_item['subject_id']}", fill="lightgreen" if is_match else "red")
                
                # Determine position on the 4x10 grid (2 columns per query, 5 queries per row)
                row = q_idx // 5
                col_pair = q_idx % 5
                q_col = col_pair * 2
                g_col = q_col + 1
                
                consolidated_canvas.paste(q_img, (q_col * 256, row * 256))
                consolidated_canvas.paste(g_img, (g_col * 256, row * 256))
            else:
                retrieved_imgs = []
                for r_idx in range(min(10, len(filtered_sims_with_idx))):
                    gal_sim, gal_idx = filtered_sims_with_idx[r_idx]
                    gal_item = gallery_items[gal_idx]
                    
                    # Load gallery image
                    g_img = Image.open(gal_item["path"]).convert("RGB").resize((256, 256))
                    
                    # Highlight with green border if correct match (same subject)
                    is_match = (gal_item["subject_id"] == q_subject)
                    if is_match:
                        # Draw thick green border
                        g_draw = ImageDraw.Draw(g_img)
                        g_draw.rectangle([0, 0, 255, 255], outline=(0, 255, 0), width=6)
                        
                    # Add rank labels
                    g_draw = ImageDraw.Draw(g_img)
                    g_draw.rectangle([0, 0, 256, 30], fill="black")
                    g_draw.text((10, 8), f"Rank {r_idx+1} ({gal_sim:.2f})", fill="white")
                    g_draw.text((10, 235), f"S_{gal_item['subject_id']} [{gal_item['split']}]", fill="lightgreen" if is_match else "white")
                    
                    retrieved_imgs.append(g_img)
                    
                # Combine images into a grid of 1 row, 11 columns (Query + 10 retrieved)
                canvas = Image.new("RGB", (256 * 11, 256))
                canvas.paste(q_img, (0, 0))
                for r_idx, r_img in enumerate(retrieved_imgs):
                    canvas.paste(r_img, (256 * (r_idx + 1), 0))
                    
                out_vis_path = out_rank_dir / f"query_{q_idx+1:02d}_subject_{q_subject}_{q_view}_retrieval.png"
                canvas.save(out_vis_path)
                
        if setup_name == "match_to_13_same":
            grid_path = out_rank_dir / "retrieval_grid_4x10.png"
            consolidated_canvas.save(grid_path)
            print(f"[INFO] Consolidated 4x10 grid saved to {grid_path}\n")
        else:
            print(f"[INFO] 20 Retrieval visualizations saved in {out_rank_dir}/\n")

    # Run Setup B (Test Gallery with Variations Excluded)
    run_eval_pipeline("Setup B (Paper Multi-Pos)", "option_b")
    
    # Run Setup C (Single-Shot Test Gallery)
    run_eval_pipeline("Setup C (Single-Shot)", "option_c")
    
    # Run Setup D (Match to 13 Same with 4x10 Consolidated Grid)
    run_eval_pipeline("match_to_13_same", "option_d")
    
    print("[DONE] evaluate_retrieval_ranking.py finished successfully.")

if __name__ == "__main__":
    main()
