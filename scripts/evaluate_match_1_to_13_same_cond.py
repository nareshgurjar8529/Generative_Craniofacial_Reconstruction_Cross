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
    model_dict = model.state_dict()
    filtered_sd = {k: v for k, v in state_dict.items() if k in model_dict}
    model.load_state_dict(filtered_sd)
    model.eval().to(device)
    print("[INFO] VGG-Face model loaded successfully.")
    return model

def parse_condition(filepath):
    # Extracts view, age group, and BMI condition from a target file path
    parts = Path(filepath).parts
    try:
        sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
        view = parts[sub_idx+2]       # frontal or lateral
        age = parts[sub_idx+3]        # age_normal, age_45, age_65
        bmi = parts[sub_idx+4]        # normal.png, bmi_plus10.png, bmi_minus10.png
        
        # Normalize age group labels
        if age == "age_normal":
            age_lbl = "age25"
        elif age == "age_45":
            age_lbl = "age45"
        elif age == "age_65":
            age_lbl = "age65"
        else:
            age_lbl = age
            
        # Normalize BMI label
        bmi_lbl = bmi.replace(".png", "")
        return view, age_lbl, bmi_lbl
    except Exception:
        return "unknown", "unknown", "unknown"

def get_rel_stem(target_path):
    if target_path.startswith('/'):
        parts = Path(target_path).parts
        try:
            sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
            return str(Path(*parts[sub_idx:]).with_suffix(''))
        except StopIteration:
            return Path(target_path).stem
    return str(Path(target_path).with_suffix(''))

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
    FACE_DIR = PROJECT_ROOT / "data" / "paired" / "craniofacial"

    if not CSV_PATH.exists():
        print(f"[ERROR] Missing per-image metrics file: {CSV_PATH}. Run step5_evaluate.py first.")
        sys.exit(1)

    print("[INFO] Loading InsightFace (ArcFace) model...")
    try:
        from insightface.app import FaceAnalysis
        app_arcface = FaceAnalysis(name="buffalo_l", root=str(PROJECT_ROOT / "models" / "hf_cache" / "insightface"))
        app_arcface.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(256, 256))
    except Exception as e:
        print(f"[ERROR] Failed to load InsightFace: {e}")
        sys.exit(1)

    # 1. LOAD TEST FILES AND COMPUTE ARCFACE SIMILARITY ON THE FLY
    with open(TEST_JSON, "r") as f:
        test_entries = [json.loads(line) for line in f if line.strip()]

    print("[INFO] Calculating ArcFace similarities...")
    arcface_sims = {}
    for entry in test_entries:
        stem = get_rel_stem(entry["target"])
        gen_path = GEN_DIR / f"{stem}.png"
        real_path = REAL_DIR / f"{stem}.png"
        
        if not gen_path.exists() or not real_path.exists():
            continue
            
        gen_img = cv2.imread(str(gen_path))
        real_img = cv2.imread(str(real_path))
        
        faces_gen = app_arcface.get(gen_img)
        faces_real = app_arcface.get(real_img)
        
        if faces_gen and faces_real:
            emb_gen = faces_gen[0].normed_embedding
            emb_real = faces_real[0].normed_embedding
            sim = float(np.dot(emb_gen, emb_real))
        else:
            sim = 0.0
            
        arcface_sims[stem] = sim

    # Load candidate records
    records = []
    with open(CSV_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stem = get_rel_stem(row["filename"])
            row["arcface_sim"] = arcface_sims.get(stem, 0.0)
            row["lpips"] = float(row["lpips"])
            row["ssim"] = float(row["ssim"])
            row["psnr"] = float(row["psnr"])
            records.append(row)

    # 2. SELECT TOP BEST 8 DIVERSE QUERIES (4 FRONTAL + 4 LATERAL)
    frontal_candidates = [r for r in records if r["view"] == "frontal"]
    lateral_candidates = [r for r in records if r["view"] == "lateral"]

    # Sort candidates prioritizing highest ArcFace similarity first, and low LPIPS second
    frontal_candidates.sort(key=lambda x: (x["arcface_sim"], -x["lpips"]), reverse=True)
    lateral_candidates.sort(key=lambda x: (x["arcface_sim"], -x["lpips"]), reverse=True)

    def select_top_4_diverse(candidates):
        selected = []
        selected_subjects = set()
        selected_conditions = set()  # (age, bmi)
        
        # Pass 1: select unique subjects AND unique age/BMI conditions
        for r in candidates:
            sub = r["subject_id"]
            if sub == "101" or int(sub) == 101:
                continue
            view, age, bmi = parse_condition(r["filename"])
            cond = (age, bmi)
            
            if sub in selected_subjects:
                continue
            if cond in selected_conditions:
                continue
                
            selected.append(r)
            selected_subjects.add(sub)
            selected_conditions.add(cond)
            if len(selected) == 4:
                break
                
        # Pass 2: if not 4 yet, relax condition uniqueness (only keep subject uniqueness)
        if len(selected) < 4:
            for r in candidates:
                sub = r["subject_id"]
                if sub == "101" or int(sub) == 101:
                    continue
                if sub in selected_subjects:
                    continue
                selected.append(r)
                selected_subjects.add(sub)
                if len(selected) == 4:
                    break
        return selected

    selected_frontal = select_top_4_diverse(frontal_candidates)
    selected_lateral = select_top_4_diverse(lateral_candidates)
    selected_queries = selected_frontal + selected_lateral

    print("\n[INFO] Selected Top 8 Queries for Consolidated Visualization:")
    for idx, q in enumerate(selected_queries):
        view, age, bmi = parse_condition(q["filename"])
        print(f"  {idx+1:02d}. Subject S_{q['subject_id']} ({view}, {age}, {bmi}) - ArcFaceSim: {q['arcface_sim']:.4f}, LPIPS: {q['lpips']:.4f}")

    # 3. BUILD GALLERY DICT (Real Test Split Target Images)
    gallery_dict = {}
    with open(TEST_JSON, "r") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                target_path = FACE_DIR / item["target"] if not item["target"].startswith("/") else Path(item["target"])
                gallery_dict[str(target_path)] = {
                    "subject_id": item["subject_id"],
                    "view": item["view"],
                }

    gallery_items = []
    for path, meta in gallery_dict.items():
        if os.path.exists(path):
            gallery_items.append({
                "path": path,
                "subject_id": meta["subject_id"],
                "view": meta["view"]
            })
    print(f"\n[INFO] Gallery size: {len(gallery_items)} real images.")

    # 4. LOAD EMBEDDING MODELS
    print("[INFO] Loading FaceNet...")
    from facenet_pytorch import InceptionResnetV1
    model_facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    print("[INFO] Loading VGG-Face...")
    model_vggface = load_vggface_model(device)

    # 5. EXTRACT EMBEDDINGS FOR ALL QUERIES AND GALLERY
    gallery_paths = [Path(item["path"]) for item in gallery_items]
    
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
                arr = arr[:, :, ::-1].copy() # Swap RGB -> BGR
                arr -= np.array([93.5940, 104.7624, 129.1863], dtype=np.float32)
                t = torch.from_numpy(arr).permute(2, 0, 1)
                tensors.append(t)
            batch_t = torch.stack(tensors).to(device)
            emb = model_vggface(batch_t)
            emb = F.normalize(emb, dim=1)
            embeddings.append(emb.cpu())
        return torch.cat(embeddings, dim=0)

    def get_arcface_embedding(img_paths):
        embeddings = []
        for p in img_paths:
            img = cv2.imread(str(p))
            faces = app_arcface.get(img)
            if faces:
                emb = faces[0].normed_embedding.astype(np.float32)
            else:
                emb = np.zeros(512, dtype=np.float32)
            embeddings.append(torch.from_numpy(emb))
        stacked = torch.stack(embeddings)
        return F.normalize(stacked, dim=1)

    print("  Extracting gallery embeddings...")
    gal_facenet = get_facenet_embedding(gallery_paths)
    gal_vggface = get_vggface_embedding(gallery_paths)
    gal_arcface = get_arcface_embedding(gallery_paths)

    # Use all candidate records as queries for evaluation
    all_test_queries = records
    query_paths = [GEN_DIR / f"{get_rel_stem(q['filename'])}.png" for q in all_test_queries]

    print("  Extracting query embeddings (all candidates)...")
    q_facenet = get_facenet_embedding(query_paths)
    q_vggface = get_vggface_embedding(query_paths)
    q_arcface = get_arcface_embedding(query_paths)

    backbones = {
        "FaceNet": (q_facenet, gal_facenet),
        "ArcFace": (q_arcface, gal_arcface),
        "VggFace": (q_vggface, gal_vggface)
    }

    # 6. COMPUTE QUANTITATIVE METRICS
    results_metrics = {}
    ks = [1, 5, 10]
    
    print("\n[INFO] Computing metrics over all test queries under same-condition protocol...")
    for name, (q_emb, gal_emb) in backbones.items():
        sim_matrix = torch.matmul(q_emb, gal_emb.t()).numpy()
        
        recall_at_k = {k: 0 for k in ks}
        map_at_k = {5: 0.0, 10: 0.0}
        
        for q_idx, q_rec in enumerate(all_test_queries):
            q_subject = q_rec["subject_id"]
            q_view, q_age, q_bmi = parse_condition(q_rec["filename"])
            sims = sim_matrix[q_idx]
            
            # Filter gallery to same view, same age, and same BMI
            filtered_sims = []
            filtered_is_match = []
            for gal_idx, gal_item in enumerate(gallery_items):
                if gal_item["view"] == q_view:
                    g_view, g_age, g_bmi = parse_condition(gal_item["path"])
                    if g_age == q_age and g_bmi == q_bmi:
                        filtered_sims.append(sims[gal_idx])
                        filtered_is_match.append(gal_item["subject_id"] == q_subject)
            
            filtered_sims = np.array(filtered_sims)
            filtered_is_match = np.array(filtered_is_match)
            
            # Sort filtered gallery
            ranked_indices = np.argsort(filtered_sims)[::-1]
            sorted_is_match = filtered_is_match[ranked_indices]
            
            positive_ranks = np.where(sorted_is_match)[0]
            
            # Update recall
            for k in ks:
                if any(r < k for r in positive_ranks):
                    recall_at_k[k] += 1
            
            # Update mAP
            for k in [5, 10]:
                pos_in_k = [r for r in positive_ranks if r < k]
                if pos_in_k:
                    ap = 0.0
                    for num_found, r in enumerate(pos_in_k):
                        ap += (num_found + 1) / (r + 1)
                    ap /= len(positive_ranks)
                    map_at_k[k] += ap

        num_queries = len(all_test_queries)
        results_metrics[name] = {
            "Recall": {k: (recall_at_k[k] / num_queries) * 100.0 for k in ks},
            "mAP": {k: (map_at_k[k] / num_queries) * 100.0 for k in [5, 10]}
        }

    # Print markdown table
    print("\n" + "="*50)
    print("      QUANTITATIVE METRICS (match_1_to_13_same_cond)")
    print("="*50)
    print("| Memory Backbone | Recall@1 | Recall@5 | Recall@10 | mAP@5  | mAP@10 |")
    print("|---|---|---|---|---|---|")
    for name in ["FaceNet", "ArcFace", "VggFace"]:
        rec = results_metrics[name]["Recall"]
        mp = results_metrics[name]["mAP"]
        print(f"| {name:<15} | {rec[1]:7.2f}% | {rec[5]:7.2f}% | {rec[10]:8.2f}% | {mp[5]:5.2f}% | {mp[10]:6.2f}% |")
    print("="*50 + "\n")

    # 7. GENERATE CONSOLIDATED 8x11 VISUALIZATION GRID
    print("[INFO] Building consolidated 8x11 retrieval grid...")
    
    out_vis_dir = OUT_DIR / "match_1_to_13_same_cond"
    import shutil
    if out_vis_dir.exists():
        try:
            shutil.rmtree(out_vis_dir)
        except Exception:
            pass
    out_vis_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics JSON
    with open(out_vis_dir / "metrics.json", "w") as f:
        json.dump(results_metrics, f, indent=4)

    # ArcFace similarity matrix for visualization queries
    vis_query_paths = [GEN_DIR / f"{get_rel_stem(q['filename'])}.png" for q in selected_queries]
    q_emb_vis = get_arcface_embedding(vis_query_paths)
    sim_matrix_vis = torch.matmul(q_emb_vis, gal_arcface.t()).numpy()

    # Image canvas
    canvas = Image.new("RGB", (300 * 11, 300 * 8))

    for row_idx, q_rec in enumerate(selected_queries):
        q_subject = q_rec["subject_id"]
        q_view, q_age, q_bmi = parse_condition(q_rec["filename"])
        
        # Format row-level query information banner
        view_str = q_view.capitalize()
        age_str = q_age.capitalize()
        if q_bmi == "bmi_plus10":
            bmi_str = "BMI+10"
        elif q_bmi == "bmi_minus10":
            bmi_str = "BMI-10"
        else:
            bmi_str = "Normal"
        label_text = f"Subject {q_subject} | {view_str} | {age_str} | {bmi_str}"
        
        # Load and annotate query image
        q_path = GEN_DIR / f"{get_rel_stem(q_rec['filename'])}.png"
        q_img = Image.open(q_path).convert("RGB").resize((300, 300))
        q_draw = ImageDraw.Draw(q_img)
        
        # Black label bar at top for Query subject ID and condition
        q_draw.rectangle([0, 0, 300, 30], fill="black")
        q_draw.text((10, 8), label_text, fill="white")
        
        # Paste query at Column 0
        canvas.paste(q_img, (0, row_idx * 300))

        # Retrieve gallery and filter to same condition
        sims = sim_matrix_vis[row_idx]
        filtered_gal = []
        for gal_idx, gal_item in enumerate(gallery_items):
            if gal_item["view"] == q_view:
                g_view, g_age, g_bmi = parse_condition(gal_item["path"])
                if g_age == q_age and g_bmi == q_bmi:
                    filtered_gal.append((sims[gal_idx], gal_item))
                    
        # Sort by similarity
        filtered_gal.sort(key=lambda x: x[0], reverse=True)

        # Draw Top 10 retrievals (Columns 1-10)
        for col_idx in range(min(10, len(filtered_gal))):
            sim, gal_item = filtered_gal[col_idx]
            g_img = Image.open(gal_item["path"]).convert("RGB").resize((300, 300))
            is_match = (gal_item["subject_id"] == q_subject)
            
            g_draw = ImageDraw.Draw(g_img)
            # Green border ONLY for correct retrievals. No red borders.
            if is_match:
                g_draw.rectangle([0, 0, 299, 299], outline=(0, 255, 0), width=6)
                
            # Rank label bar at top of retrieved image
            g_draw.rectangle([0, 0, 300, 30], fill="black")
            g_draw.text((10, 8), f"Rank{col_idx+1}", fill="white")
            g_draw.text((10, 275), f"S_{gal_item['subject_id']}", fill="lightgreen" if is_match else "white")

            canvas.paste(g_img, ((col_idx + 1) * 300, row_idx * 300))
            
        print(f"  Row {row_idx+1}/8 completed for Query S_{q_subject} ({q_view})")

    grid_path = out_vis_dir / "retrieval_grid_8x11_clean.png"
    canvas.save(grid_path)
    print(f"\n[INFO] Consolidated retrieval grid successfully saved to {grid_path}")

if __name__ == "__main__":
    main()
