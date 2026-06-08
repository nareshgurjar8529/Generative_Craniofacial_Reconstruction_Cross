    import argparse
    import csv
    import json
    import math
    import os
    import ssl
    import sys
    # Move virtual env site-packages to the front of sys.path to resolve conflicts
    venv_site = "/DATA/Naresh_37/envs/diffusion/lib/python3.10/site-packages"
    if os.path.exists(venv_site):
        if venv_site in sys.path:
            sys.path.remove(venv_site)
        sys.path.insert(0, venv_site)
    from pathlib import Path
    from collections import defaultdict
    import re
    import urllib.request

    ssl._create_default_https_context = ssl._create_unverified_context

    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image, ImageDraw, ImageFont
    from sklearn.metrics import roc_auc_score, roc_curve
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from concurrent.futures import ThreadPoolExecutor

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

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
                sys.stdout.write(f"\r  Downloading: {percent:3.1f}% [{readsofar}/{totalsize} bytes]")
                sys.stdout.flush()
            else:
                sys.stdout.write(f"\r  Read {readsofar} bytes")
                sys.stdout.flush()
                
        urllib.request.urlretrieve(url, str(dest_path), reporthook)
        print("\n[INFO] Download finished successfully.")

    def load_vggface_model(device):
        ckpt_path = Path("checkpoints/vgg_face_dag.pth")
        if not ckpt_path.exists():
            other_paths = [
                Path("/DATA/Naresh_37/updt_dataset_project_on_my_pipeline/checkpoints/vgg_face_dag.pth"),
                Path("/DATA/Naresh_37/update_cross/checkpoints/vgg_face_dag.pth"),
                Path("/DATA/Naresh_37/iccr_baseline/checkpoints/vgg_face_dag.pth")
            ]
            copied = False
            for op in other_paths:
                if op.exists():
                    print(f"[INFO] Copying VGG-Face weights from {op}...")
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    import shutil
                    try:
                        shutil.copy(str(op), str(ckpt_path))
                        copied = True
                        break
                    except Exception as e:
                        print(f"[WARN] Failed to copy from {op}: {e}")
            if not copied:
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

    def parse_metadata(path_or_name):
        p_str = str(path_or_name).replace('\\', '/')
        name = Path(p_str).name
        
        # 1. Hierarchical dataset structure (e.g. subjects/subject_0001/face/frontal/age_45/bmi_plus10.png)
        sub_match = re.search(r'subject_(\d+)', p_str)
        if sub_match:
            subject_id = str(int(sub_match.group(1))) # Normalize subject_id to numeric string
            
            parts = Path(p_str).parts
            if "face" in parts:
                idx = parts.index("face")
                view = parts[idx + 1] if idx + 1 < len(parts) else "frontal"
                age_folder = parts[idx + 2] if idx + 2 < len(parts) else "age_normal"
                bmi_file = parts[idx + 3] if idx + 3 < len(parts) else "normal.png"
                
                # Normalize Age
                if "45" in age_folder:
                    age = "age_45"
                elif "65" in age_folder:
                    age = "age_65"
                else:
                    age = "normal"
                    
                # Normalize BMI
                if "plus10" in bmi_file.lower():
                    bmi = "bmi_plus10"
                elif "minus10" in bmi_file.lower():
                    bmi = "bmi_minus10"
                else:
                    bmi = "bmi_normal"
                    
                return subject_id, view, age, bmi
                
            # Fallback to substring matching if "face" folder is not in path parts
            view = "frontal" if "frontal" in p_str.lower() else "lateral"
            
            if "age_45" in p_str.lower() or "age45" in p_str.lower():
                age = "age_45"
            elif "age_65" in p_str.lower() or "age65" in p_str.lower():
                age = "age_65"
            else:
                age = "normal"
                
            if "bmi_plus10" in p_str.lower() or "plus10" in p_str.lower():
                bmi = "bmi_plus10"
            elif "bmi_minus10" in p_str.lower() or "minus10" in p_str.lower():
                bmi = "bmi_minus10"
            else:
                bmi = "bmi_normal"
                
            return subject_id, view, age, bmi
            
        # 2. Legacy flat filename format (e.g. 116_p0_face.png)
        sub_match_legacy = re.match(r'^(\d+)_p', name)
        if sub_match_legacy:
            subject_id = sub_match_legacy.group(1)
        else:
            start_digits = re.match(r'^(\d+)', name)
            subject_id = start_digits.group(1) if start_digits else "unknown"
            
        match = re.search(r'_p(\d+)_', name)
        if not match:
            match = re.search(r'_p(\d+)', name)
        if not match:
            return subject_id, "unknown", "unknown", "unknown"
            
        idx = int(match.group(1))
        view = "frontal" if idx < 18 else "lateral"
        idx_in_view = idx if idx < 18 else idx - 18
        
        # Age (Variation)
        if 0 <= idx_in_view < 6:
            age = "normal"
        elif 6 <= idx_in_view < 12:
            age = "age_45"
        elif 12 <= idx_in_view < 18:
            age = "age_65"
        else:
            age = "unknown"
            
        # BMI
        bmi_group = idx_in_view % 6
        if 0 <= bmi_group < 2:
            bmi = "bmi_normal"
        elif 2 <= bmi_group < 4:
            bmi = "bmi_plus10"
        elif 4 <= bmi_group < 6:
            bmi = "bmi_minus10"
        else:
            bmi = "unknown"
            
        return subject_id, view, age, bmi

    def get_gallery_for_query(query_rec, gallery_pool, protocol_idx):
        q_sub, q_view, q_age, q_bmi = parse_metadata(query_rec["filename"])

        query_target_path = str(
            resolve_path(query_rec["target"], PROJECT_ROOT)
        ).replace("\\", "/")

        filtered_gallery = []
        is_match_list = []

        for gal_item in gallery_pool:
            g_path = str(gal_item["path"]).replace("\\", "/")
            g_sub, g_view, g_age, g_bmi = parse_metadata(g_path)

            # ==========================================================
            # SAME SUBJECT LOGIC
            # ==========================================================
            if g_sub == q_sub:
                # ------------------------------------------------------
                # KEEP THE TARGET IMAGE AND ITS AGE VARIATIONS (SAME VIEW & BMI)
                # ------------------------------------------------------
                if g_view == q_view and g_bmi == q_bmi:
                    filtered_gallery.append(gal_item)
                    is_match_list.append(True)
                # Remove other same-subject variations/images (other 15 variations)
                continue

            # ==========================================================
            # OTHER SUBJECTS
            # ==========================================================
            keep = False

            if protocol_idx == 1:
                keep = True
            elif protocol_idx == 2:
                if gal_item["split"] == "test":
                    keep = True
            elif protocol_idx == 3:
                if g_age == q_age and g_bmi == q_bmi:
                    keep = True
            elif protocol_idx == 4:
                if g_view == q_view and g_age == q_age and g_bmi == q_bmi:
                    keep = True

            if keep:
                filtered_gallery.append(gal_item)
                is_match_list.append(False)

        return filtered_gallery, is_match_list

    def get_k_values(n_gal):
        if n_gal < 50:
            ks = [1, 5, 10]
        elif n_gal < 300:
            ks = [1, 5, 10, 50, 100]
        else:
            ks = [1, 5, 10, 100, 500, 1000]
        return [k for k in ks if k <= n_gal]

    def get_rel_stem(target_path):
        target_path = str(target_path)
        if target_path.startswith('/'):
            parts = Path(target_path).parts
            try:
                sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
                return str(Path(*parts[sub_idx:]).with_suffix(''))
            except StopIteration:
                return Path(target_path).stem
        return str(Path(target_path).with_suffix(''))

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
        return path_obj

    def compute_auc(pos_scores, neg_scores):
        if len(pos_scores) == 0 or len(neg_scores) == 0:
            return 0.5
        y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
        y_score = pos_scores + neg_scores
        return float(roc_auc_score(y_true, y_score))

    def select_best_8_queries(all_queries, query_ranks, query_sims):
        # Build per-condition groups
        condition_groups = defaultdict(list)
        for idx, q in enumerate(all_queries):
            sub, view, age, bmi = parse_metadata(q["filename"])
            condition = (view, age, bmi)
            condition_groups[condition].append({
                "record": q,
                "index": idx,
                "subject_id": sub,
                "view": view,
                "age": age,
                "bmi": bmi,
                "rank": query_ranks[idx],
                "sim": query_sims[idx],
                "condition": condition,
            })

        # Within each condition pick the query closest to median rank
        condition_representatives = []
        for condition, members in condition_groups.items():
            sorted_ranks = sorted(m["rank"] for m in members)
            median_rank = sorted_ranks[len(sorted_ranks) // 2]
            best = min(members, key=lambda x: (abs(x["rank"] - median_rank), -x["sim"]))
            condition_representatives.append(best)

        # Sort for a readable grid layout: frontal first, then age, then bmi
        age_order = {"normal": 0, "age_45": 1, "age_65": 2, "unknown": 3}
        bmi_order = {"bmi_normal": 0, "bmi_plus10": 1, "bmi_minus10": 2, "unknown": 3}
        condition_representatives.sort(key=lambda x: (
            0 if x["view"] == "frontal" else 1,
            age_order.get(x["age"], 3),
            bmi_order.get(x["bmi"], 3),
        ))

        frontal_reps = [x for x in condition_representatives if x["view"] == "frontal"]
        lateral_reps = [x for x in condition_representatives if x["view"] == "lateral"]

        def fill_to_4(selected, all_queries, query_ranks, query_sims, view_filter):
            """If fewer than 4 unique conditions available, fill with
            median-ranked queries not already selected."""
            if len(selected) >= 4:
                return selected[:4]

            used_indices = {x["index"] for x in selected}
            candidates = []
            for idx, q in enumerate(all_queries):
                _, view, _, _ = parse_metadata(q["filename"])
                if view == view_filter and idx not in used_indices:
                    candidates.append({
                        "record": q,
                        "index": idx,
                        "subject_id": parse_metadata(q["filename"])[0],
                        "view": view,
                        "age": parse_metadata(q["filename"])[2],
                        "bmi": parse_metadata(q["filename"])[3],
                        "rank": query_ranks[idx],
                        "sim": query_sims[idx],
                    })

            # Sort candidates by closeness to overall median rank
            if candidates:
                all_ranks = sorted(c["rank"] for c in candidates)
                overall_median = all_ranks[len(all_ranks) // 2]
                candidates.sort(key=lambda x: (abs(x["rank"] - overall_median), -x["sim"]))

            needed = 4 - len(selected)
            return selected + candidates[:needed]

        frontal_selected = fill_to_4(frontal_reps, all_queries, query_ranks, query_sims, "frontal")
        lateral_selected = fill_to_4(lateral_reps, all_queries, query_ranks, query_sims, "lateral")

        return frontal_selected + lateral_selected

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--out_dir", type=str, default="outputs_tuned", help="Evaluation directory name.")
        parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
        args = parser.parse_args()

        device = torch.device(args.device)
        PROJECT_ROOT = Path(__file__).resolve().parent.parent
        OUT_DIR = PROJECT_ROOT / args.out_dir
        
        # Robust fallbacks for GEN_DIR
        if (OUT_DIR / "generated_Images").exists():
            GEN_DIR = OUT_DIR / "generated_Images"
        else:
            GEN_DIR = OUT_DIR / "generated"
            
        # Robust fallbacks for REAL_DIR
        if (OUT_DIR / "test_images").exists():
            REAL_DIR = OUT_DIR / "test_images"
        else:
            REAL_DIR = OUT_DIR / "real"
            
        CSV_PATH = OUT_DIR / "per_image_metrics.csv"
        
        # Robust fallbacks for splits JSON file paths
        if (PROJECT_ROOT / "data" / "splits" / "test.json").exists():
            TEST_JSON = PROJECT_ROOT / "data" / "splits" / "test.json"
            TRAIN_JSON = PROJECT_ROOT / "data" / "splits" / "train.json"
        else:
            TEST_JSON = PROJECT_ROOT / "data" / "no_hair_split_data" / "test.json"
            TRAIN_JSON = PROJECT_ROOT / "data" / "no_hair_split_data" / "train.json"

        app_arcface = None
        print("[INFO] Loading InsightFace (ArcFace) model...")
        try:
            from insightface.app import FaceAnalysis
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
            try:
                app_arcface = FaceAnalysis(name="buffalo_l", root=str(PROJECT_ROOT / "models" / "hf_cache" / "insightface"), providers=providers)
                app_arcface.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(256, 256))
            except Exception as inner_e:
                print(f"[WARNING] CUDA Execution Provider failed ({inner_e}). Falling back to CPUExecutionProvider...")
                app_arcface = FaceAnalysis(name="buffalo_l", root=str(PROJECT_ROOT / "models" / "hf_cache" / "insightface"), providers=["CPUExecutionProvider"])
                app_arcface.prepare(ctx_id=-1, det_size=(256, 256))
        except Exception as e:
            print(f"[WARNING] Failed to load InsightFace: {e}. ArcFace retrieval will be skipped.")

        # 1. LOAD TEST FILES AND COMPUTE ARCFACE SIMILARITY ON THE FLY
        with open(TEST_JSON, "r") as f:
            test_entries = [json.loads(line) for line in f if line.strip()]

        print("[INFO] Calculating ArcFace similarities...")
        arcface_sims = {}
        if app_arcface is not None:
            
            for idx, entry in enumerate(test_entries):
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
                    fg = max(faces_gen, key=lambda item: (item.bbox[2]-item.bbox[0])*(item.bbox[3]-item.bbox[1]))
                    fr = max(faces_real, key=lambda item: (item.bbox[2]-item.bbox[0])*(item.bbox[3]-item.bbox[1]))
                    emb_gen = fg.normed_embedding
                    emb_real = fr.normed_embedding
                    sim = float(np.dot(emb_gen, emb_real))
                else:
                    sim = 0.0
                    
                arcface_sims[stem] = sim
                if (idx + 1) % 50 == 0 or (idx + 1) == len(test_entries):
                    print(f"  Processed {idx + 1}/{len(test_entries)} ArcFace pairs...")

        # Build mapping from target relative stem to resolved target path
        filename_to_target = {}
        for entry in test_entries:
            target_path = resolve_path(entry["target"], PROJECT_ROOT)
            stem = get_rel_stem(entry["target"])
            filename_to_target[stem] = str(target_path).replace("\\", "/")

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
                
                # Map target path using unique stem
                row["target"] = filename_to_target.get(stem, "")
                
                records.append(row)

        # 3. LOAD BACKBONES
        print("[INFO] Loading FaceNet...")
        from facenet_pytorch import InceptionResnetV1
        model_facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

        print("[INFO] Loading VGG-Face...")
        model_vggface = load_vggface_model(device)

        # Helper functions to load images in parallel
        def load_and_preprocess_facenet(p):
            try:
                img = Image.open(p).convert("RGB").resize((160, 160))
                arr = (np.asarray(img, dtype=np.float32) / 127.5) - 1.0
                return torch.from_numpy(arr).permute(2, 0, 1)
            except Exception:
                return torch.zeros((3, 160, 160), dtype=torch.float32)

        def load_and_preprocess_vggface(p):
            try:
                img = Image.open(p).convert("RGB").resize((224, 224))
                arr = np.asarray(img, dtype=np.float32)
                arr = arr[:, :, ::-1].copy() # Swap RGB -> BGR
                arr -= np.array([93.5940, 104.7624, 129.1863], dtype=np.float32)
                return torch.from_numpy(arr).permute(2, 0, 1)
            except Exception:
                return torch.zeros((3, 224, 224), dtype=torch.float32)

        def load_cv2_image(p):
            try:
                return cv2.imread(str(p))
            except Exception:
                return None

        # Helper function to extract embeddings in batches
        @torch.no_grad()
        def get_facenet_embeddings(img_paths, batch_size=128):
            embeddings = []
            with ThreadPoolExecutor(max_workers=8) as executor:
                for i in range(0, len(img_paths), batch_size):
                    batch_paths = img_paths[i:i+batch_size]
                    tensors = list(executor.map(load_and_preprocess_facenet, batch_paths))
                    batch_t = torch.stack(tensors).to(device)
                    emb = model_facenet(batch_t)
                    emb = F.normalize(emb, dim=1)
                    embeddings.append(emb.cpu())
            return torch.cat(embeddings, dim=0)

        @torch.no_grad()
        def get_vggface_embeddings(img_paths, batch_size=128):
            embeddings = []
            with ThreadPoolExecutor(max_workers=8) as executor:
                for i in range(0, len(img_paths), batch_size):
                    batch_paths = img_paths[i:i+batch_size]
                    tensors = list(executor.map(load_and_preprocess_vggface, batch_paths))
                    batch_t = torch.stack(tensors).to(device)
                    emb = model_vggface(batch_t)
                    emb = F.normalize(emb, dim=1)
                    embeddings.append(emb.cpu())
            return torch.cat(embeddings, dim=0)

        def get_arcface_embeddings(img_paths, batch_size=32):
            if app_arcface is None:
                return torch.zeros((len(img_paths), 512), dtype=torch.float32)
            embeddings = []
            with ThreadPoolExecutor(max_workers=8) as executor:
                for i in range(0, len(img_paths), batch_size):
                    batch_paths = img_paths[i:i+batch_size]
                    imgs = list(executor.map(load_cv2_image, batch_paths))
                    for img in imgs:
                        if img is not None:
                            faces = app_arcface.get(img)
                            if faces:
                                face = max(faces, key=lambda item: (item.bbox[2]-item.bbox[0])*(item.bbox[3]-item.bbox[1]))
                                emb = face.normed_embedding.astype(np.float32)
                            else:
                                emb = np.zeros(512, dtype=np.float32)
                        else:
                            emb = np.zeros(512, dtype=np.float32)
                        embeddings.append(torch.from_numpy(emb))
                    if (i + len(batch_paths)) % 500 == 0 or (i + len(batch_paths)) == len(img_paths):
                        print(f"    Extracted ArcFace features: {i + len(batch_paths)}/{len(img_paths)}")
            stacked = torch.stack(embeddings)
            return F.normalize(stacked, dim=1)

        # 4. PREPARE ALL QUERY EMBEDDINGS
        all_queries = records
        query_paths = [GEN_DIR / f"{get_rel_stem(q['filename'])}.png" for q in all_queries]
        print("[INFO] Extracting query embeddings for all candidates...")
        q_emb_facenet = get_facenet_embeddings(query_paths)
        q_emb_vggface = get_vggface_embeddings(query_paths)
        q_emb_arcface = get_arcface_embeddings(query_paths)

        # 5. PREPARE TRAIN & TEST GALLERY POOLS
        print("[INFO] Loading splits...")
        seen_paths_train = set()
        train_items = []
        with open(TRAIN_JSON, "r") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    target_path = resolve_path(item["target"], PROJECT_ROOT)
                    target_path_str = str(target_path).replace("\\", "/")
                    if target_path.exists() and target_path_str not in seen_paths_train:
                        seen_paths_train.add(target_path_str)
                        train_items.append({
                            "path": target_path,
                            "subject_id": item["subject_id"],
                            "view": item["view"],
                            "split": "train"
                        })

        seen_paths_test = set()
        test_items = []
        with open(TEST_JSON, "r") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    target_path = resolve_path(item["target"], PROJECT_ROOT)
                    target_path_str = str(target_path).replace("\\", "/")
                    if target_path.exists() and target_path_str not in seen_paths_test:
                        seen_paths_test.add(target_path_str)
                        test_items.append({
                            "path": target_path,
                            "subject_id": item["subject_id"],
                            "view": item["view"],
                            "split": "test"
                        })

        print(f"  Loaded Train gallery items: {len(train_items)}")
        print(f"  Loaded Test gallery items: {len(test_items)}")

        # Extract all split embeddings
        print("[INFO] Extracting Train split embeddings...")
        train_paths = [item["path"] for item in train_items]
        train_facenet = get_facenet_embeddings(train_paths)
        train_vggface = get_vggface_embeddings(train_paths)
        train_arcface = get_arcface_embeddings(train_paths)

        print("[INFO] Extracting Test split embeddings...")
        test_paths = [item["path"] for item in test_items]
        test_facenet = get_facenet_embeddings(test_paths)
        test_vggface = get_vggface_embeddings(test_paths)
        test_arcface = get_arcface_embeddings(test_paths)

        # Setup directories
        retrieval_protocols_dir = OUT_DIR / "retrieval_results_proto_three_var"
        retrieval_protocols_dir.mkdir(parents=True, exist_ok=True)

        # 6. DEFINE EVALUATION PIPELINE FUNCTION
        def run_protocol_evaluation(protocol_idx, protocol_name, out_prefix, gallery_pool, pool_emb_dict, description=""):
            sample_q = all_queries[0]
            sample_filtered, _ = get_gallery_for_query(sample_q, gallery_pool, protocol_idx)
            eval_size = len(sample_filtered)
            pool_size = len(gallery_pool)
            
            out_dir_name = f"{out_prefix}_pool{pool_size}_eval{eval_size}"
            p_dir = retrieval_protocols_dir / out_dir_name
            p_dir.mkdir(parents=True, exist_ok=True)

            print("\n" + "="*70)
            print(f"   RUNNING RETRIEVAL PROTOCOL: {protocol_name}")
            print("="*70)
            print(f"   [INFO] Gallery pool size (including all variations): {pool_size} images.")
            print(f"   [INFO] Actual evaluation gallery size per query: {eval_size} images.")
            print(f"   [INFO] Output directory: retrieval_results_proto_three_var/{out_dir_name}")

            with open(p_dir / "protocol_description.txt", "w") as f:
                f.write(description + "\n")

            ks = get_k_values(eval_size)
            map_ks = [k for k in [1, 5, 10, 50, 100] if k <= eval_size]

            path_to_pool_idx = {item["path"]: idx for idx, item in enumerate(gallery_pool)}

            backbones = {
                "FaceNet": (q_emb_facenet, pool_emb_dict["FaceNet"]),
                "ArcFace": (q_emb_arcface, pool_emb_dict["ArcFace"]),
                "VggFace": (q_emb_vggface, pool_emb_dict["VggFace"])
            }

            results_metrics = {}
            ranked_results_rows = []
            
            backbone_query_ranks = {name: {} for name in backbones.keys()}
            backbone_query_sims = {name: {} for name in backbones.keys()}

            plt.figure(figsize=(8, 6))

            for name, (q_emb, gal_emb) in backbones.items():
                sim_matrix = torch.matmul(q_emb, gal_emb.t()).numpy()
                
                recall_at_k = {k: 0 for k in ks}
                # AP for a query = 1/rank if rank <= K, else 0 (single-positive case)
                map_at_k = {k: 0.0 for k in map_ks}
                mrr_at_k = {k: 0.0 for k in map_ks}
                all_pos_scores = []
                all_neg_scores = []
                
                for q_idx, q_rec in enumerate(all_queries):
                    sims = sim_matrix[q_idx]

                    filtered_gal, is_match_l = get_gallery_for_query(q_rec, gallery_pool, protocol_idx)
                    filtered_indices = [path_to_pool_idx[item["path"]] for item in filtered_gal]
                                
                    filtered_indices = np.array(filtered_indices)
                    filtered_is_match = np.array(is_match_l)
                    filtered_sims = sims[filtered_indices]

                    ranked_indices = np.argsort(filtered_sims)[::-1]
                    sorted_is_match = filtered_is_match[ranked_indices]
                    sorted_global_indices = filtered_indices[ranked_indices]
                    sorted_sims = filtered_sims[ranked_indices]

                    positive_ranks = np.where(sorted_is_match)[0]

                    if len(positive_ranks) > 0:
                        best_pos_rank = int(positive_ranks[0])
                        best_pos_sim = float(sorted_sims[best_pos_rank])
                    else:
                        best_pos_rank = len(ranked_indices)
                        best_pos_sim = 0.0
                        
                    backbone_query_ranks[name][q_idx] = best_pos_rank
                    backbone_query_sims[name][q_idx] = best_pos_sim

                    # Recall@K
                    for k in ks:
                        if any(r < k for r in positive_ranks):
                            recall_at_k[k] += 1

                    # mAP@K — multi-positive: AP calculation at K
                    for k in map_ks:
                        pos_in_k = [r for r in positive_ranks if r < k]
                        if pos_in_k:
                            ap = 0.0
                            for num_found, r in enumerate(pos_in_k):
                                ap += (num_found + 1) / (r + 1)
                            ap /= len(positive_ranks)
                            map_at_k[k] += ap

                    # MRR@K
                    for k in map_ks:
                        if len(positive_ranks) > 0 and positive_ranks[0] < k:
                            mrr_at_k[k] += 1.0 / (positive_ranks[0] + 1)

                    pos_sims = sorted_sims[sorted_is_match]
                    neg_sims = sorted_sims[~sorted_is_match]
                    all_pos_scores.extend(pos_sims.tolist())
                    all_neg_scores.extend(neg_sims.tolist())

                    if name == "ArcFace":
                        q_sub, q_view, q_age, q_bmi = parse_metadata(q_rec["filename"])
                        for rank_idx in range(min(10, len(ranked_indices))):
                            g_idx = sorted_global_indices[rank_idx]
                            gal_item = gallery_pool[g_idx]
                            _, gv, ga, gb = parse_metadata(gal_item["path"])
                            ranked_results_rows.append({
                                "query_idx": q_idx + 1,
                                "query_subject": q_sub,
                                "query_view": q_view,
                                "query_age": q_age,
                                "query_bmi": q_bmi,
                                "rank": rank_idx + 1,
                                "retrieved_subject": gal_item["subject_id"],
                                "retrieved_view": gal_item["view"],
                                "retrieved_age": ga,
                                "retrieved_bmi": gb,
                                "similarity": float(sorted_sims[rank_idx]),
                                "is_match": bool(sorted_is_match[rank_idx])
                            })

                num_queries = len(all_queries)
                auc_val = compute_auc(all_pos_scores, all_neg_scores)
                results_metrics[name] = {
                    "Recall": {k: (recall_at_k[k] / num_queries) * 100.0 for k in ks},
                    "mAP": {k: (map_at_k[k] / num_queries) * 100.0 for k in map_ks},
                    "MRR": {k: (mrr_at_k[k] / num_queries) * 100.0 for k in map_ks},
                    "AUC": auc_val * 100.0
                }

                # Plot ROC curve for the current backbone
                y_true = [1] * len(all_pos_scores) + [0] * len(all_neg_scores)
                y_score = all_pos_scores + all_neg_scores
                if len(y_true) > 0 and len(np.unique(y_true)) > 1:
                    fpr, tpr, _ = roc_curve(y_true, y_score)
                    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val * 100.0:.2f}%)", lw=2)

            # Finish plotting and save ROC curve plot
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label="Random Guess")
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curves - {protocol_name}')
            plt.legend(loc="lower right")
            plt.grid(True)
            roc_plot_path = p_dir / "roc_curve.png"
            plt.savefig(roc_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   [INFO] Saved ROC curve plot to {roc_plot_path}")

            best_backbone = "ArcFace"
            if "ArcFace" not in results_metrics or results_metrics["ArcFace"]["Recall"].get(10, 0.0) == 0.0:
                best_val = -1.0
                for name, metrics in results_metrics.items():
                    r10 = metrics["Recall"].get(10, 0.0)
                    if r10 > best_val:
                        best_val = r10
                        best_backbone = name

            selected_queries = select_best_8_queries(all_queries, backbone_query_ranks[best_backbone], backbone_query_sims[best_backbone])

            headers_to_print = [f"Recall@{k}" for k in ks] + [f"mAP@{k}" for k in map_ks] + [f"MRR@{k}" for k in map_ks] + ["ROC-AUC"]
            header = f"| Memory Backbone | " + " | ".join(headers_to_print) + " |"
            sep = "|---| " + " | ".join(["---" for _ in headers_to_print]) + " |"
            
            metrics_table_lines = []
            metrics_table_lines.append("="*50)
            metrics_table_lines.append(f"     QUANTITATIVE RETRIEVAL METRICS: {protocol_name}")
            metrics_table_lines.append("="*50)
            metrics_table_lines.append(header)
            metrics_table_lines.append(sep)
            
            for name in ["FaceNet", "ArcFace", "VggFace"]:
                rec = results_metrics[name]["Recall"]
                mp = results_metrics[name]["mAP"]
                mr = results_metrics[name]["MRR"]
                auc = results_metrics[name]["AUC"]
                
                line_parts = [f"{name:<15}"]
                for k in ks:
                    line_parts.append(f"{rec[k]:6.2f}%")
                for k in map_ks:
                    line_parts.append(f"{mp[k]:5.2f}%")
                for k in map_ks:
                    line_parts.append(f"{mr[k]:5.2f}%")
                line_parts.append(f"{auc:6.2f}%")
                        
                metrics_table_lines.append("| " + " | ".join(line_parts) + " |")
            metrics_table_lines.append("="*50 + "\n")

            metrics_text = "\n".join(metrics_table_lines)
            print(metrics_text)

            with open(p_dir / "quantitative_metrics.txt", "w") as f:
                f.write(metrics_text)

            with open(p_dir / "metrics_summary.csv", "w", newline="") as f:
                writer = csv.writer(f)
                headers = ["Backbone"] + [f"Recall@{k}" for k in ks] + [f"mAP@{k}" for k in map_ks] + [f"MRR@{k}" for k in map_ks] + ["ROC-AUC"]
                writer.writerow(headers)
                for name in ["FaceNet", "ArcFace", "VggFace"]:
                    rec = results_metrics[name]["Recall"]
                    mp = results_metrics[name]["mAP"]
                    mr = results_metrics[name]["MRR"]
                    auc = results_metrics[name]["AUC"]
                    row_val = [name]
                    for k in ks:
                        row_val.append(f"{rec[k]:.4f}")
                    for k in map_ks:
                        row_val.append(f"{mp[k]:.4f}")
                    for k in map_ks:
                        row_val.append(f"{mr[k]:.4f}")
                    row_val.append(f"{auc:.4f}")
                    writer.writerow(row_val)

            with open(p_dir / "ranked_results.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "query_idx", "query_subject", "query_view", "query_age", "query_bmi",
                    "rank", "retrieved_subject", "retrieved_view", "retrieved_age", "retrieved_bmi",
                    "similarity", "is_match"
                ])
                writer.writeheader()
                writer.writerows(ranked_results_rows)

            print(f"  Building 8x11 visualization grid for {protocol_name} using {best_backbone}...")
            canvas = Image.new("RGB", (300 * 11, 300 * 8))
            
            try:
                font = ImageFont.truetype("font/DejaVuSans.ttf", 15)
            except Exception:
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
                except Exception:
                    font = ImageFont.load_default()

            for row_idx, q_info in enumerate(selected_queries):
                q_rec = q_info["record"]
                q_idx = q_info["index"]
                q_subject = q_info["subject_id"]
                q_view = q_info["view"]
                q_age = q_info["age"]
                q_bmi = q_info["bmi"]
                q_rank = q_info["rank"]
                
                view_str = q_view.capitalize()
                age_str = q_age.capitalize()
                if q_bmi == "bmi_plus10":
                    bmi_str = "BMI+10"
                elif q_bmi == "bmi_minus10":
                    bmi_str = "BMI-10"
                else:
                    bmi_str = "Normal"
                label_text = f"S_{q_subject} | {view_str} | {age_str} | {bmi_str} | R{q_rank + 1}"

                q_path = GEN_DIR / f"{get_rel_stem(q_rec['filename'])}.png"
                q_img = Image.open(q_path).convert("RGB").resize((300, 300))
                q_draw = ImageDraw.Draw(q_img)
                q_draw.rectangle([0, 0, 300, 30], fill="black")
                q_draw.text((10, 8), label_text, fill="white", font=font)
                
                # Create a folder for this query
                query_folder = p_dir / f"row_{row_idx + 1}_S_{q_subject}_{q_view}"
                query_folder.mkdir(parents=True, exist_ok=True)
                # Save query image
                q_img.save(query_folder / "00_query.png")
                
                canvas.paste(q_img, (0, row_idx * 300))

                filtered_gal, is_match_l = get_gallery_for_query(q_rec, gallery_pool, protocol_idx)
                filtered_indices = [path_to_pool_idx[item["path"]] for item in filtered_gal]
                            
                q_emb_single = backbones[best_backbone][0][q_idx]
                gal_emb_filtered = backbones[best_backbone][1][filtered_indices]
                
                sims = torch.matmul(q_emb_single.unsqueeze(0), gal_emb_filtered.t()).squeeze(0).numpy()
                ranked_indices = np.argsort(sims)[::-1]
                
                for col_idx in range(min(10, len(ranked_indices))):
                    rank_gal_idx = ranked_indices[col_idx]
                    sim = sims[rank_gal_idx]
                    gal_item = filtered_gal[rank_gal_idx]
                    is_match = is_match_l[rank_gal_idx]
                    
                    g_img = Image.open(gal_item["path"]).convert("RGB").resize((300, 300))
                    g_draw = ImageDraw.Draw(g_img)
                    
                    if is_match:
                        g_draw.rectangle([0, 0, 299, 299], outline=(0, 255, 0), width=6)
                        
                    g_draw.rectangle([0, 0, 300, 30], fill="black")
                    g_draw.text((10, 8), f"Rank {col_idx+1} | Sim: {sim:.3f}", fill="white", font=font)
                    
                    g_sub, _, _, _ = parse_metadata(gal_item["path"])
                    g_draw.rectangle([0, 270, 300, 300], fill="black")
                    g_draw.text((10, 275), f"S_{g_sub}", fill="lightgreen" if is_match else "white", font=font)
                    
                    # Save ranked gallery image
                    g_img.save(query_folder / f"{col_idx + 1:02d}_rank_{col_idx + 1}.png")
                    
                    canvas.paste(g_img, ((col_idx + 1) * 300, row_idx * 300))
                    
            grid_path = p_dir / "retrieval_grid_8x11.png"
            canvas.save(grid_path)
            print(f"  [INFO] Saved visualization grid to {grid_path}")
            print(f"  [INFO] Saved individual query folders in {p_dir}")

        # =========================================================================
        # EXECUTE PROTOCOL #1: FULL TRAIN + TEST GALLERY
        # =========================================================================
        full_train_test_pool = train_items + test_items
        pool1_emb = {
            "FaceNet": torch.cat([train_facenet, test_facenet], dim=0),
            "ArcFace": torch.cat([train_arcface, test_arcface], dim=0),
            "VggFace": torch.cat([train_vggface, test_vggface], dim=0)
        }
        desc1 = ("Protocol 1: Full Train + Test Gallery Search\n"
                "Gallery contains all real training images and real test images.\n"
                "For each query, the query subject's target and its age variations (same view and BMI) are kept, but other 15 variations of the query subject are removed.")
        run_protocol_evaluation(1, "Protocol 1 (Full Train + Test Gallery)", "proto1",
                                full_train_test_pool, pool1_emb, description=desc1)

        # =========================================================================
        # EXECUTE PROTOCOL #2: FULL TEST GALLERY
        # =========================================================================
        pool2_emb = {
            "FaceNet": test_facenet,
            "ArcFace": test_arcface,
            "VggFace": test_vggface
        }
        desc2 = ("Protocol 2: Full Test Gallery Search\n"
                "Gallery contains all real test images.\n"
                "For each query, the query subject's target and its age variations (same view and BMI) are kept, but other 15 variations of the query subject are removed.")
        run_protocol_evaluation(2, "Protocol 2 (Full Test Gallery)", "proto2",
                                test_items, pool2_emb, description=desc2)

        # =========================================================================
        # EXECUTE PROTOCOL #3: TEST GALLERY SAME VARIATION
        # =========================================================================
        desc3 = ("Protocol 3: Test Gallery Same Variation Search (View Independent)\n"
                "Gallery contains only the same age and BMI condition target images of other test subjects (both frontal and lateral allowed).\n"
                "The query subject's target and its age variations (same view and BMI) are kept as positive matches.")
        run_protocol_evaluation(3, "Protocol 3 (Test Gallery Same Variation)", "proto3",
                                test_items, pool2_emb, description=desc3)

        # =========================================================================
        # EXECUTE PROTOCOL #4: TEST GALLERY SAME VARIATION + VIEW
        # =========================================================================
        desc4 = ("Protocol 4: Test Gallery Same Variation Search (Same View)\n"
                "Gallery contains only the same age, BMI condition, and view target images of other test subjects.\n"
                "The query subject's target and its age variations (same view and BMI) are kept as positive matches.")
        run_protocol_evaluation(4, "Protocol 4 (Test Gallery Same Variation - Same View)", "proto4",
                                test_items, pool2_emb, description=desc4)

        print("\n[DONE] evaluate_multi_gallery_protocols.py executed successfully.")

    if __name__ == "__main__":
        main()
