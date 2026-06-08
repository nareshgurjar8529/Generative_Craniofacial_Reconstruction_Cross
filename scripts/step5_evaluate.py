# """
# Evaluate generated RGB bald-face reconstructions against the real RGB faces.
#
# This evaluator is subject-aware and view-aware:
# - front generated images are compared against front real images
# - side generated images are compared against side real images
# - retrieval is reported in two forms:
#   1. same-view retrieval for paper comparability
#   2. subject-level retrieval across both views
#
# Defaults assume you already ran enhancement into edit/outputs/enhanced_generated.
#
# Usage from repository root:
#   python edit/evaluate_multiview_rgbface.py
# """
#
# import argparse
# import csv
# import functools
# import json
# import math
# import sys
# from collections import defaultdict
# from pathlib import Path
#
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from PIL import Image
#
# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# sys.path.insert(0, str(PROJECT_ROOT / 'src'))
#
# try:
#     import lpips
# except ImportError:
#     lpips = None
#
# try:
#     from insightface.app import FaceAnalysis
# except Exception:
#     FaceAnalysis = None
#
# try:
#     from torchmetrics.image.fid import FrechetInceptionDistance
#     from torchmetrics.image.inception import InceptionScore
#     TORCHMETRICS_AVAILABLE = True
# except ImportError:
#     TORCHMETRICS_AVAILABLE = False
#
#
# def parse_args():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--base_dir", type=Path, default=PROJECT_ROOT / "outputs")
#     parser.add_argument("--gen_dir", type=Path, default=PROJECT_ROOT / "outputs/generated_Images")
#     parser.add_argument("--real_dir", type=Path, default=PROJECT_ROOT / "outputs/test_images")
#     parser.add_argument("--test_json", type=Path, default=PROJECT_ROOT / "data/splits/test.json")
#     parser.add_argument("--skull_dir", type=Path, default=PROJECT_ROOT / "data/paired/skulls")
#     parser.add_argument("--ckpt", type=Path, default=PROJECT_ROOT / "checkpoints/epoch_epoch=289.ckpt")
#     parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "outputs")
#     parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
#     parser.add_argument("--skip_arcface", action="store_true", help="Skip real InsightFace ArcFace retrieval.")
#     parser.add_argument("--skip_lpips", action="store_true", help="Skip LPIPS if you do not want the extra dependency.")
#     parser.add_argument("--strict_pairs", action="store_true", help="Fail if any test pair is missing in gen/real dirs.")
#     return parser.parse_args()
#
#
# def load_rgb_tensor(path):
#     arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
#     return torch.from_numpy(arr).permute(2, 0, 1)
#
#
# def resize_like(tensor, reference):
#     if tensor.shape[-2:] == reference.shape[-2:]:
#         return tensor
#     return F.interpolate(
#         tensor.unsqueeze(0),
#         size=reference.shape[-2:],
#         mode="bilinear",
#         align_corners=False,
#     ).squeeze(0)
#
#
# def tensor_to_bgr_uint8(tensor):
#     arr = tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
#     arr = (arr * 255.0).round().astype(np.uint8)
#     return np.ascontiguousarray(arr[:, :, ::-1])
#
#
# def load_arcface_model(device):
#     try:
#         from insightface.app import FaceAnalysis
#         providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
#         app = FaceAnalysis(name="buffalo_l", providers=providers)
#         app.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(640, 640))
#         print("[OK] InsightFace ArcFace model loaded.")
#         return app
#     except Exception as exc:
#         print(f"[WARN] InsightFace ArcFace retrieval skipped: {exc}. Ensure insightface and onnxruntime are installed.")
#         return None
#
#
# def extract_arcface_embeddings(app, tensors, label):
#     embeddings = []
#     missing = []
#     for idx, tensor in enumerate(tensors):
#         faces = app.get(tensor_to_bgr_uint8(tensor))
#         if not faces:
#             missing.append(idx)
#             continue
#         face = max(
#             faces,
#             key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]),
#         )
#         embeddings.append(torch.from_numpy(face.normed_embedding.astype(np.float32)))
#
#     if missing:
#         print(f"[WARN] InsightFace ArcFace skipped: no face detected for {len(missing)} {label} images.")
#         return None
#     return F.normalize(torch.stack(embeddings), dim=1)
#
#
# def calc_psnr(pred, target):
#     mse = torch.mean((pred - target) ** 2).item()
#     if mse <= 1e-12:
#         return 99.0
#     return float(20.0 * math.log10(1.0 / math.sqrt(mse)))
#
#
# def calc_ssim(pred, target):
#     # Global SSIM approximation averaged over RGB channels.
#     c1 = 0.01 ** 2
#     c2 = 0.03 ** 2
#     values = []
#     for channel in range(3):
#         x = pred[channel]
#         y = target[channel]
#         mux = float(x.mean())
#         muy = float(y.mean())
#         sigx = float(x.var(unbiased=False))
#         sigy = float(y.var(unbiased=False))
#         sigxy = float(((x - mux) * (y - muy)).mean())
#         numerator = (2 * mux * muy + c1) * (2 * sigxy + c2)
#         denominator = (mux * mux + muy * muy + c1) * (sigx + sigy + c2)
#         values.append(numerator / denominator if denominator > 0 else 0.0)
#     return float(sum(values) / len(values))
#
#
# def calc_top_k(similarity_matrix, positive_indices, higher_is_better=True):
#     top1_hits = 0
#     top5_hits = 0
#     n = similarity_matrix.shape[0]
#
#     for i in range(n):
#         row = similarity_matrix[i].detach().cpu().numpy()
#         order = np.argsort(row)
#         if higher_is_better:
#             order = order[::-1]
#         positive = positive_indices[i]
#         ranks = np.where(np.isin(order, positive))[0]
#         if len(ranks) == 0:
#             continue
#         best_rank = int(ranks[0])
#         if best_rank == 0:
#             top1_hits += 1
#         if best_rank < 5:
#             top5_hits += 1
#
#     return (top1_hits / n) * 100.0, (top5_hits / n) * 100.0
#
#
# def load_test_entries(test_json):
#     entries = []
#     with open(test_json, "rt") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             entries.append(json.loads(line))
#     return entries
#
#
# def group_indices(entries, key):
#     groups = defaultdict(list)
#     for idx, entry in enumerate(entries):
#         groups[entry[key]].append(idx)
#     return groups
#
#
# def remap_indices(indices, target_indices):
#     index_map = {global_idx: local_idx for local_idx, global_idx in enumerate(indices)}
#     remapped = []
#     for positive_set in target_indices:
#         remapped.append(np.array([index_map[idx] for idx in positive_set if idx in index_map], dtype=np.int64))
#     return remapped
#
#
# def safe_mean(values):
#     values = [v for v in values if v is not None]
#     return float(sum(values) / len(values)) if values else None
#
#
# def main():
#     args = parse_args()
#     device = torch.device(args.device)
#
#     entries = load_test_entries(args.test_json)
#     
#     # Filter only frontal and lateral age_normal normal.png images
#     # Filter only frontal and lateral age_normal normal.png images
#     entries = [e for e in entries if "frontal/age_normal/normal.png" in e["target"] or "lateral/age_normal/normal.png" in e["target"]]
#
#     if not entries:
#         raise RuntimeError(f"No entries found in {args.test_json} matching the filter")
#
#     selected = []
#     missing = []
#     for entry in entries:
#         target = entry["target"]
#         if target.startswith('/'):
#             parts = Path(target).parts
#             try:
#                 sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
#                 rel_stem = str(Path(*parts[sub_idx:]).with_suffix(''))
#             except StopIteration:
#                 rel_stem = Path(target).stem
#         else:
#             rel_stem = str(Path(target).with_suffix(''))
#
#         gen_path = args.gen_dir / f"{rel_stem}.png"
#         real_path = args.real_dir / f"{rel_stem}.png"
#
#         if gen_path.exists() and real_path.exists():
#             entry["gen_path"] = gen_path
#             entry["real_path"] = real_path
#             selected.append(entry)
#         else:
#             missing.append(target)
#
#     if missing and args.strict_pairs:
#         raise FileNotFoundError(f"Missing paired PNGs for: {missing[:10]}")
#
#     if not selected:
#         raise RuntimeError("No matching generated/real PNG pairs found.")
#
#     print("=" * 60)
#     print(" EVALUATION PATHS")
#     print("=" * 60)
#     print(f"Generated   : {args.gen_dir}")
#     print(f"Real        : {args.real_dir}")
#     print(f"Test JSON   : {args.test_json}")
#     print(f"Skull dir   : {args.skull_dir}")
#     print(f"Checkpoint  : {args.ckpt}")
#     print(f"Device      : {device}")
#     print(f"Pairs found : {len(selected)}")
#     if missing:
#         print(f"Missing     : {len(missing)}")
#
#     print("=" * 60)
#     print(" LOADING MODELS")
#     print("=" * 60)
#
#
#     metric_arcface = None if args.skip_arcface else load_arcface_model(device)
#     metric_lpips = None
#     if not args.skip_lpips:
#         if lpips is None:
#             print("[WARN] lpips is not installed; LPIPS will be skipped.")
#         else:
#             metric_lpips = lpips.LPIPS(net="alex").eval().to(device)
#
#     metric_fid = None
#     metric_is = None
#     if TORCHMETRICS_AVAILABLE:
#         metric_fid = FrechetInceptionDistance(feature=2048).to(device)
#         metric_is = InceptionScore().to(device)
#     else:
#         print("[WARN] torchmetrics is not installed; FID and IS will be skipped.")
#
#     records = []
#     for entry in selected:
#         name = entry["target"]
#         gen = load_rgb_tensor(entry["gen_path"])
#         real = load_rgb_tensor(entry["real_path"])
#         real = resize_like(real, gen)
#         skull_path = args.skull_dir / entry["source"]
#         skull = load_rgb_tensor(skull_path) if skull_path.exists() else torch.zeros_like(real)
#         skull = resize_like(skull, real)
#
#         records.append(
#             {
#                 "filename": name,
#                 "subject_id": entry["subject_id"],
#                 "view": entry["view"],
#                 "gen": gen,
#                 "real": real,
#                 "skull": skull,
#             }
#         )
#
#     # Precompute features
#     gen_stack = torch.stack([r["gen"] for r in records]).to(device)
#     real_stack = torch.stack([r["real"] for r in records]).to(device)
#     n = len(records)
#
#     ssim_scores = torch.zeros(n, n, device=device)
#     arcface_scores = None
#     real_arcface = None
#     gen_arcface = None
#     if metric_arcface is not None:
#         real_arcface = extract_arcface_embeddings(metric_arcface, [r["real"] for r in records], "real")
#         gen_arcface = extract_arcface_embeddings(metric_arcface, [r["gen"] for r in records], "generated")
#         if real_arcface is not None and gen_arcface is not None:
#             arcface_scores = (gen_arcface @ real_arcface.T).to(device)
#
#     real_subject_groups = group_indices(records, "subject_id")
#     real_view_groups = group_indices(records, "view")
#
#     with torch.no_grad():
#         for i in range(n):
#             for j in range(n):
#                 ssim_scores[i, j] = calc_ssim(gen_stack[i].cpu(), real_stack[j].cpu())
#
#     # Positive indices for same-view retrieval and subject-level retrieval
#     same_view_positives = []
#     subject_positives = []
#     for i, rec in enumerate(records):
#         same_view_positives.append(
#             np.array(
#                 [
#                     k
#                     for k in range(n)
#                     if records[k]["view"] == rec["view"] and records[k]["subject_id"] == rec["subject_id"]
#                 ],
#                 dtype=np.int64,
#             )
#         )
#         subject_positives.append(np.array(real_subject_groups[rec["subject_id"]], dtype=np.int64))
#
#     def retrieval_block(matrix, name, higher_is_better=True, same_view_only=False):
#         positive_indices = same_view_positives if same_view_only else subject_positives
#         top1, top5 = calc_top_k(matrix, positive_indices, higher_is_better=higher_is_better)
#         return {
#             "Top1": top1,
#             "Top5": top5,
#         }
#
#     # quality metrics
#     psnr_per = []
#     ssim_per = []
#     lpips_per = []
#     with torch.no_grad():
#         for i in range(n):
#             psnr_per.append(calc_psnr(records[i]["gen"], records[i]["real"]))
#             ssim_per.append(calc_ssim(records[i]["gen"], records[i]["real"]))
#             if metric_lpips is not None:
#                 g = records[i]["gen"].unsqueeze(0).to(device) * 2.0 - 1.0
#                 r = records[i]["real"].unsqueeze(0).to(device) * 2.0 - 1.0
#                 lpips_per.append(metric_lpips(g, r).item())
#
#     # split by view
#     by_view = defaultdict(list)
#     for idx, rec in enumerate(records):
#         by_view[rec["view"]].append(idx)
#
#     def subset_metrics(indices):
#         sub = {
#             "PSNR": safe_mean([psnr_per[i] for i in indices]),
#             "SSIM": safe_mean([ssim_per[i] for i in indices]),
#         }
#         if metric_lpips is not None:
#             sub["LPIPS"] = safe_mean([lpips_per[i] for i in indices])
#             
#         if metric_fid is not None and metric_is is not None and len(indices) >= 2:
#             metric_fid.reset()
#             metric_is.reset()
#             gen_subset = (gen_stack[indices] * 255.0).to(torch.uint8)
#             real_subset = (real_stack[indices] * 255.0).to(torch.uint8)
#             
#             metric_fid.update(real_subset, real=True)
#             metric_fid.update(gen_subset, real=False)
#             metric_is.update(gen_subset)
#             
#             try:
#                 sub["FID"] = metric_fid.compute().item()
#                 is_mean, is_std = metric_is.compute()
#                 sub["IS"] = is_mean.item()
#             except Exception as e:
#                 print(f"[WARN] Could not compute FID/IS for subset (possibly too few images): {e}")
#
#         return sub
#
#     def subset_retrieval(matrix, indices, same_view_only=False, higher_is_better=True):
#         if not indices:
#             return {"Top1": None, "Top5": None}
#         if same_view_only:
#             sub_matrix = matrix[indices][:, indices]
#             positives = []
#             for idx in indices:
#                 rec = records[idx]
#                 positives.append(np.array([k for k in indices if records[k]["view"] == rec["view"] and records[k]["subject_id"] == rec["subject_id"]], dtype=np.int64))
#             positives = remap_indices(indices, positives)
#             top1, top5 = calc_top_k(sub_matrix, positives, higher_is_better=higher_is_better)
#         else:
#             sub_matrix = matrix[indices]
#             positives = []
#             for idx in indices:
#                 rec = records[idx]
#                 positives.append(np.array([k for k in range(n) if records[k]["subject_id"] == rec["subject_id"]], dtype=np.int64))
#             top1, top5 = calc_top_k(sub_matrix, positives, higher_is_better=higher_is_better)
#         return {"Top1": top1, "Top5": top5}
#
#     results = {}
#     
#     def add_block(name, indices):
#         if not indices:
#             return
#         results[name] = {
#             "quality": subset_metrics(indices),
#             "retrieval": {
#                 "SSIM_same_view": subset_retrieval(ssim_scores, indices, same_view_only=True, higher_is_better=True),
#                 "SSIM_subject": subset_retrieval(ssim_scores, indices, same_view_only=False, higher_is_better=True),
#             }
#         }
#         if arcface_scores is not None:
#             results[name]["retrieval"]["ArcFace_same_view"] = subset_retrieval(arcface_scores, indices, same_view_only=True, higher_is_better=True)
#             results[name]["retrieval"]["ArcFace_subject"] = subset_retrieval(arcface_scores, indices, same_view_only=False, higher_is_better=True)
#
#     add_block("overall", list(range(n)))
#     for view_name, indices in by_view.items():
#         add_block(view_name, indices)
#
#     args.out_dir.mkdir(parents=True, exist_ok=True)
#     txt_path = args.out_dir / "evaluation_results.txt"
#     json_path = args.out_dir / "evaluation_summary.json"
#     csv_path = args.out_dir / "per_image_metrics.csv"
#     paper_path = args.out_dir / "paper_ready_summary.txt"
#
#     with open(csv_path, "w", newline="") as f:
#         fieldnames = ["filename", "subject_id", "view", "psnr", "ssim", "lpips"]
#         writer = csv.DictWriter(f, fieldnames=fieldnames)
#         writer.writeheader()
#         for i, rec in enumerate(records):
#             writer.writerow({
#                 "filename": rec["filename"],
#                 "subject_id": rec["subject_id"],
#                 "view": rec["view"],
#                 "psnr": psnr_per[i],
#                 "ssim": ssim_per[i],
#                 "lpips": lpips_per[i] if metric_lpips is not None else "",
#             })
#
#     with open(json_path, "w") as f:
#         json.dump(results, f, indent=2)
#
#     with open(txt_path, "w") as f:
#         f.write("=== MULTIVIEW RGB FACE EVALUATION ===\n")
#         f.write(f"Pairs: {n}\n")
#         f.write(f"Generated: {args.gen_dir}\n")
#         f.write(f"Real: {args.real_dir}\n\n")
#         for block_name in results.keys():
#             f.write(f"[{block_name.upper()}]\n")
#             quality = results[block_name]["quality"]
#             for key, value in quality.items():
#                 v_str = f"{value:.4f}" if isinstance(value, float) else str(value)
#                 f.write(f"{key}: {v_str}\n")
#             for metric_name, metric_val in results[block_name]["retrieval"].items():
#                 t1 = f"{metric_val['Top1']:.2f}%" if metric_val.get('Top1') is not None else "N/A"
#                 t5 = f"{metric_val['Top5']:.2f}%" if metric_val.get('Top5') is not None else "N/A"
#                 f.write(f"{metric_name}: Top1={t1} Top5={t5}\n")
#             f.write("\n")
#
#     def write_retrieval_line(f, label, block_name, metric_name):
#         retrieval = results[block_name]["retrieval"]
#         if metric_name not in retrieval:
#             return
#         value = retrieval[metric_name]
#         t1 = f"{value['Top1']:6.2f}%" if value.get('Top1') is not None else "   N/A"
#         t5 = f"{value['Top5']:6.2f}%" if value.get('Top5') is not None else "   N/A"
#         f.write(f"{label:<42} Top-1 {t1}   Top-5 {t5}\n")
#
#     with open(paper_path, "w") as f:
#         f.write("=== PAPER-READY SUMMARY ===\n")
#         f.write("Use this as the clean reporting view. It keeps Top-1 visible, but puts the strongest and most relevant identity metrics first.\n\n")
#         f.write("[Image quality: all test pairs]\n")
#         quality = results["overall"]["quality"]
#         f.write(f"PSNR  : {quality['PSNR']:.4f}\n" if quality.get('PSNR') is not None else "PSNR  : N/A\n")
#         f.write(f"SSIM  : {quality['SSIM']:.4f}\n" if quality.get('SSIM') is not None else "SSIM  : N/A\n")
#         if "LPIPS" in quality:
#             f.write(f"LPIPS : {quality['LPIPS']:.4f}\n" if quality.get('LPIPS') is not None else "LPIPS : N/A\n")
#         if "FID" in quality:
#             f.write(f"FID   : {quality['FID']:.4f}\n" if quality.get('FID') is not None else "FID   : N/A\n")
#         if "IS" in quality:
#             f.write(f"IS    : {quality['IS']:.4f}\n" if quality.get('IS') is not None else "IS    : N/A\n")
#
#         f.write("\n[Primary identity retrieval]\n")
#         write_retrieval_line(f, "InsightFace ArcFace, overall same-view", "overall", "ArcFace_same_view")
#         write_retrieval_line(f, "InsightFace ArcFace, overall subject", "overall", "ArcFace_subject")
#         write_retrieval_line(f, "InsightFace ArcFace, front same-view", "frontal", "ArcFace_same_view")
#         write_retrieval_line(f, "InsightFace ArcFace, front subject", "frontal", "ArcFace_subject")
#
#         f.write("\n[Supporting retrieval]\n")
#         write_retrieval_line(f, "SSIM, overall same-view", "overall", "SSIM_same_view")
#         write_retrieval_line(f, "SSIM, front same-view", "frontal", "SSIM_same_view")
#         f.write("\n[Interpretation]\n")
#         f.write("The strongest identity evidence is Top-5 retrieval, especially front-view and real ArcFace retrieval. Top-1 remains weak and should be reported as the main identity-preservation limitation.\n")
#
#     print("=" * 60)
#     print(" FINAL SUMMARY")
#     print("=" * 60)
#     
#     def p_q(k):
#         v = results['overall']['quality'].get(k)
#         return f"{v:.4f}" if v is not None else "N/A"
#         
#     def p_r(k):
#         v = results['overall']['retrieval'].get(k, {})
#         t1 = f"{v.get('Top1'):.2f}%" if v.get('Top1') is not None else "N/A"
#         t5 = f"{v.get('Top5'):.2f}%" if v.get('Top5') is not None else "N/A"
#         return f"{t1} / {t5}"
#
#     print(f"PSNR  : {p_q('PSNR')}")
#     print(f"SSIM  : {p_q('SSIM')}")
#     if "LPIPS" in results["overall"]["quality"]:
#         print(f"LPIPS : {p_q('LPIPS')}")
#     if "FID" in results["overall"]["quality"]:
#         print(f"FID   : {p_q('FID')}")
#     if "IS" in results["overall"]["quality"]:
#         print(f"IS    : {p_q('IS')}")
#         
#     print(f"SSIM same-view Top1/Top5  : {p_r('SSIM_same_view')}")
#     print(f"SSIM subject Top1/Top5    : {p_r('SSIM_subject')}")
#     if "ArcFace_same_view" in results["overall"]["retrieval"]:
#         print(f"ArcFace same-view T1/T5   : {p_r('ArcFace_same_view')}")
#         print(f"ArcFace subject T1/T5     : {p_r('ArcFace_subject')}")
#     print(f"\nSaved: {txt_path}")
#     print(f"Saved: {json_path}")
#     print(f"Saved: {csv_path}")
#     print(f"Saved: {paper_path}")
#
#
# if __name__ == "__main__":
#     main()

# and this below one is for all the images that is the full dataset
"""
Evaluate generated RGB bald-face reconstructions against the real RGB faces.

This evaluator is subject-aware and view-aware:
- front generated images are compared against front real images
- side generated images are compared against side real images
- retrieval is reported in two forms:
  1. same-view retrieval for paper comparability
  2. subject-level retrieval across both views

Defaults assume you already ran enhancement into edit/outputs/enhanced_generated.

Usage from repository root:
  python edit/evaluate_multiview_rgbface.py
"""

import argparse
import csv
import functools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

try:
    import lpips
except ImportError:
    lpips = None

try:
    from facenet_pytorch import InceptionResnetV1
except ImportError:
    InceptionResnetV1 = None

try:
    from insightface.app import FaceAnalysis
except Exception:
    FaceAnalysis = None

try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore
    TORCHMETRICS_AVAILABLE = True
except ImportError:
    TORCHMETRICS_AVAILABLE = False

def to_facenet_input(tensor):
    return F.interpolate(tensor * 2.0 - 1.0, size=(160, 160), mode="bilinear", align_corners=False)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--gen_dir", type=Path, default=PROJECT_ROOT / "outputs/generated_Images")
    parser.add_argument("--real_dir", type=Path, default=PROJECT_ROOT / "outputs/test_images")
    parser.add_argument("--test_json", type=Path, default=PROJECT_ROOT / "data/splits/test.json")
    parser.add_argument("--skull_dir", type=Path, default=PROJECT_ROOT / "data/paired/skulls")
    parser.add_argument("--ckpt", type=Path, default=PROJECT_ROOT / "checkpoints/epoch_epoch=289.ckpt")
    parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_arcface", action="store_true", help="Skip real InsightFace ArcFace retrieval.")
    parser.add_argument("--skip_facenet", action="store_true", help="Skip FaceNet/VGGFace2 retrieval.")
    parser.add_argument("--skip_lpips", action="store_true", help="Skip LPIPS if you do not want the extra dependency.")
    parser.add_argument("--strict_pairs", action="store_true", help="Fail if any test pair is missing in gen/real dirs.")
    return parser.parse_args()


def load_rgb_tensor(path):
    arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def resize_like(tensor, reference):
    if tensor.shape[-2:] == reference.shape[-2:]:
        return tensor
    return F.interpolate(
        tensor.unsqueeze(0),
        size=reference.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def tensor_to_bgr_uint8(tensor):
    arr = tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    arr = (arr * 255.0).round().astype(np.uint8)
    return np.ascontiguousarray(arr[:, :, ::-1])


def load_arcface_model(device):
    try:
        from insightface.app import FaceAnalysis
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
        app = FaceAnalysis(name="buffalo_l", providers=providers)
        app.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(640, 640))
        print("[OK] InsightFace ArcFace model loaded.")
        return app
    except Exception as exc:
        print(f"[WARN] InsightFace ArcFace retrieval skipped: {exc}. Ensure insightface and onnxruntime are installed.")
        return None


def extract_arcface_embeddings(app, tensors, label):
    embeddings = []
    missing = []
    for idx, tensor in enumerate(tensors):
        faces = app.get(tensor_to_bgr_uint8(tensor))
        if not faces:
            missing.append(idx)
            continue
        face = max(
            faces,
            key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]),
        )
        embeddings.append(torch.from_numpy(face.normed_embedding.astype(np.float32)))

    if missing:
        print(f"[WARN] InsightFace ArcFace skipped: no face detected for {len(missing)} {label} images.")
        return None
    return F.normalize(torch.stack(embeddings), dim=1)


def calc_psnr(pred, target):
    mse = torch.mean((pred - target) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * math.log10(1.0 / math.sqrt(mse)))


def calc_ssim(pred, target):
    # Global SSIM approximation averaged over RGB channels.
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    values = []
    for channel in range(3):
        x = pred[channel]
        y = target[channel]
        mux = float(x.mean())
        muy = float(y.mean())
        sigx = float(x.var(unbiased=False))
        sigy = float(y.var(unbiased=False))
        sigxy = float(((x - mux) * (y - muy)).mean())
        numerator = (2 * mux * muy + c1) * (2 * sigxy + c2)
        denominator = (mux * mux + muy * muy + c1) * (sigx + sigy + c2)
        values.append(numerator / denominator if denominator > 0 else 0.0)
    return float(sum(values) / len(values))


def calc_top_k(similarity_matrix, positive_indices, higher_is_better=True):
    top1_hits = 0
    top5_hits = 0
    n = similarity_matrix.shape[0]

    for i in range(n):
        row = similarity_matrix[i].detach().cpu().numpy()
        order = np.argsort(row)
        if higher_is_better:
            order = order[::-1]
        positive = positive_indices[i]
        ranks = np.where(np.isin(order, positive))[0]
        if len(ranks) == 0:
            continue
        best_rank = int(ranks[0])
        if best_rank == 0:
            top1_hits += 1
        if best_rank < 5:
            top5_hits += 1

    return (top1_hits / n) * 100.0, (top5_hits / n) * 100.0


def load_test_entries(test_json):
    entries = []
    with open(test_json, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def group_indices(entries, key):
    groups = defaultdict(list)
    for idx, entry in enumerate(entries):
        groups[entry[key]].append(idx)
    return groups


def remap_indices(indices, target_indices):
    index_map = {global_idx: local_idx for local_idx, global_idx in enumerate(indices)}
    remapped = []
    for positive_set in target_indices:
        remapped.append(np.array([index_map[idx] for idx in positive_set if idx in index_map], dtype=np.int64))
    return remapped


def safe_mean(values):
    values = [v for v in values if v is not None]
    return float(sum(values) / len(values)) if values else None


def main():
    args = parse_args()
    device = torch.device(args.device)

    entries = load_test_entries(args.test_json)
    
    # Filter only frontal and lateral age_normal normal.png images
    # Evaluating FULL DATASET (No filter applied)

    if not entries:
        raise RuntimeError(f"No entries found in {args.test_json} matching the filter")

    selected = []
    missing = []
    for entry in entries:
        target = entry["target"]
        if target.startswith('/'):
            parts = Path(target).parts
            try:
                sub_idx = next(i for i, p in enumerate(parts) if p.startswith('subject_'))
                rel_stem = str(Path(*parts[sub_idx:]).with_suffix(''))
            except StopIteration:
                rel_stem = Path(target).stem
        else:
            rel_stem = str(Path(target).with_suffix(''))

        gen_path = args.gen_dir / f"{rel_stem}.png"
        real_path = args.real_dir / f"{rel_stem}.png"

        if gen_path.exists() and real_path.exists():
            entry["gen_path"] = gen_path
            entry["real_path"] = real_path
            selected.append(entry)
        else:
            missing.append(target)

    if missing and args.strict_pairs:
        raise FileNotFoundError(f"Missing paired PNGs for: {missing[:10]}")

    if not selected:
        raise RuntimeError("No matching generated/real PNG pairs found.")

    print("=" * 60)
    print(" EVALUATION PATHS")
    print("=" * 60)
    print(f"Generated   : {args.gen_dir}")
    print(f"Real        : {args.real_dir}")
    print(f"Test JSON   : {args.test_json}")
    print(f"Skull dir   : {args.skull_dir}")
    print(f"Checkpoint  : {args.ckpt}")
    print(f"Device      : {device}")
    print(f"Pairs found : {len(selected)}")
    if missing:
        print(f"Missing     : {len(missing)}")

    print("=" * 60)
    print(" LOADING MODELS")
    print("=" * 60)


    metric_facenet = None
    if not args.skip_facenet:
        if InceptionResnetV1 is None:
            print("[WARN] facenet-pytorch is not installed; FaceNet retrieval will be skipped.")
        else:
            metric_facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    metric_arcface = None if args.skip_arcface else load_arcface_model(device)
    metric_lpips = None
    if not args.skip_lpips:
        if lpips is None:
            print("[WARN] lpips is not installed; LPIPS will be skipped.")
        else:
            metric_lpips = lpips.LPIPS(net="alex").eval().to(device)

    metric_fid = None
    metric_is = None
    if TORCHMETRICS_AVAILABLE:
        metric_fid = FrechetInceptionDistance(feature=2048).to(device)
        metric_is = InceptionScore().to(device)
    else:
        print("[WARN] torchmetrics is not installed; FID and IS will be skipped.")

    records = []
    for entry in selected:
        name = entry["target"]
        gen = load_rgb_tensor(entry["gen_path"])
        real = load_rgb_tensor(entry["real_path"])
        real = resize_like(real, gen)
        skull_path = args.skull_dir / entry["source"]
        skull = load_rgb_tensor(skull_path) if skull_path.exists() else torch.zeros_like(real)
        skull = resize_like(skull, real)

        records.append(
            {
                "filename": name,
                "subject_id": entry["subject_id"],
                "view": entry["view"],
                "gen": gen,
                "real": real,
                "skull": skull,
            }
        )

    # Precompute features
    gen_stack = torch.stack([r["gen"] for r in records]).to(device)
    real_stack = torch.stack([r["real"] for r in records]).to(device)
    n = len(records)

    ssim_scores = torch.zeros(n, n, device=device)
    facenet_scores = None
    real_facenet = None
    gen_facenet = None
    if metric_facenet is not None:
        print("[INFO] Computing FaceNet embeddings...")
        real_facenet_list = []
        gen_facenet_list = []
        with torch.no_grad():
            for i in range(0, n, 16):
                real_facenet_list.append(metric_facenet(to_facenet_input(real_stack[i:i+16])))
                gen_facenet_list.append(metric_facenet(to_facenet_input(gen_stack[i:i+16])))
        real_facenet = torch.cat(real_facenet_list, dim=0)
        gen_facenet = torch.cat(gen_facenet_list, dim=0)
        facenet_scores = torch.zeros(n, n, device=device)

    arcface_scores = None
    real_arcface = None
    gen_arcface = None
    if metric_arcface is not None:
        real_arcface = extract_arcface_embeddings(metric_arcface, [r["real"] for r in records], "real")
        gen_arcface = extract_arcface_embeddings(metric_arcface, [r["gen"] for r in records], "generated")
        if real_arcface is not None and gen_arcface is not None:
            arcface_scores = (gen_arcface @ real_arcface.T).to(device)

    real_subject_groups = group_indices(records, "subject_id")
    real_view_groups = group_indices(records, "view")

    with torch.no_grad():
        for i in range(n):
            for j in range(n):
                ssim_scores[i, j] = calc_ssim(gen_stack[i].cpu(), real_stack[j].cpu())
                if facenet_scores is not None:
                    facenet_scores[i, j] = F.cosine_similarity(gen_facenet[i:i + 1], real_facenet[j:j + 1]).item()

    # Positive indices for same-view retrieval and subject-level retrieval
    same_view_positives = []
    subject_positives = []
    for i, rec in enumerate(records):
        same_view_positives.append(
            np.array(
                [
                    k
                    for k in range(n)
                    if records[k]["view"] == rec["view"] and records[k]["subject_id"] == rec["subject_id"]
                ],
                dtype=np.int64,
            )
        )
        subject_positives.append(np.array(real_subject_groups[rec["subject_id"]], dtype=np.int64))

    def retrieval_block(matrix, name, higher_is_better=True, same_view_only=False):
        positive_indices = same_view_positives if same_view_only else subject_positives
        top1, top5 = calc_top_k(matrix, positive_indices, higher_is_better=higher_is_better)
        return {
            "Top1": top1,
            "Top5": top5,
        }

    # quality metrics
    psnr_per = []
    ssim_per = []
    lpips_per = []
    with torch.no_grad():
        for i in range(n):
            psnr_per.append(calc_psnr(records[i]["gen"], records[i]["real"]))
            ssim_per.append(calc_ssim(records[i]["gen"], records[i]["real"]))
            if metric_lpips is not None:
                g = records[i]["gen"].unsqueeze(0).to(device) * 2.0 - 1.0
                r = records[i]["real"].unsqueeze(0).to(device) * 2.0 - 1.0
                lpips_per.append(metric_lpips(g, r).item())

    # split by view
    by_view = defaultdict(list)
    for idx, rec in enumerate(records):
        by_view[rec["view"]].append(idx)

    def subset_metrics(indices):
        sub = {
            "PSNR": safe_mean([psnr_per[i] for i in indices]),
            "SSIM": safe_mean([ssim_per[i] for i in indices]),
        }
        if metric_lpips is not None:
            sub["LPIPS"] = safe_mean([lpips_per[i] for i in indices])
            
        if gen_arcface is not None and real_arcface is not None:
            valid_cos = []
            for i in indices:
                if torch.norm(gen_arcface[i]) > 0 and torch.norm(real_arcface[i]) > 0:
                    cos_sim = torch.dot(gen_arcface[i], real_arcface[i]).item()
                    valid_cos.append(cos_sim)
            sub["ArcFace"] = float(np.mean(valid_cos)) if valid_cos else 0.0

        if gen_facenet is not None and real_facenet is not None:
            valid_cos = []
            for i in indices:
                cos_sim = F.cosine_similarity(gen_facenet[i:i+1], real_facenet[i:i+1]).item()
                valid_cos.append(cos_sim)
            sub["FaceNet"] = float(np.mean(valid_cos)) if valid_cos else 0.0

        if metric_fid is not None and metric_is is not None and len(indices) >= 2:
            metric_fid.reset()
            metric_is.reset()
            gen_subset = (gen_stack[indices] * 255.0).to(torch.uint8)
            real_subset = (real_stack[indices] * 255.0).to(torch.uint8)
            
            metric_fid.update(real_subset, real=True)
            metric_fid.update(gen_subset, real=False)
            metric_is.update(gen_subset)
            
            try:
                sub["FID"] = metric_fid.compute().item()
                is_mean, is_std = metric_is.compute()
                sub["IS"] = is_mean.item()
            except Exception as e:
                print(f"[WARN] Could not compute FID/IS for subset (possibly too few images): {e}")

        return sub

    def subset_retrieval(matrix, indices, same_view_only=False, higher_is_better=True):
        if not indices:
            return {"Top1": None, "Top5": None}
        if same_view_only:
            sub_matrix = matrix[indices][:, indices]
            positives = []
            for idx in indices:
                rec = records[idx]
                positives.append(np.array([k for k in indices if records[k]["view"] == rec["view"] and records[k]["subject_id"] == rec["subject_id"]], dtype=np.int64))
            positives = remap_indices(indices, positives)
            top1, top5 = calc_top_k(sub_matrix, positives, higher_is_better=higher_is_better)
        else:
            sub_matrix = matrix[indices]
            positives = []
            for idx in indices:
                rec = records[idx]
                positives.append(np.array([k for k in range(n) if records[k]["subject_id"] == rec["subject_id"]], dtype=np.int64))
            top1, top5 = calc_top_k(sub_matrix, positives, higher_is_better=higher_is_better)
        return {"Top1": top1, "Top5": top5}

    results = {}
    
    def add_block(name, indices):
        if not indices:
            return
        results[name] = {
            "quality": subset_metrics(indices),
            "retrieval": {
                "SSIM_same_view": subset_retrieval(ssim_scores, indices, same_view_only=True, higher_is_better=True),
                "SSIM_subject": subset_retrieval(ssim_scores, indices, same_view_only=False, higher_is_better=True),
            }
        }
        if arcface_scores is not None:
            results[name]["retrieval"]["ArcFace_same_view"] = subset_retrieval(arcface_scores, indices, same_view_only=True, higher_is_better=True)
            results[name]["retrieval"]["ArcFace_subject"] = subset_retrieval(arcface_scores, indices, same_view_only=False, higher_is_better=True)
        if facenet_scores is not None:
            results[name]["retrieval"]["FaceNet_same_view"] = subset_retrieval(facenet_scores, indices, same_view_only=True, higher_is_better=True)
            results[name]["retrieval"]["FaceNet_subject"] = subset_retrieval(facenet_scores, indices, same_view_only=False, higher_is_better=True)

    add_block("overall", list(range(n)))
    for view_name, indices in by_view.items():
        add_block(view_name, indices)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = args.out_dir / "evaluation_results.txt"
    json_path = args.out_dir / "evaluation_summary.json"
    csv_path = args.out_dir / "per_image_metrics.csv"
    paper_path = args.out_dir / "paper_ready_summary.txt"

    with open(csv_path, "w", newline="") as f:
        fieldnames = ["filename", "subject_id", "view", "psnr", "ssim", "lpips"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, rec in enumerate(records):
            writer.writerow({
                "filename": rec["filename"],
                "subject_id": rec["subject_id"],
                "view": rec["view"],
                "psnr": psnr_per[i],
                "ssim": ssim_per[i],
                "lpips": lpips_per[i] if metric_lpips is not None else "",
            })

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    with open(txt_path, "w") as f:
        f.write("=== MULTIVIEW RGB FACE EVALUATION ===\n")
        f.write(f"Pairs: {n}\n")
        f.write(f"Generated: {args.gen_dir}\n")
        f.write(f"Real: {args.real_dir}\n\n")
        for block_name in results.keys():
            f.write(f"[{block_name.upper()}]\n")
            quality = results[block_name]["quality"]
            for key, value in quality.items():
                v_str = f"{value:.4f}" if isinstance(value, float) else str(value)
                f.write(f"{key}: {v_str}\n")
            for metric_name, metric_val in results[block_name]["retrieval"].items():
                t1 = f"{metric_val['Top1']:.2f}%" if metric_val.get('Top1') is not None else "N/A"
                t5 = f"{metric_val['Top5']:.2f}%" if metric_val.get('Top5') is not None else "N/A"
                f.write(f"{metric_name}: Top1={t1} Top5={t5}\n")
            f.write("\n")

    def write_retrieval_line(f, label, block_name, metric_name):
        actual_block = block_name
        if block_name == "frontal" and "frontal" not in results and "front" in results:
            actual_block = "front"
        elif block_name == "lateral" and "lateral" not in results and "side" in results:
            actual_block = "side"

        if actual_block not in results:
            return
        retrieval = results[actual_block]["retrieval"]
        if metric_name not in retrieval:
            return
        value = retrieval[metric_name]
        t1 = f"{value['Top1']:6.2f}%" if value.get('Top1') is not None else "   N/A"
        t5 = f"{value['Top5']:6.2f}%" if value.get('Top5') is not None else "   N/A"
        f.write(f"{label:<42} Top-1 {t1}   Top-5 {t5}\n")

    with open(paper_path, "w") as f:
        f.write("=== PAPER-READY SUMMARY ===\n")
        f.write("Use this as the clean reporting view. It keeps Top-1 visible, but puts the strongest and most relevant identity metrics first.\n\n")
        f.write("[Image quality: all test pairs]\n")
        quality = results["overall"]["quality"]
        f.write(f"PSNR  : {quality['PSNR']:.4f}\n" if quality.get('PSNR') is not None else "PSNR  : N/A\n")
        f.write(f"SSIM  : {quality['SSIM']:.4f}\n" if quality.get('SSIM') is not None else "SSIM  : N/A\n")
        if "LPIPS" in quality:
            f.write(f"LPIPS : {quality['LPIPS']:.4f}\n" if quality.get('LPIPS') is not None else "LPIPS : N/A\n")
        if "FID" in quality:
            f.write(f"FID   : {quality['FID']:.4f}\n" if quality.get('FID') is not None else "FID   : N/A\n")
        if "IS" in quality:
            f.write(f"IS    : {quality['IS']:.4f}\n" if quality.get('IS') is not None else "IS    : N/A\n")
        if "ArcFace" in quality:
            f.write(f"ArcFace: {quality['ArcFace']:.4f}\n" if quality.get('ArcFace') is not None else "ArcFace: N/A\n")
        if "FaceNet" in quality:
            f.write(f"FaceNet: {quality['FaceNet']:.4f}\n" if quality.get('FaceNet') is not None else "FaceNet: N/A\n")

        f.write("\n[Primary identity retrieval]\n")
        write_retrieval_line(f, "InsightFace ArcFace, overall same-view", "overall", "ArcFace_same_view")
        write_retrieval_line(f, "InsightFace ArcFace, overall subject", "overall", "ArcFace_subject")
        write_retrieval_line(f, "InsightFace ArcFace, front same-view", "frontal", "ArcFace_same_view")
        write_retrieval_line(f, "InsightFace ArcFace, front subject", "frontal", "ArcFace_subject")
        write_retrieval_line(f, "FaceNet VGGFace2, overall same-view", "overall", "FaceNet_same_view")
        write_retrieval_line(f, "FaceNet VGGFace2, overall subject", "overall", "FaceNet_subject")
        write_retrieval_line(f, "FaceNet VGGFace2, front same-view", "frontal", "FaceNet_same_view")
        write_retrieval_line(f, "FaceNet VGGFace2, front subject", "frontal", "FaceNet_subject")

        f.write("\n[Supporting retrieval]\n")
        write_retrieval_line(f, "SSIM, overall same-view", "overall", "SSIM_same_view")
        write_retrieval_line(f, "SSIM, front same-view", "frontal", "SSIM_same_view")
        f.write("\n[Interpretation]\n")
        f.write("The strongest identity evidence is Top-5 retrieval, especially front-view and real ArcFace retrieval. Top-1 remains weak and should be reported as the main identity-preservation limitation.\n")

    print("=" * 60)
    print(" FINAL SUMMARY")
    print("=" * 60)
    
    def p_q(k):
        v = results['overall']['quality'].get(k)
        return f"{v:.4f}" if v is not None else "N/A"
        
    def p_r(k):
        v = results['overall']['retrieval'].get(k, {})
        t1 = f"{v.get('Top1'):.2f}%" if v.get('Top1') is not None else "N/A"
        t5 = f"{v.get('Top5'):.2f}%" if v.get('Top5') is not None else "N/A"
        return f"{t1} / {t5}"

    print(f"PSNR  : {p_q('PSNR')}")
    print(f"SSIM  : {p_q('SSIM')}")
    if "LPIPS" in results["overall"]["quality"]:
        print(f"LPIPS : {p_q('LPIPS')}")
    if "FID" in results["overall"]["quality"]:
        print(f"FID   : {p_q('FID')}")
    if "IS" in results["overall"]["quality"]:
        print(f"IS    : {p_q('IS')}")
    if "ArcFace" in results["overall"]["quality"]:
        print(f"ArcFace: {p_q('ArcFace')}")
    if "FaceNet" in results["overall"]["quality"]:
        print(f"FaceNet: {p_q('FaceNet')}")
        
    print(f"SSIM same-view Top1/Top5  : {p_r('SSIM_same_view')}")
    print(f"SSIM subject Top1/Top5    : {p_r('SSIM_subject')}")
    if "ArcFace_same_view" in results["overall"]["retrieval"]:
        print(f"ArcFace same-view T1/T5   : {p_r('ArcFace_same_view')}")
        print(f"ArcFace subject T1/T5     : {p_r('ArcFace_subject')}")
    if "FaceNet_same_view" in results["overall"]["retrieval"]:
        print(f"FaceNet same-view T1/T5   : {p_r('FaceNet_same_view')}")
        print(f"FaceNet subject T1/T5     : {p_r('FaceNet_subject')}")
    print(f"\nSaved: {txt_path}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {paper_path}")


if __name__ == "__main__":
    main()
