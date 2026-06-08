"""
STEP 0D: Content-preserving pair alignment for bald face/skull training pairs.

Why this exists:
  The raw bald face images are 1024x1024, but the skull images are mixed:
  some early skull IDs are 1500x1500 and later skull IDs are 432x432. Simple
  full-frame padding keeps all pixels, but it can leave the skull much smaller
  or larger than the matching face. That mismatch is harmful for paired ControlNet /
  Realistic Vision training because the model expects the face and skull to
  occupy the same relative position and scale inside the 256x256 canvas.

What this script does:
  1. Reads matching face/skull filenames from the raw Bald dataset.
  2. Estimates the visible subject extent from each image background.
  3. Scales each face and skull so the detected subject extent has a common
     target size.
  4. Places both outputs into the same 256x256 canonical frame.
     Face images use white padding, matching their photo background.
     Skull images use black padding, matching their X-ray background.

What this script does not do:
  - It does not use face detection.
  - It does not use PIPNet landmarks.
  - It does not intentionally crop chin, skull, forehead, or hairline anatomy.
  - It does not fix wrong pairings or left/right pose mismatches.

Important:
  This is an alignment preprocessing pass, not the final proof of quality.
  After running it, always run step0_blend_check.py on the aligned output and
  inspect 10-20 pairs before training. The blend should show the top of head,
  face width, jaw/chin, and center line in roughly the same place.

Input:
  ../Bald/{front,side}/{train,test}/{face,skull}

Output:
  ../no_hair_cropped_256x256/{front,side}/{train,test}/{face,skull}

Recommended commands:
  python step0_fullframe_align.py
  python step0_blend_check.py --dataset-root ../no_hair_cropped_256x256 \
      --output-dir blend_checks_aligned --view front --split train \
      --max-samples 20

If the blend checks look acceptable:
  python step1_prepare_dataset.py --dataset-root ../no_hair_cropped_256x256
"""

import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_DIR.parent
RAW_BASE = DATA_ROOT / "raw_dataset"
OUT_BASE = DATA_ROOT / "cropped_dataset_256x256"
OUT_SIZE = 256

FOLDERS_TO_COPY = [
    ("front/train/face", "front/train/skull"),
    ("front/test/face", "front/test/skull"),
    ("side/train/face", "side/train/skull"),
    ("side/test/face", "side/test/skull"),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def estimate_foreground_bbox(img, thresh=18, corner_frac=0.12, min_area=50):
    """Estimate the main non-background subject box.

    The dataset uses mostly plain white face backgrounds and black skull
    backgrounds. The corner pixels are therefore a good local estimate of the
    background color. Pixels that differ enough from that corner background are
    treated as foreground, and the largest connected foreground component is
    used as the subject.

    The returned box is deliberately padded. The goal is stable pair alignment,
    not tight portrait cropping.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    c = max(8, int(min(h, w) * corner_frac))

    corners = np.concatenate(
        [
            gray[:c, :c].reshape(-1),
            gray[:c, -c:].reshape(-1),
            gray[-c:, :c].reshape(-1),
            gray[-c:, -c:].reshape(-1),
        ]
    )
    bg = float(np.median(corners))
    diff = np.abs(gray.astype(np.float32) - bg)
    mask = diff > float(thresh)

    mask_u8 = mask.astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return (0, 0, w, h)

    best = 1
    best_area = 0
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area > best_area and area >= min_area:
            best = i
            best_area = area

    if best_area == 0:
        return (0, 0, w, h)

    x = int(stats[best, cv2.CC_STAT_LEFT])
    y = int(stats[best, cv2.CC_STAT_TOP])
    bw = int(stats[best, cv2.CC_STAT_WIDTH])
    bh = int(stats[best, cv2.CC_STAT_HEIGHT])

    # Expand generously so we keep the full head/neck region.
    pad_x = max(12, int(bw * 0.14))
    pad_y = max(12, int(bh * 0.16))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)
    return (x1, y1, x2, y2)


def fit_to_canvas(img, bbox, out_size, target_box=190, pad_value=(0, 0, 0)):
    """Scale and place an image so its subject box lands in a shared frame.

    target_box controls how large the detected subject extent becomes inside
    the final 256x256 output. A value of 190 leaves margin around the anatomy
    while avoiding the earlier problem where skulls used only a small part of
    the canvas.

    pad_value should match the image domain: white for face photos and black
    for skull X-rays.
    """
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    scale = float(target_box) / float(max(bw, bh))

    new_w = max(1, int(round(img.shape[1] * scale)))
    new_h = max(1, int(round(img.shape[0] * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Scale bbox center to align the subject consistently on the output canvas.
    cx = (x1 + x2) * 0.5 * scale
    cy = (y1 + y2) * 0.5 * scale
    canvas = np.full((out_size, out_size, 3), pad_value, dtype=np.uint8)

    # Keep the subject centered with a small upward bias for anatomy framing.
    center_x = out_size * 0.5
    center_y = out_size * 0.47
    left = int(round(center_x - cx))
    top = int(round(center_y - cy))

    x_start = max(0, left)
    y_start = max(0, top)
    x_end = min(out_size, left + new_w)
    y_end = min(out_size, top + new_h)

    src_x1 = max(0, -left)
    src_y1 = max(0, -top)
    src_x2 = src_x1 + (x_end - x_start)
    src_y2 = src_y1 + (y_end - y_start)

    if x_end > x_start and y_end > y_start:
        canvas[y_start:y_end, x_start:x_end] = resized[src_y1:src_y2, src_x1:src_x2]

    return canvas


def process_pair(args):
    """Align one filename-matched face/skull pair."""
    face_path, skull_path, out_face_path, out_skull_path = args

    face_img = cv2.imread(str(face_path))
    skull_img = cv2.imread(str(skull_path))
    if face_img is None or skull_img is None:
        return None

    face_bbox = estimate_foreground_bbox(face_img)
    skull_bbox = estimate_foreground_bbox(skull_img)

    face_final = fit_to_canvas(face_img, face_bbox, OUT_SIZE, target_box=190, pad_value=(255, 255, 255))
    skull_final = fit_to_canvas(skull_img, skull_bbox, OUT_SIZE, target_box=190, pad_value=(0, 0, 0))

    out_face_path.parent.mkdir(parents=True, exist_ok=True)
    out_skull_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_face_path), face_final)
    cv2.imwrite(str(out_skull_path), skull_final)
    return face_path.name


def collect_tasks():
    """Collect only pairs where the face and skull filenames match exactly."""
    tasks = []
    for face_rel, skull_rel in FOLDERS_TO_COPY:
        face_dir = RAW_BASE / face_rel
        skull_dir = RAW_BASE / skull_rel
        out_face_dir = OUT_BASE / face_rel
        out_skull_dir = OUT_BASE / skull_rel

        if not face_dir.exists():
            print(f"[SKIP] Missing face folder: {face_dir}")
            continue
        if not skull_dir.exists():
            print(f"[SKIP] Missing skull folder: {skull_dir}")
            continue

        files = sorted(p for p in face_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        matched = 0
        for face_path in files:
            skull_path = skull_dir / face_path.name
            if not skull_path.exists():
                print(f"  [SKIP] No matching skull for: {face_path.name}")
                continue
            tasks.append((
                face_path,
                skull_path,
                out_face_dir / face_path.name,
                out_skull_dir / face_path.name,
            ))
            matched += 1

        print(f"[INFO] {face_rel}: {matched} matched pairs")

    return tasks


def reset_outputs():
    """Replace the previous aligned dataset so stale files cannot mix in."""
    if OUT_BASE.exists():
        shutil.rmtree(OUT_BASE)


def main():
    print("[INFO] Full-frame alignment: foreground-based centering and scaling")
    print(f"[INFO] Input : {RAW_BASE}")
    print(f"[INFO] Output: {OUT_BASE}")

    reset_outputs()
    tasks = collect_tasks()
    if not tasks:
        raise RuntimeError("No matched skull-face pairs found.")

    workers = max(1, (os.cpu_count() or 2) - 1)
    done = 0
    print(f"[INFO] Processing {len(tasks)} pairs with {workers} workers...")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_pair, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            if result:
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    print(f"  [{done}/{len(tasks)}] processed")

    print("\n[SUCCESS] Full-frame alignment complete.")
    print("[INFO] No anatomy crop was used; only padding, scaling, and centering.")


if __name__ == "__main__":
    main()
