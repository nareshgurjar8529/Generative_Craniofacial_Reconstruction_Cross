"""
STEP 1: Prepare paired skull-face data for craniofacial reconstruction.

Input:
  ../no_hair_cropped_256x256/{front,side}/{train,test}/{skull,face}

Output:
  data/no_hair_pairedCS/skulls
  data/no_hair_pairedCS/craniofacial
  data/no_hair_split_data/train.json
  data/no_hair_split_data/test.json
  data/no_hair_split_data/test_names.json

Each JSONL entry contains the skull filename, face filename, subject metadata,
and the text prompt used for model conditioning.
"""

import os
import shutil
import cv2
import json
import numpy as np
import random
from pathlib import Path
import re

# ─── PATHS ────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_DIR.parent / "cropped_dataset_256x256"

TRAIN_SKULL_FRONT = DATASET_ROOT / "front" / "train" / "skull"
TRAIN_FACE_FRONT  = DATASET_ROOT / "front" / "train" / "face"
TEST_SKULL_FRONT  = DATASET_ROOT / "front" / "test" / "skull"
TEST_FACE_FRONT   = DATASET_ROOT / "front" / "test" / "face"

TRAIN_SKULL_SIDE = DATASET_ROOT / "side" / "train" / "skull"
TRAIN_FACE_SIDE  = DATASET_ROOT / "side" / "train" / "face"
TEST_SKULL_SIDE  = DATASET_ROOT / "side" / "test" / "skull"
TEST_FACE_SIDE   = DATASET_ROOT / "side" / "test" / "face"

OUT_ROOT  = Path(__file__).resolve().parent.parent / "data"
OUT_SKULL = OUT_ROOT / "paired" / "skulls"
OUT_FACE  = OUT_ROOT / "paired" / "craniofacial"
OUT_JSON  = OUT_ROOT / "splits"
GENERATED_OUTPUT_ROOTS = [
    OUT_ROOT / "paired",
    OUT_JSON,
]
IMG_SIZE  = 256

AUG_PER_IMAGE = 7
random.seed(42)
np.random.seed(42)

# ──────────────────────────────────────────────────────────────────────────────

FEMALE_IDS = {
    '005', '008', '015', '016', '018', '021', '023', '040', '041', '045',
    '048', '058', '062', '089', '090', '091', '095', '096', '105', '109',
    '116', '128',
}

DEMOGRAPHIC_GROUPS = [
    ("early 20s", "female", [
        "008", "016", "041", "058", "062", "090", "091", "109", "116", "128",
    ]),
    ("mid 20s", "female", [
        "015", "018", "021", "023", "040", "045", "048", "095", "096", "105",
    ]),
    ("early 30s", "female", ["005", "089"]),
    ("early 20s", "male", [
        "004", "024", "043", "044", "061", "065", "066", "067", "068", "069",
        "071", "072", "073", "074", "076", "079", "080", "082", "083", "084",
        "085", "086", "087", "093", "099", "107", "112", "113", "121", "127",
    ]),
    ("mid 20s", "male", [
        "001", "003", "006", "010", "013", "019", "022", "025", "027", "029",
        "030", "031", "033", "037", "038", "042", "046", "049", "050", "051",
        "054", "056", "057", "060", "064", "070", "075", "077", "081", "088",
        "092", "094", "097", "098", "100", "103", "104", "106", "114", "115",
        "118", "120", "122", "124", "125", "129",
    ]),
    ("late 20s", "male", [
        "002", "007", "009", "011", "014", "017", "020", "026", "028", "032",
        "034", "036", "039", "047", "052", "053", "055", "063", "078", "101",
        "102", "108",
    ]),
    ("early 30s", "male", ["012", "035"]),
]

FACE_SHAPE_GROUPS = [
    ("lean face", [
        "002", "004", "007", "011", "013", "017", "019", "020", "027", "028",
        "029", "033", "039", "043", "044", "046", "047", "055", "060", "066",
        "067", "069", "070", "071", "072", "073", "074", "076", "077", "079",
        "082", "083", "084", "085", "091", "093", "094", "095", "099", "112",
        "113", "114", "115", "124", "127",
    ]),
    ("average face", [
        "003", "005", "006", "009", "010", "015", "018", "022", "023", "025",
        "026", "030", "031", "032", "034", "035", "036", "037", "040", "045",
        "048", "049", "050", "051", "052", "053", "056", "058", "061", "062",
        "064", "068", "075", "078", "080", "081", "086", "087", "089", "090",
        "092", "097", "098", "100", "101", "103", "104", "105", "106", "108",
        "109", "118", "120", "121", "122", "125", "128", "129",
    ]),
    ("chubby face", [
        "001", "008", "012", "014", "016", "021", "024", "038", "041", "042",
        "054", "057", "063", "065", "088", "096", "102", "107", "116",
    ]),
]

SUBJECT_DEMOGRAPHICS = {
    subject_id: {"age_group": age_group, "gender": gender}
    for age_group, gender, subject_ids in DEMOGRAPHIC_GROUPS
    for subject_id in subject_ids
}

SUBJECT_FACE_SHAPE = {
    subject_id: face_shape
    for face_shape, subject_ids in FACE_SHAPE_GROUPS
    for subject_id in subject_ids
}


def parse_saved_name(filename):
    match = re.search(r'_(ff|sf)_(\d{3})_', filename)
    if not match:
        return '', ''
    angle = match.group(1)
    subject_id = match.group(2)
    view = 'side' if angle == 'sf' else 'front'
    return subject_id, view


def gender_from_subject_id(subject_id):
    demographics = SUBJECT_DEMOGRAPHICS.get(subject_id)
    if demographics:
        return demographics["gender"]
    if subject_id in FEMALE_IDS:
        return 'female'
    return 'male'


def age_group_from_subject_id(subject_id):
    demographics = SUBJECT_DEMOGRAPHICS.get(subject_id)
    if demographics:
        return demographics["age_group"]
    return ""


def face_shape_from_subject_id(subject_id):
    return SUBJECT_FACE_SHAPE.get(subject_id, "")


def prompt_from_metadata(age_group, gender, view, face_shape):
    if view == "side":
        orientation = "side profile"
    elif view == "front":
        orientation = "front-facing"
    else:
        orientation = ""

    parts = [orientation, "neutral"]
    if age_group:
        parts.append(age_group)
    if gender:
        parts.append(gender)
    if face_shape:
        parts.append(face_shape)
    return " ".join(part for part in parts if part)

def validate_pair(skull_path, face_path, expected_size=256):
    skull = cv2.imread(str(skull_path))
    face  = cv2.imread(str(face_path))
    if skull is None:
        raise ValueError(f"Cannot read skull: {skull_path}")
    if face is None:
        raise ValueError(f"Cannot read face: {face_path}")
        
    # Strictly enforce Step 0 output quality
    H_s, W_s = skull.shape[:2]
    H_f, W_f = face.shape[:2]
    if H_s != expected_size or W_s != expected_size or H_f != expected_size or W_f != expected_size:
        raise ValueError(f"Structural Mismatch: Inputs must be {expected_size}x{expected_size}. "
                         f"Got Skull({W_s}x{H_s}), Face({W_f}x{H_f}). Run Step 0 first!")
    return skull, face


def augment_pair(skull, face):
    pairs = []

    # 1. Horizontal flip keeps skull-face geometry paired.
    pairs.append((cv2.flip(skull, 1), cv2.flip(face, 1)))

    def warp_pair(angle=0.0, scale=1.0, tx=0.0, ty=0.0):
        mat = cv2.getRotationMatrix2D((IMG_SIZE * 0.5, IMG_SIZE * 0.5), angle, scale)
        mat[:, 2] += (tx, ty)
        skull_w = cv2.warpAffine(
            skull, mat, (IMG_SIZE, IMG_SIZE),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        face_w = cv2.warpAffine(
            face, mat, (IMG_SIZE, IMG_SIZE),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        return skull_w, face_w

    # 2. Mild rotation. Large rotations hurt aligned reconstruction.
    pairs.append(warp_pair(angle=random.uniform(-5.0, 5.0)))

    # 3. Mild scale and translation to improve crop robustness.
    pairs.append(warp_pair(
        scale=random.uniform(0.96, 1.04),
        tx=random.uniform(-5.0, 5.0),
        ty=random.uniform(-5.0, 5.0),
    ))

    # 4. Small zoom-in preserves anatomy while adding crop variation.
    crop = int(IMG_SIZE * random.uniform(0.035, 0.06))
    skull_z = cv2.resize(
        skull[crop:IMG_SIZE-crop, crop:IMG_SIZE-crop],
        (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4
    )
    face_z = cv2.resize(
        face[crop:IMG_SIZE-crop, crop:IMG_SIZE-crop],
        (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4
    )
    pairs.append((skull_z, face_z))

    # 5. Light face-only exposure variation. Skull modality is left unchanged.
    face_alpha = random.uniform(0.92, 1.08)
    face_beta = random.randint(-8, 8)
    face_b = np.clip(face.astype(np.float32) * face_alpha + face_beta, 0, 255).astype(np.uint8)
    pairs.append((skull.copy(), face_b))

    # 6. Light skull-only contrast/noise variation. Face target is left clean.
    skull_alpha = random.uniform(0.90, 1.10)
    skull_noise = np.random.normal(0, 3, skull.shape).astype(np.float32)
    skull_c = np.clip(skull.astype(np.float32) * skull_alpha + skull_noise, 0, 255).astype(np.uint8)
    pairs.append((skull_c, face.copy()))

    # 7. Combined mild geometric + face exposure variation.
    skull_g, face_g = warp_pair(
        angle=random.uniform(-3.0, 3.0),
        scale=random.uniform(0.98, 1.03),
        tx=random.uniform(-3.0, 3.0),
        ty=random.uniform(-3.0, 3.0),
    )
    face_g = np.clip(
        face_g.astype(np.float32) * random.uniform(0.95, 1.05) + random.randint(-5, 5),
        0, 255
    ).astype(np.uint8)
    pairs.append((skull_g, face_g))

    return pairs[:AUG_PER_IMAGE]


def get_image_pairs(skull_dir, face_dir):
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    skull_files = {Path(f).stem: Path(skull_dir)/f
                   for f in os.listdir(skull_dir) if Path(f).suffix.lower() in exts}
    face_files  = {Path(f).stem: Path(face_dir)/f
                   for f in os.listdir(face_dir)  if Path(f).suffix.lower() in exts}
    common = sorted(set(skull_files.keys()) & set(face_files.keys()))
    if not common:
        s_list = sorted([Path(skull_dir)/f for f in os.listdir(skull_dir) if Path(f).suffix.lower() in exts])
        f_list = sorted([Path(face_dir)/f  for f in os.listdir(face_dir)  if Path(f).suffix.lower() in exts])
        print(f"  [WARN] Matching by sort order: {len(s_list)} skull, {len(f_list)} face")
        return list(zip(s_list, f_list))
    pairs = [(skull_files[k], face_files[k]) for k in common]
    print(f"  Found {len(pairs)} matched pairs")
    return pairs


def save_pair(skull_img, face_img, name, out_skull_dir, out_face_dir):
    skull_fname = f"{name}.png"
    face_fname  = f"{name}.png"
    cv2.imwrite(os.path.join(out_skull_dir, skull_fname), skull_img)
    cv2.imwrite(os.path.join(out_face_dir,  face_fname),  face_img)
    return skull_fname, face_fname


def make_json_entry(skull_fname, face_fname):
    subject_id, view = parse_saved_name(face_fname)
    gender = gender_from_subject_id(subject_id) if subject_id else ''
    age_group = age_group_from_subject_id(subject_id) if subject_id else ''
    face_shape = face_shape_from_subject_id(subject_id) if subject_id else ''
    prompt = prompt_from_metadata(age_group, gender, view, face_shape)
    return {
        "source": skull_fname,
        "target": face_fname,
        "subject_id": subject_id,
        "view": view,
        "orientation": "side profile" if view == "side" else "front-facing",
        "gender": gender,
        "age_group": age_group,
        "face_shape": face_shape,
        "prompt": prompt
    }


def write_jsonl(entries, path):
    with open(path, 'w') as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def reset_outputs():
    for path in GENERATED_OUTPUT_ROOTS:
        if path.exists():
            shutil.rmtree(path)


def main():
    reset_outputs()
    os.makedirs(OUT_SKULL, exist_ok=True)
    os.makedirs(OUT_FACE,  exist_ok=True)
    os.makedirs(OUT_JSON,  exist_ok=True)

    print("\n[TRAIN] Processing training pairs...")
    train_pairs_front = get_image_pairs(TRAIN_SKULL_FRONT, TRAIN_FACE_FRONT)
    train_pairs_side = get_image_pairs(TRAIN_SKULL_SIDE, TRAIN_FACE_SIDE)
    
    train_entries = []
    saved = 0

    def process_pairs(pairs, prefix, entries, saved_count):
        for skull_path, face_path in pairs:
            stem = Path(skull_path).stem
            try:
                skull, face = validate_pair(skull_path, face_path)
            except ValueError as e:
                print(f"  [SKIP] {e}")
                continue
            
            base_name = f"{prefix}_{stem}"
            s_fn, f_fn = save_pair(skull, face, f"{base_name}_orig", OUT_SKULL, OUT_FACE)
            entries.append(make_json_entry(s_fn, f_fn))
            saved_count += 1
            
            for i, (aug_skull, aug_face) in enumerate(augment_pair(skull, face)):
                s_fn, f_fn = save_pair(aug_skull, aug_face, f"{base_name}_aug{i}", OUT_SKULL, OUT_FACE)
                entries.append(make_json_entry(s_fn, f_fn))
                saved_count += 1
        return saved_count

    print("  Processing Front Views...")
    saved = process_pairs(train_pairs_front, "train_ff", train_entries, saved)
    print("  Processing Side Views...")
    saved = process_pairs(train_pairs_side, "train_sf", train_entries, saved)

    print(f"  Saved {saved} train images")
    train_json_path = os.path.join(OUT_JSON, "train.json")
    write_jsonl(train_entries, train_json_path)
    print(f"  Written: {train_json_path} ({len(train_entries)} entries)")

    print("\n[TEST] Processing test pairs...")
    test_pairs_front = get_image_pairs(TEST_SKULL_FRONT, TEST_FACE_FRONT)
    test_pairs_side  = get_image_pairs(TEST_SKULL_SIDE, TEST_FACE_SIDE)
    
    test_entries = []
    
    def process_test(pairs, prefix, entries):
        for skull_path, face_path in pairs:
            stem = Path(skull_path).stem
            try:
                skull, face = validate_pair(skull_path, face_path)
            except ValueError as e:
                print(f"  [SKIP] {e}")
                continue
            base_name = f"{prefix}_{stem}"
            s_fn, f_fn = save_pair(skull, face, f"{base_name}_orig", OUT_SKULL, OUT_FACE)
            entries.append(make_json_entry(s_fn, f_fn))

    print("  Processing Test Front Views...")
    process_test(test_pairs_front, "test_ff", test_entries)
    print("  Processing Test Side Views...")
    process_test(test_pairs_side, "test_sf", test_entries)

    print(f"  Saved {len(test_entries)} test pairs")
    test_json_path = os.path.join(OUT_JSON, "test.json")
    write_jsonl(test_entries, test_json_path)
    print(f"  Written: {test_json_path} ({len(test_entries)} entries)")

    test_names_path = os.path.join(OUT_JSON, "test_names.json")
    with open(test_names_path, 'w') as f:
        json.dump([e["target"] for e in test_entries], f, indent=2)

    print(f"\n[DONE] Train: {len(train_entries)}  Test: {len(test_entries)}")
    print("Next: bash scripts/step2_download_weights.sh")


if __name__ == "__main__":
    main()
