"""
STEP 1 (Full Dataset): Prepare dataset splits for online augmentation.

Iterates over /DATA/Naresh/full_dataset and builds train.json and test.json
containing absolute paths to the images and properly formatted text prompts.
"""

import os
import json
from pathlib import Path
from step1_prepare_dataset import (
    gender_from_subject_id,
    face_shape_from_subject_id,
    age_group_from_subject_id
)

FULL_DATASET_ROOT = Path('/DATA/Naresh_37/full_dataset_aligned_256x256')
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = PROJECT_ROOT / "data" / "splits"

TEST_IDS = {
    "077", "082", "085", "091", "096", "098", "101", 
    "102", "105", "114", "115", "116", "120"
}

def get_prompt(subject_id, view, age_folder, bmi_file):
    # Determine base age group from step1 OR override based on folder
    if age_folder == "age_45":
        age_group = "45-year-old"
    elif age_folder == "age_65":
        age_group = "65-year-old"
    else:
        # age_normal
        age_group = age_group_from_subject_id(subject_id)
        
    gender = gender_from_subject_id(subject_id)
    face_shape = face_shape_from_subject_id(subject_id)
    
    # Handle view orientation
    orientation = "side profile" if view == "lateral" else "front-facing"
    
    # Construct base prompt
    parts = [orientation, "neutral"]
    if age_group:
        parts.append(age_group)
    if gender:
        parts.append(gender)
    if face_shape:
        parts.append(face_shape)
        
    prompt = " ".join(part for part in parts if part)
    
    # Append BMI variations as requested by user
    if "bmi_plus10" in bmi_file:
        prompt += " bmi_plus10"
    elif "bmi_minus10" in bmi_file:
        prompt += " bmi_minus10"
        
    return prompt

def main():
    os.makedirs(OUT_JSON, exist_ok=True)
    
    train_entries = []
    test_entries = []
    
    # Iterate over all subjects (e.g. subject_001 to subject_130)
    for subject_dir in sorted(os.listdir(FULL_DATASET_ROOT)):
        if not subject_dir.startswith("subject_"):
            continue
            
        subject_id = subject_dir.split("_")[1]
        is_test = subject_id in TEST_IDS
        target_list = test_entries if is_test else train_entries
        
        subj_path = FULL_DATASET_ROOT / subject_dir
        
        # Load available skulls for this subject
        frontal_skull = subj_path / "skull" / "frontal.png"
        lateral_skull = subj_path / "skull" / "lateral.png"
        
        for view in ["frontal", "lateral"]:
            # Iterate through age variations
            face_view_path = subj_path / "face" / view
            if not face_view_path.exists():
                continue
                
            for age_folder in ["age_normal", "age_45", "age_65"]:
                age_path = face_view_path / age_folder
                if not age_path.exists():
                    continue
                    
                # Iterate through BMI variants
                for bmi_file in ["normal.png", "bmi_plus10.png", "bmi_minus10.png"]:
                    face_path = age_path / bmi_file
                    if not face_path.exists():
                        continue
                        
                    prompt = get_prompt(subject_id, view, age_folder, bmi_file)
                    mapped_view = "front" if view == "frontal" else "side"
                    
                    # 1. Frontal skull pairing (front face - front skull OR side face - front skull)
                    if frontal_skull.exists():
                        entry_frontal = {
                            "source": str(frontal_skull),
                            "target": str(face_path),
                            "subject_id": subject_id,
                            "view": mapped_view,
                            "prompt": prompt
                        }
                        target_list.append(entry_frontal)
                        
                    # 2. Lateral skull pairing (front face - side skull OR side face - side skull)
                    if lateral_skull.exists():
                        entry_lateral = {
                            "source": str(lateral_skull),
                            "target": str(face_path),
                            "subject_id": subject_id,
                            "view": mapped_view,
                            "prompt": prompt
                        }
                        target_list.append(entry_lateral)

    train_json_path = OUT_JSON / "train.json"
    test_json_path = OUT_JSON / "test.json"
    
    with open(train_json_path, 'w') as f:
        for entry in train_entries:
            f.write(json.dumps(entry) + "\n")
            
    with open(test_json_path, 'w') as f:
        for entry in test_entries:
            f.write(json.dumps(entry) + "\n")
            
    print(f"[DONE] Generated Train: {len(train_entries)} entries | Test: {len(test_entries)} entries")
    print(f"Train JSON: {train_json_path}")
    print(f"Test JSON: {test_json_path}")

if __name__ == "__main__":
    main()
