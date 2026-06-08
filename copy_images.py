import shutil
from pathlib import Path

# Define paths relative to the project root
project_root = Path(__file__).resolve().parent
src_base = project_root / "outputs_cfg75" / "generated_Images"
dest_dir = project_root / "outputs_cfg75_selected_queries"

# Create destination directory
dest_dir.mkdir(parents=True, exist_ok=True)

# List of 8 selected query images based on the 8x11 grid layout
queries = [
    # Frontal views
    {"sub": "subject_115", "view": "frontal", "name": "S_115_frontal_normal.png"},
    {"sub": "subject_116", "view": "frontal", "name": "S_116_frontal_normal.png"},
    {"sub": "subject_077", "view": "frontal", "name": "S_077_frontal_normal.png"},
    {"sub": "subject_120", "view": "frontal", "name": "S_120_frontal_normal.png"},
    # Lateral views
    {"sub": "subject_115", "view": "lateral", "name": "S_115_lateral_normal.png"},
    {"sub": "subject_116", "view": "lateral", "name": "S_116_lateral_normal.png"},
    {"sub": "subject_077", "view": "lateral", "name": "S_077_lateral_normal.png"},
    {"sub": "subject_120", "view": "lateral", "name": "S_120_lateral_normal.png"},
]

print("Starting to copy selected query images from outputs_cfg75...")
for q in queries:
    # Build source path: subject_XXX/face/VIEW/age_normal/normal.png
    src_path = src_base / q["sub"] / "face" / q["view"] / "age_normal" / "normal.png"
    dest_path = dest_dir / q["name"]
    
    if src_path.exists():
        shutil.copy(src_path, dest_path)
        print(f"Copied: {src_path.relative_to(project_root)} -> {dest_path.name}")
    else:
        print(f"Error: Source file not found: {src_path}")

print("Done copying images.")
