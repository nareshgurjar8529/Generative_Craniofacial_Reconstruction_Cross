import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import os

# Load csv
csv_path = Path("outputs/per_image_metrics.csv")
if not csv_path.exists():
    print(f"CSV not found at {csv_path}")
    exit(1)

df = pd.read_csv(csv_path)

# Filter frontal
df_view = df[df['view'] == 'frontal'].copy()

# Ensure subject_id is zero-padded string
df_view['subject_id'] = df_view['subject_id'].apply(lambda x: str(x).zfill(3))

# Find top subjects by SSIM on frontal normal/normal images
df_view_norm = df_view[df_view['filename'].str.endswith('age_normal/normal.png')]
df_view_norm = df_view_norm.sort_values(by='ssim', ascending=False)

# Pick top 2
top_subjects = df_view_norm.head(2)['subject_id'].tolist()
print(f"Top 2 subjects based on frontal age_normal/normal SSIM: {top_subjects}")

gen_dir = Path("outputs/generated_Images")
real_dir = Path("outputs/test_images")
out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)

cell_w, cell_h = 256, 256
pad = 10
header_h = 60
row_header_w = 160

for subject_id in top_subjects:
    ages = ['age_normal', 'age_45', 'age_65']
    bmis = ['bmi_minus10.png', 'normal.png', 'bmi_plus10.png']
    
    img_w = row_header_w + 3 * (2 * cell_w + pad)
    img_h = header_h + 3 * (cell_h + pad)
    
    grid = Image.new('RGB', (img_w, img_h), color=(240, 240, 240))
    draw = ImageDraw.Draw(grid)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except:
        font = ImageFont.load_default()
        font_small = ImageFont.load_default()
        
    # Draw headers
    labels = ['BMI -10', 'BMI Normal', 'BMI +10']
    for j, bmi_label in enumerate(labels):
        x = row_header_w + j * (2 * cell_w + pad) + cell_w
        draw.text((x - 60, 20), bmi_label, fill=(0,0,0), font=font)
        
    labels_age = ['Age Normal', 'Age 45', 'Age 65']
    for i, age_label in enumerate(labels_age):
        y = header_h + i * (cell_h + pad) + cell_h // 2 - 15
        draw.text((10, y), age_label, fill=(0,0,0), font=font)
        
    for i, age in enumerate(ages):
        for j, bmi in enumerate(bmis):
            rel_path = f"subject_{subject_id}/face/frontal/{age}/{bmi}"
            
            real_p = real_dir / rel_path
            gen_p = gen_dir / rel_path
            
            x_offset = row_header_w + j * (2 * cell_w + pad)
            y_offset = header_h + i * (cell_h + pad)
            
            draw.rectangle([x_offset-2, y_offset-2, x_offset + 2*cell_w + 2, y_offset + cell_h + 2], outline=(100,100,100), width=2)
            
            if real_p.exists():
                try:
                    r_img = Image.open(real_p).convert('RGB').resize((cell_w, cell_h))
                    grid.paste(r_img, (x_offset, y_offset))
                    draw.rectangle([x_offset, y_offset, x_offset+60, y_offset+30], fill=(0,0,0,128))
                    draw.text((x_offset + 5, y_offset + 5), "Real", fill=(255,255,255), font=font_small)
                except Exception as e:
                    print(f"Error loading {real_p}: {e}")
            else:
                print(f"Missing {real_p}")
                
            if gen_p.exists():
                try:
                    g_img = Image.open(gen_p).convert('RGB').resize((cell_w, cell_h))
                    grid.paste(g_img, (x_offset + cell_w, y_offset))
                    draw.rectangle([x_offset + cell_w, y_offset, x_offset + cell_w + 60, y_offset+30], fill=(0,0,0,128))
                    draw.text((x_offset + cell_w + 5, y_offset + 5), "Gen", fill=(255,255,255), font=font_small)
                except Exception as e:
                    print(f"Error loading {gen_p}: {e}")
            else:
                print(f"Missing {gen_p}")
                
    out_path = out_dir / f"visualization_subject_{subject_id}_frontal.png"
    grid.save(out_path)
    print(f"Saved {out_path}")
