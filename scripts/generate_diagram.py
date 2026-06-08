import os
import sys
from PIL import Image, ImageDraw, ImageFont, ImageOps
import shutil

workspace_dir = "/DATA/Naresh_37/update_cross"
if not os.path.exists(workspace_dir):
    workspace_dir = "/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/update_cross"

# Image paths mapping
img_paths = {
    "real_front": "/DATA/Naresh_37/full_dataset/subject_077/face/frontal/age_normal/normal.png",
    "real_side": "/DATA/Naresh_37/full_dataset/subject_077/face/lateral/age_normal/normal.png",
    "skull_side": "/DATA/Naresh_37/full_dataset/subject_077/skull/lateral.png",
    "skull_front": "/DATA/Naresh_37/full_dataset/subject_077/skull/frontal.png",
    "generated_front": "/DATA/Naresh_37/update_cross/outputs_best/generated_Images/subject_077/face/frontal/age_normal/normal.png",
    "generated_side": "/DATA/Naresh_37/update_cross/outputs_best/generated_Images/subject_077/face/lateral/age_normal/normal.png"
}

# Resolve SFTP paths if running on local system
for key, val in img_paths.items():
    if not os.path.exists(val):
        img_paths[key] = val.replace("/DATA/Naresh_37/", "/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/")

# Canvas dimensions
W, H = 2300, 1350
canvas = Image.new("RGB", (W, H), "#FFFFFF")
draw = ImageDraw.Draw(canvas)

# Color Scheme (Academic Theme)
DARK_SLATE = "#1E293B"
FROZEN_BLUE_BG = "#E0F2FE"
FROZEN_BLUE_BORDER = "#0284C7"
TRAIN_ORANGE_BG = "#FFEDD5"
TRAIN_ORANGE_BORDER = "#EA580C"
LOSS_GOLD_BG = "#FEF3C7"
LOSS_GOLD_BORDER = "#D97706"
GRAY_BG = "#F1F5F9"
GRAY_BORDER = "#64748B"

# Font Loading (Times New Roman family search)
font_paths = [
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/times.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
]
font_bold_paths = [
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
]

font_reg = None
font_bold = None
font_sm = None

for path in font_paths:
    if os.path.exists(path):
        try:
            font_reg = ImageFont.truetype(path, 26)
            font_sm = ImageFont.truetype(path, 20)
            break
        except:
            pass

for path in font_bold_paths:
    if os.path.exists(path):
        try:
            font_bold = ImageFont.truetype(path, 28)
            break
        except:
            pass

if not font_reg:
    font_reg = ImageFont.load_default()
    font_sm = ImageFont.load_default()
if not font_bold:
    font_bold = ImageFont.load_default()

def draw_arrow(draw, start, end, color=DARK_SLATE, width=3, double_arrow=False, dashed=False):
    x1, y1 = start
    x2, y2 = end
    
    # Draw line
    if dashed:
        dist = ((x2-x1)**2 + (y2-y1)**2)**0.5
        dash_len = 10
        gap_len = 6
        dx = (x2-x1)/dist
        dy = (y2-y1)/dist
        curr_dist = 0
        while curr_dist < dist:
            cx1 = x1 + dx*curr_dist
            cy1 = y1 + dy*curr_dist
            curr_dist = min(curr_dist + dash_len, dist)
            cx2 = x1 + dx*curr_dist
            cy2 = y1 + dy*curr_dist
            draw.line([(cx1, cy1), (cx2, cy2)], fill=color, width=width)
            curr_dist += gap_len
    else:
        draw.line([start, end], fill=color, width=width)
    
    import math
    angle = math.atan2(y2 - y1, x2 - x1)
    arrow_len = 14
    arrow_angle = math.pi / 6
    
    ax = x2 - arrow_len * math.cos(angle - arrow_angle)
    ay = y2 - arrow_len * math.sin(angle - arrow_angle)
    bx = x2 - arrow_len * math.cos(angle + arrow_angle)
    by = y2 - arrow_len * math.sin(angle + arrow_angle)
    
    draw.polygon([(x2, y2), (ax, ay), (bx, by)], fill=color)
    
    if double_arrow:
        angle_rev = angle + math.pi
        ax2 = x1 - arrow_len * math.cos(angle_rev - arrow_angle)
        ay2 = y1 - arrow_len * math.sin(angle_rev - arrow_angle)
        bx2 = x1 - arrow_len * math.cos(angle_rev + arrow_angle)
        by2 = y1 - arrow_len * math.sin(angle_rev + arrow_angle)
        draw.polygon([(x1, y1), (ax2, ay2), (bx2, by2)], fill=color)

def draw_block(draw, rect, fill_color, border_color, text, status_text=None, is_bold=True, border_width=3):
    x, y, w, h = rect
    draw.rectangle([x, y, x+w, y+h], fill=fill_color, outline=border_color, width=border_width)
    
    font_t = font_bold if is_bold else font_reg
    lines = text.split('\n')
    total_text_h = len(lines) * 32
    if status_text:
        start_y = y + (h - total_text_h - 20) / 2
    else:
        start_y = y + (h - total_text_h) / 2
    
    for i, line in enumerate(lines):
        line_w = draw.textlength(line, font=font_t)
        draw.text((x + (w - line_w)/2, start_y + i*32), line, fill=DARK_SLATE, font=font_t)
        
    if status_text:
        if "(trainable)" in status_text:
            status_color = TRAIN_ORANGE_BORDER
        elif "(frozen)" in status_text:
            status_color = FROZEN_BLUE_BORDER
        else:
            status_color = GRAY_BORDER
        stat_w = draw.textlength(status_text, font=font_sm)
        draw.text((x + (w - stat_w)/2, y + h - 30), status_text, fill=status_color, font=font_sm)

def paste_labeled_image(canvas, draw, img_path, pos, label):
    x, y = pos
    size = 140
    draw.rectangle([x-2, y-2, x+size+2, y+size+2], fill="#CCCCCC", outline=DARK_SLATE, width=2)
    
    exists = os.path.exists(img_path)
    print(f"[DEBUG] Loading {label}: {img_path} | Exists: {exists}")
    if not exists:
        # Debug folder structure
        parent = os.path.dirname(img_path)
        print(f"  [DEBUG] Parent path: {parent}")
        if os.path.exists(parent):
            print(f"  [DEBUG] Contents of parent: {os.listdir(parent)}")
        else:
            grandparent = os.path.dirname(parent)
            print(f"  [DEBUG] Grandparent path: {grandparent}")
            if os.path.exists(grandparent):
                print(f"  [DEBUG] Contents of grandparent: {os.listdir(grandparent)}")
    
    if exists:
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((size, size), Image.Resampling.LANCZOS)
            canvas.paste(img, (x, y))
        except Exception as e:
            draw.rectangle([x, y, x+size, y+size], fill="#EAEAEA")
            draw.text((x+20, y+60), "Error loading", fill="#FF0000", font=font_sm)
            print(f"  [ERROR] Failed to load {img_path}: {e}")
    else:
        draw.rectangle([x, y, x+size, y+size], fill="#EAEAEA")
        lbl_w = draw.textlength("Missing File", font=font_sm)
        draw.text((x+(size-lbl_w)/2, y+60), "Missing File", fill="#FF0000", font=font_sm)
        
    lbl_w = draw.textlength(label, font=font_sm)
    draw.text((x + (size - lbl_w)/2, y + size + 6), label, fill=DARK_SLATE, font=font_sm)

# --- 1. Draw Inputs on the Left ---

# Input Skulls (S) Frame
draw.rectangle([40, 60, 240, 480], outline=DARK_SLATE, width=2)
draw.text((65, 75), "Input Skulls (S)", fill=DARK_SLATE, font=font_bold)
paste_labeled_image(canvas, draw, img_paths["skull_front"], (70, 120), "Frontal Skull")
paste_labeled_image(canvas, draw, img_paths["skull_side"], (70, 300), "Lateral Skull")

# Input Real Faces (F) Frame
draw.rectangle([40, 520, 240, 940], outline=DARK_SLATE, width=2)
draw.text((58, 535), "Ground Truth (F)", fill=DARK_SLATE, font=font_bold)
paste_labeled_image(canvas, draw, img_paths["real_front"], (70, 580), "Frontal Face")
paste_labeled_image(canvas, draw, img_paths["real_side"], (70, 760), "Lateral Face")

# Input Text Prompt Box
draw.rectangle([40, 980, 240, 1260], outline=DARK_SLATE, width=2)
draw.text((70, 995), "Text Prompt", fill=DARK_SLATE, font=font_bold)
prompt_text = "front-facing\nneutral\n[Age]\n[Gender]\n[Shape]\n(Demographic\n dropout applied)"
lines = prompt_text.split('\n')
for idx, l in enumerate(lines):
    draw.text((60, 1045 + idx*32), l, fill="#475569", font=font_reg)

# --- 2. Draw Encoders & Preprocessing & Cross Pairing Selector ---

# Cross-View Pairing & Selector Box
draw_block(draw, (300, 340, 140, 360), GRAY_BG, GRAY_BORDER, "Cross-View\nPairing\nSelector", status_text="(static selection)", is_bold=True, border_width=2)
# Draw cross pairing table text inside Cross-View Pairing Selector
draw.text((310, 580), "4 Combos:\nF-F, L-L,\nF-L, L-F", fill="#C65911", font=font_sm)

# ControlNet Block (Trainable)
draw_block(draw, (490, 180, 240, 220), TRAIN_ORANGE_BG, TRAIN_ORANGE_BORDER, "ControlNet\n(Feature Guiding)", status_text="(trainable)")

# VAE Encoder Block
draw_block(draw, (490, 620, 240, 220), FROZEN_BLUE_BG, FROZEN_BLUE_BORDER, "VAE Encoder\n(z = E(F))", status_text="(frozen)")

# Demographic Dropout Block
draw_block(draw, (490, 1030, 240, 160), GRAY_BG, GRAY_BORDER, "Demographic\nDropout\n(p = 0.45)", status_text="(static preprocessing)", is_bold=False)

# CLIP Text Encoder Block
draw_block(draw, (830, 1030, 240, 160), FROZEN_BLUE_BG, FROZEN_BLUE_BORDER, "CLIP Text\nEncoder", status_text="(frozen)")

# Noise Addition Circle
draw.ellipse([890, 700, 950, 760], fill="#F8FAFC", outline=DARK_SLATE, width=3)
draw.text((912, 715), "+", fill=DARK_SLATE, font=font_bold)
draw.text((900, 660), "Noise (e)", fill=DARK_SLATE, font=font_reg)

# --- 3. Draw UNet Denoising Backbone ---
draw_block(draw, (1140, 340, 320, 620), FROZEN_BLUE_BG, FROZEN_BLUE_BORDER, "UNet Denoising\nBackbone\n(Realistic Vision V5.1)", status_text="(frozen)")

# --- 4. Draw Decoder & Synthesized Face ---

# VAE Decoder
draw_block(draw, (1540, 560, 220, 200), FROZEN_BLUE_BG, FROZEN_BLUE_BORDER, "VAE Decoder\n(D)", status_text="(frozen)")

# Synthesized Faces Output Frame
draw.rectangle([1840, 60, 2040, 480], outline=DARK_SLATE, width=2)
draw.text((1855, 75), "Synthesized Faces", fill=DARK_SLATE, font=font_bold)
paste_labeled_image(canvas, draw, img_paths["generated_front"], (1870, 120), "Frontal Synth")
paste_labeled_image(canvas, draw, img_paths["generated_side"], (1870, 300), "Lateral Synth")

# --- 5. Draw Loss Blocks & Objectives ---

# Noise Loss (L_noise)
draw_block(draw, (1540, 340, 220, 130), LOSS_GOLD_BG, LOSS_GOLD_BORDER, "Noise Loss\n(L_noise)", status_text=None, is_bold=False, border_width=2)

# LPIPS Perceptual Loss
draw_block(draw, (1840, 580, 200, 150), LOSS_GOLD_BG, LOSS_GOLD_BORDER, "LPIPS Loss\n(Perceptual)", status_text=None, is_bold=False, border_width=2)

# ArcFace Identity Loss (Frontal Only)
draw_block(draw, (1840, 800, 200, 150), LOSS_GOLD_BG, LOSS_GOLD_BORDER, "ArcFace Loss\n(Identity)\n[Frontal Only]", status_text=None, is_bold=False, border_width=2)

# Joint Loss Minimizer L_total
draw_block(draw, (1540, 810, 220, 135), LOSS_GOLD_BG, LOSS_GOLD_BORDER, "Joint Loss\nL_total", status_text=None, is_bold=True, border_width=3)

# --- 6. Draw Tensor Flow Arrows ---

# Skull inputs to Cross-View Pairing Selector
draw_arrow(draw, (240, 290), (300, 420))
# Real Face inputs to Cross-View Pairing Selector
draw_arrow(draw, (240, 730), (300, 620))

# Selector outputs to ControlNet and VAE Encoder
draw_arrow(draw, (440, 420), (490, 290))
draw_arrow(draw, (440, 620), (490, 730))

# ControlNet skips to UNet
draw.line([(730, 290), (1060, 290)], fill=DARK_SLATE, width=3)
draw.line([(1060, 290), (1060, 450)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1060, 450), (1140, 450))

draw.line([(1060, 290), (1060, 580)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1060, 580), (1140, 580))

draw.line([(1060, 290), (1060, 720)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1060, 720), (1140, 720))

# VAE Encoder to Noise Addition
draw_arrow(draw, (730, 730), (890, 730))

# Noise source to Noise Addition
draw_arrow(draw, (920, 690), (920, 700))

# Noisy latents (zt) to UNet
draw_arrow(draw, (950, 730), (1140, 730))
draw.text((990, 742), "Noisy Latents (zt)", fill=DARK_SLATE, font=font_sm)

# Text prompt to Demographic Dropout
draw_arrow(draw, (240, 1110), (490, 1110))

# Dropout to Text Encoder
draw_arrow(draw, (730, 1110), (830, 1110))

# Text Encoder to UNet
draw.line([(1070, 1110), (1100, 1110)], fill=DARK_SLATE, width=3)
draw.line([(1100, 1110), (1100, 870)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1100, 870), (1140, 870))
draw.text((900, 1122), "CLIP Embeddings", fill=DARK_SLATE, font=font_sm)

# UNet outputs predicted noise to L_noise
draw.line([(1460, 400), (1540, 400)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1540, 400), (1540, 400))
draw.text((1475, 410), "e_theta", fill=DARK_SLATE, font=font_sm)

# UNet to VAE Decoder
draw_arrow(draw, (1460, 660), (1540, 660))
draw.text((1470, 672), "z0_pred", fill=DARK_SLATE, font=font_sm)

# VAE Decoder to Synthesized Faces
draw.line([(1760, 660), (1800, 660)], fill=DARK_SLATE, width=3)
draw.line([(1800, 660), (1800, 290)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1800, 290), (1840, 290))

# Connect Synthesized and Real images to LPIPS
draw.line([(2040, 290), (2080, 290)], fill=DARK_SLATE, width=3)
draw.line([(2080, 290), (2080, 630)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (2080, 630), (2040, 630))

draw.line([(240, 860), (300, 860)], fill=DARK_SLATE, width=3)
draw.line([(300, 860), (300, 960)], fill=DARK_SLATE, width=3)
draw.line([(300, 960), (2100, 960)], fill=DARK_SLATE, width=3)
draw.line([(2100, 960), (2100, 680)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (2100, 680), (2040, 680))

# Connect Synthesized Frontal and Real Frontal to ArcFace (frontal-only)
draw.line([(300, 960), (2120, 960)], fill=DARK_SLATE, width=3)
draw.line([(2120, 960), (2120, 890)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (2120, 890), (2040, 890))

draw.line([(2080, 290), (2080, 830)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (2080, 830), (2040, 830))

# Loss blocks feed into L_total
draw.line([(1540, 400), (1500, 400)], fill=DARK_SLATE, width=3)
draw.line([(1500, 400), (1500, 875)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1500, 875), (1540, 875))
draw.line([(1940, 730), (1940, 765)], fill=DARK_SLATE, width=3)
draw.line([(1940, 765), (1800, 765)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1800, 765), (1760, 830))

draw.line([(1940, 950), (1940, 965)], fill=DARK_SLATE, width=3)
draw.line([(1940, 965), (1800, 965)], fill=DARK_SLATE, width=3)
draw_arrow(draw, (1800, 965), (1760, 920))

# Backpropagation dashed red line back to ControlNet
draw.line([(1540, 875), (1490, 875)], fill="#EA580C", width=3)
draw.line([(1490, 875), (1490, 1000)], fill="#EA580C", width=3)
draw.line([(1490, 1000), (450, 1000)], fill="#EA580C", width=3)
draw.line([(450, 1000), (450, 290)], fill="#EA580C", width=3)
draw_arrow(draw, (450, 290), (490, 290), color="#EA580C", width=3, dashed=True)
draw.text((465, 970), "Gradients Backpropagation", fill="#EA580C", font=font_sm)

# Save high-res PNG image
output_path = os.path.join(workspace_dir, "craniofacial_architecture_framework_cross.png")
canvas.save(output_path, "PNG")
print(f"Programmatically generated stylish cross-pairing Times New Roman diagram at {output_path}!")

# Also make a copy to the conversation directory so it updates in the artifact!
local_artifact_img = os.path.join("/home/naresh-gurjar/.gemini/antigravity/brain/5a86d6a7-e6dd-4b02-9688-6ca464ebcfc7", "craniofacial_architecture_framework_cross.png")
try:
    shutil.copy(output_path, local_artifact_img)
    print("Copied to conversation folder artifact path successfully!")
except Exception as e:
    print(f"Error copying artifact: {e}")
