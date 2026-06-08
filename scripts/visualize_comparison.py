import os
import glob
import random
from PIL import Image, ImageDraw

def create_grid():
    real_dir = "outputs_optimized/test_images"
    last_dir = "outputs_last/generated_Images"
    opt_dir = "outputs_optimized/generated_Images"
    bal_dir = "outputs_balanced/generated_Images"

    # Find common images
    real_paths = glob.glob(os.path.join(real_dir, "**/*.png"), recursive=True)
    common_stems = []
    
    for p in real_paths:
        stem = os.path.relpath(p, real_dir)
        if os.path.exists(os.path.join(last_dir, stem)) and os.path.exists(os.path.join(opt_dir, stem)) and os.path.exists(os.path.join(bal_dir, stem)):
            common_stems.append(stem)
            
    # Sort the common stems so they are in a consistent order
    common_stems = sorted(common_stems)
            
    if not common_stems:
        print("No common images found between the three directories!")
        return
        
    # Process all images!
    selected_stems = common_stems
        
    img_width = 256
    img_height = 256
    margin_top = 40
    margin_left = 120 # Space for row labels
    
    # We will put 8 images per grid image file
    cols_per_row = 8
    num_images = len(selected_stems)
    num_blocks = (num_images + cols_per_row - 1) // cols_per_row
    
    out_dir = "comparison_grids_all"
    os.makedirs(out_dir, exist_ok=True)
    
    grid_w = margin_left + cols_per_row * img_width
    grid_h = 4 * (img_height + margin_top)
    
    print(f"Creating {num_blocks} grid images, each with up to {cols_per_row} images...")
    
    labels = ["Real Target", "Outputs Last\n(cfg=1.0)", "Outputs Optimized\n(cfg=9.0)", "Outputs Balanced\n(cfg=3.5)"]
    
    for block_idx in range(num_blocks):
        # Create a new blank grid for this block
        grid = Image.new('RGB', (grid_w, grid_h), color=(255, 255, 255))
        draw = ImageDraw.Draw(grid)
        
        start_idx = block_idx * cols_per_row
        block_stems = selected_stems[start_idx:start_idx + cols_per_row]
        
        for row in range(4):
            y_pos = row * (img_height + margin_top) + margin_top
            draw.text((10, y_pos + (img_height // 2) - 20), labels[row], fill=(0, 0, 0))
            
            for col, stem in enumerate(block_stems):
                x_pos = margin_left + col * img_width
                
                if row == 0:
                    img_path = os.path.join(real_dir, stem)
                elif row == 1:
                    img_path = os.path.join(last_dir, stem)
                elif row == 2:
                    img_path = os.path.join(opt_dir, stem)
                else:
                    img_path = os.path.join(bal_dir, stem)
                    
                img = Image.open(img_path).resize((img_width, img_height))
                grid.paste(img, (x_pos, y_pos))
                
                # Draw stem name on top of the first row
                if row == 0:
                    draw.text((x_pos + 10, y_pos - 20), os.path.basename(stem)[:30], fill=(0, 0, 0))

        out_path = os.path.join(out_dir, f"grid_{block_idx+1:03d}.png")
        grid.save(out_path)
        
    print(f"Saved all {num_blocks} grid images to the folder: {os.path.abspath(out_dir)}")

if __name__ == "__main__":
    create_grid()
