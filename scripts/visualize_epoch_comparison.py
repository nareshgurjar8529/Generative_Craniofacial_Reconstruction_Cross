import argparse
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--real_dir', type=str, default='../outputs_ep149/test_images', help='Path to real images folder')
    parser.add_argument('--epoch149_dir', type=str, default='../outputs_ep149/generated_Images', help='Path to epoch 149 generated images')
    parser.add_argument('--last_epoch_dir', type=str, default='../outputs_last/generated_Images', help='Path to last epoch generated images')
    parser.add_argument('--out_dir', type=str, default='../comparison_grids', help='Folder to save the combined grids')
    parser.add_argument('--cols', type=int, default=4, help='Number of photos (columns) per grid image')
    parser.add_argument('--cell_size', type=int, default=256, help='Size of each image in the grid (e.g. 256 for 256x256)')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Resolve relative to the script's execution directory, but assuming script is in scripts/
    # If paths are relative, we'll keep them as is
    script_dir = Path(__file__).resolve().parent
    
    # Function to get absolute paths assuming defaults are relative to script_dir
    def get_path(p):
        path = Path(p)
        if not path.is_absolute():
            path = script_dir / path
        return path.resolve()
        
    real_dir = get_path(args.real_dir)
    epoch149_dir = get_path(args.epoch149_dir)
    last_epoch_dir = get_path(args.last_epoch_dir)
    out_dir = get_path(args.out_dir)
    
    # Create the output folder if it doesn't exist
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if not real_dir.exists():
        print(f"Error: {real_dir} does not exist. Please make sure the path is correct.")
        return
        
    all_real_images = list(real_dir.rglob('*.png')) + list(real_dir.rglob('*.jpg'))
    all_real_images = sorted(all_real_images)
    
    if len(all_real_images) == 0:
        print(f"No images found in {real_dir}")
        return
        
    print(f"Found {len(all_real_images)} real images. Creating grids with {args.cols} images per row...")
    
    # Load fonts (fallback to default if system font is missing)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except:
        font = ImageFont.load_default()
        
    cell_w = args.cell_size
    cell_h = args.cell_size
    pad_x = 20
    pad_y = 50 # extra space for headers
    
    for i in range(0, len(all_real_images), args.cols):
        batch = all_real_images[i:i+args.cols]
        
        # Calculate full grid image dimensions
        img_w = len(batch) * (cell_w + pad_x) + pad_x + 120 # +120 for row labels
        img_h = 3 * (cell_h + pad_y) + pad_y
        
        # Create white background canvas
        grid = Image.new('RGB', (img_w, img_h), color=(250, 250, 250))
        draw = ImageDraw.Draw(grid)
        
        # Row Labels
        row_labels = ["Real", "Epoch 149", "Last Epoch"]
        
        for col_idx, real_path in enumerate(batch):
            rel_path = real_path.relative_to(real_dir)
            
            # Paths to the generated images
            e149_path = epoch149_dir / rel_path
            last_path = last_epoch_dir / rel_path
            
            paths = [real_path, e149_path, last_path]
            
            # X coordinate for this column (shifted right by 120 for the row labels)
            x_offset = 120 + pad_x + col_idx * (cell_w + pad_x)
            
            # Image ID (from the filename/folder)
            image_id = str(rel_path)
            # If the name is too long, we keep just the end of it so it fits visually
            if len(image_id) > 30:
                image_id = "/".join(Path(image_id).parts[-2:])
                
            # Draw the ID header at the top
            draw.text((x_offset + 5, pad_y // 2 - 10), image_id, fill=(0,0,0), font=font)
            
            for row_idx, p in enumerate(paths):
                # Y coordinate for this row
                y_offset = pad_y + row_idx * (cell_h + pad_y)
                
                # Draw Row label (only on the left-most column)
                if col_idx == 0:
                    draw.text((10, y_offset + cell_h // 2 - 10), row_labels[row_idx], fill=(0,0,0), font=font)
                
                # Draw a border around the image placeholder
                draw.rectangle([x_offset-2, y_offset-2, x_offset + cell_w + 2, y_offset + cell_h + 2], outline=(150,150,150), width=2)
                
                # Paste the actual image if it exists
                if p.exists():
                    try:
                        img = Image.open(p).convert('RGB').resize((cell_w, cell_h))
                        grid.paste(img, (x_offset, y_offset))
                    except Exception as e:
                        print(f"Error loading {p}: {e}")
                else:
                    # Draw a gray box indicating missing image
                    draw.rectangle([x_offset, y_offset, x_offset + cell_w, y_offset + cell_h], fill=(220, 220, 220))
                    draw.text((x_offset + cell_w//2 - 35, y_offset + cell_h//2 - 10), "Missing", fill=(255, 0, 0), font=font)
                    
        grid_id = i // args.cols
        out_path = out_dir / f"grid_{grid_id:03d}.png"
        grid.save(out_path)
        print(f"Saved {out_path}")

    print(f"\n[DONE] All comparison grids saved to {out_dir}")

if __name__ == '__main__':
    main()
