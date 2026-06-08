import os
import matplotlib.pyplot as plt
from PIL import Image

def load_img(path):
    try:
        return Image.open(path).convert('RGB')
    except Exception as e:
        print(f"Failed to load {path}: {e}")
        return None

subjects = ['120', '085']
views = ['frontal', 'lateral']

# Using relative paths since this runs in the project root
base_real = 'outputs_last/test_images' # This has the exact same images as the real dir!
base_ep149 = 'outputs_ep149/generated_Images'
base_last = 'outputs_last/generated_Images'

fig, axes = plt.subplots(4, 3, figsize=(10, 14))
plt.subplots_adjust(wspace=0.05, hspace=0.2)

row_idx = 0
for subj in subjects:
    for view in views:
        # Paths
        rel_path = f'subject_{subj}/face/{view}/age_normal/normal.png'
        real_path = os.path.join(base_real, rel_path)
        ep149_path = os.path.join(base_ep149, rel_path)
        last_path = os.path.join(base_last, rel_path)
        
        img_real = load_img(real_path)
        img_ep149 = load_img(ep149_path)
        img_last = load_img(last_path)
        
        if img_real: axes[row_idx, 0].imshow(img_real)
        if img_ep149: axes[row_idx, 1].imshow(img_ep149)
        if img_last: axes[row_idx, 2].imshow(img_last)
        
        for j in range(3):
            axes[row_idx, j].axis('off')
            
        axes[row_idx, 0].set_title(f'Subject {subj} ({view.title()})\nREAL Image', fontsize=12)
        axes[row_idx, 1].set_title('Epoch 149 Output', fontsize=12)
        axes[row_idx, 2].set_title('Last Epoch Output', fontsize=12)
        
        row_idx += 1

plt.tight_layout()
plt.savefig('visualizations_comp.png', dpi=150, bbox_inches='tight')
print("Saved visualizations_comp.png")
