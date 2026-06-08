import pptx
import os

pptx_path = "/DATA/Naresh_37/update_cross/Retrival_metrics_and_model_explainability.pptx"
if not os.path.exists(pptx_path):
    pptx_path = "/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/update_cross/Retrival_metrics_and_model_explainability.pptx"

prs = pptx.Presentation(pptx_path)
print(f"Total slides in this presentation: {len(prs.slides)}")

for i in range(max(0, len(prs.slides) - 10), len(prs.slides)):
    slide = prs.slides[i]
    print(f"\n=== Slide {i+1} ===")
    title = "No Title"
    if slide.shapes.title:
        title = slide.shapes.title.text
    else:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                title = shape.text.strip().split('\n')[0]
                break
    print(f"Title: {title}")
    print("Content:")
    for shape in slide.shapes:
        if hasattr(shape, "text") and shape.text.strip():
            print(f" - [{shape.name}]: {shape.text.strip()[:100]}")
