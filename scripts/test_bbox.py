import cv2
import numpy as np

def estimate_foreground_bbox_old(img, thresh=18, corner_frac=0.12, min_area=50):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    c = max(8, int(min(h, w) * corner_frac))

    corners = np.concatenate([
        gray[:c, :c].reshape(-1),
        gray[:c, -c:].reshape(-1),
        gray[-c:, :c].reshape(-1),
        gray[-c:, -c:].reshape(-1),
    ])
    bg = float(np.median(corners))
    print(f"Old bg median: {bg}")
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

    pad_x = max(12, int(bw * 0.14))
    pad_y = max(12, int(bh * 0.16))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)
    return (x1, y1, x2, y2)


def estimate_foreground_bbox_new(img, thresh=18, corner_frac=0.12, min_area=50):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    c = max(8, int(min(h, w) * corner_frac))

    # Use only top corners!
    corners = np.concatenate([
        gray[:c, :c].reshape(-1),
        gray[:c, -c:].reshape(-1),
    ])
    bg = float(np.median(corners))
    print(f"New bg median: {bg}")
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

    pad_x = max(12, int(bw * 0.14))
    pad_y = max(12, int(bh * 0.16))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)
    return (x1, y1, x2, y2)

img_path = "/DATA/Naresh_37/full_dataset/subject_077/face/frontal/age_normal/normal.png"
img = cv2.imread(img_path)
print(f"Image shape: {img.shape}")

bbox_old = estimate_foreground_bbox_old(img)
print(f"Old bbox: {bbox_old}")

bbox_new = estimate_foreground_bbox_new(img)
print(f"New bbox: {bbox_new}")

