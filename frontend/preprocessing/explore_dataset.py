import json
import os
import matplotlib.pyplot as plt
import numpy as np
import random
import cv2
from PIL import Image
from collections import defaultdict

# ── CONFIG ──────────────────────────────────────────
DATASET_DIR = "Z:/VisionExtract/dataset/coco2017"
ANN_FILE    = os.path.join(DATASET_DIR, "annotations/instances_val2017.json")
IMG_DIR     = os.path.join(DATASET_DIR, "val2017")
NUM_SAMPLES = 5
# ────────────────────────────────────────────────────

print("📂 Loading annotations...")
with open(ANN_FILE, "r") as f:
    coco_data = json.load(f)

images      = coco_data["images"]
annotations = coco_data["annotations"]
categories  = coco_data["categories"]

print(f"✅ Total Images     : {len(images)}")
print(f"✅ Total Annotations: {len(annotations)}")
print(f"✅ Total Categories : {len(categories)}")
print()

print("📋 Categories:")
for cat in categories:
    print(f"   [{cat['id']:3d}] {cat['name']}")
print()

# Build lookups
id_to_file  = {img["id"]: img["file_name"] for img in images}
img_to_anns = defaultdict(list)
for ann in annotations:
    img_to_anns[ann["image_id"]].append(ann)

# Pick random samples
sample_ids = random.sample(list(id_to_file.keys()), NUM_SAMPLES)

print(f"🖼️  Showing {NUM_SAMPLES} sample images...\n")

fig, axes = plt.subplots(NUM_SAMPLES, 3, figsize=(15, NUM_SAMPLES * 4))

for i, img_id in enumerate(sample_ids):
    file_name = id_to_file[img_id]
    img_path  = os.path.join(IMG_DIR, file_name)

    # Load image
    img    = Image.open(img_path).convert("RGB")
    img_np = np.array(img)
    H, W   = img_np.shape[:2]

    # Build binary mask
    binary_mask = np.zeros((H, W), dtype=np.uint8)
    ann_list    = img_to_anns[img_id]

    for ann in ann_list:
        if isinstance(ann["segmentation"], list):
            for seg in ann["segmentation"]:
                pts = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(binary_mask, [pts], 1)

    # Apply mask → black background
    isolated = img_np.copy()
    isolated[binary_mask == 0] = 0

    # Plot original
    axes[i][0].imshow(img_np)
    axes[i][0].set_title(f"Original | ID: {img_id}")
    axes[i][0].axis("off")

    # Plot binary mask
    axes[i][1].imshow(binary_mask, cmap="gray")
    axes[i][1].set_title(f"Binary Mask | Objects: {len(ann_list)}")
    axes[i][1].axis("off")

    # Plot isolated subject
    axes[i][2].imshow(isolated)
    axes[i][2].set_title("Subject Isolated")
    axes[i][2].axis("off")

plt.tight_layout()
output_path = "preprocessing/dataset_exploration.png"
plt.savefig(output_path, dpi=150)
plt.show()
print(f"✅ Saved: {output_path}")