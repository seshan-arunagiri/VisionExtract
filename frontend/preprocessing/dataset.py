import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import defaultdict

# ── CONFIG ──────────────────────────────────────────
DATASET_DIR  = "Z:/VisionExtract/dataset/coco2017"
ANN_FILE     = os.path.join(DATASET_DIR, "annotations/instances_val2017.json")
IMG_DIR      = os.path.join(DATASET_DIR, "val2017")
IMAGE_SIZE   = 256
BATCH_SIZE   = 8
# ────────────────────────────────────────────────────


class COCOSegmentationDataset(Dataset):
    def __init__(self, img_dir, ann_file, image_size=256, augment=False):
        self.img_dir    = img_dir
        self.image_size = image_size
        self.augment    = augment

        # Load annotations
        print("📂 Loading annotations...")
        with open(ann_file, "r") as f:
            coco_data = json.load(f)

        # Build lookups
        self.images      = coco_data["images"]
        self.id_to_file  = {img["id"]: img["file_name"] for img in self.images}
        self.img_to_anns = defaultdict(list)
        for ann in coco_data["annotations"]:
            self.img_to_anns[ann["image_id"]].append(ann)

        self.image_ids = list(self.id_to_file.keys())
        print(f"✅ Dataset loaded: {len(self.image_ids)} images")

        # Augmentation transforms
        if augment:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.RandomBrightnessContrast(p=0.4),
                A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, p=0.4),
                A.Rotate(limit=20, p=0.4),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=20, p=0.4),
                A.ElasticTransform(p=0.2),
                A.GridDistortion(p=0.2),
                A.GaussNoise(p=0.2),
                A.MotionBlur(p=0.2),
                A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id    = self.image_ids[idx]
        file_name = self.id_to_file[img_id]
        img_path  = os.path.join(self.img_dir, file_name)

        # Load image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        H, W  = image.shape[:2]

        # Build binary mask
        mask     = np.zeros((H, W), dtype=np.uint8)
        ann_list = self.img_to_anns[img_id]

        for ann in ann_list:
            if isinstance(ann["segmentation"], list):
                for seg in ann["segmentation"]:
                    pts = np.array(seg).reshape(-1, 2).astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)

        # Apply transforms
        transformed = self.transform(image=image, mask=mask)
        image       = transformed["image"]        # Tensor [3, 256, 256]
        mask        = transformed["mask"]         # Tensor [256, 256]
        mask        = mask.unsqueeze(0).float()   # Tensor [1, 256, 256]

        return image, mask


# ── TEST THE DATASET ─────────────────────────────────
if __name__ == "__main__":
    print("\n🔧 Testing WITHOUT augmentation:")
    dataset = COCOSegmentationDataset(
        img_dir    = IMG_DIR,
        ann_file   = ANN_FILE,
        image_size = IMAGE_SIZE,
        augment    = False
    )

    # Test single item
    image, mask = dataset[0]
    print(f"✅ Image shape : {image.shape}")
    print(f"✅ Mask shape  : {mask.shape}")
    print(f"✅ Image dtype : {image.dtype}")
    print(f"✅ Mask values : min={mask.min():.0f} max={mask.max():.0f}")
    print(f"✅ Image range : min={image.min():.3f} max={image.max():.3f}")

    print("\n🔧 Testing WITH augmentation:")
    dataset_aug = COCOSegmentationDataset(
        img_dir    = IMG_DIR,
        ann_file   = ANN_FILE,
        image_size = IMAGE_SIZE,
        augment    = True
    )
    image_aug, mask_aug = dataset_aug[0]
    print(f"✅ Augmented image shape: {image_aug.shape}")
    print(f"✅ Augmented mask shape : {mask_aug.shape}")

    print("\n🔧 Testing DataLoader (batch size 8):")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    images, masks = next(iter(loader))
    print(f"✅ Batch image shape: {images.shape}")
    print(f"✅ Batch mask shape : {masks.shape}")

    print("\n🎉 Week 2 preprocessing pipeline is ready!")