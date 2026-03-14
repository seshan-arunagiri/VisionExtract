import os
import sys
sys.path.append("Z:/VisionExtract")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.unet import UNet
from preprocessing.dataset import COCOSegmentationDataset

# ── CONFIG ──────────────────────────────────────────
DATASET_DIR  = "Z:/VisionExtract/dataset/coco2017"
TRAIN_ANN    = os.path.join(DATASET_DIR, "annotations/instances_train2017.json")
TRAIN_IMG    = os.path.join(DATASET_DIR, "train2017")
VAL_ANN      = os.path.join(DATASET_DIR, "annotations/instances_val2017.json")
VAL_IMG      = os.path.join(DATASET_DIR, "val2017")
CHECKPOINT   = "Z:/VisionExtract/training/best_model_v2.pth"

IMAGE_SIZE   = 256
BATCH_SIZE   = 8
EPOCHS       = 25
LR           = 3e-4
# ────────────────────────────────────────────────────


# ── METRICS ─────────────────────────────────────────
def iou_score(pred, target, threshold=0.5):
    pred   = (torch.sigmoid(pred) > threshold).float()
    inter  = (pred * target).sum(dim=(1, 2, 3))
    union  = (pred + target).clamp(0, 1).sum(dim=(1, 2, 3))
    iou    = (inter + 1e-6) / (union + 1e-6)
    return iou.mean().item()


def dice_score(pred, target, threshold=0.5):
    pred   = (torch.sigmoid(pred) > threshold).float()
    inter  = (pred * target).sum(dim=(1, 2, 3))
    dice   = (2 * inter + 1e-6) / (pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + 1e-6)
    return dice.mean().item()


# ── LOSS ────────────────────────────────────────────
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        bce_loss  = self.bce(pred, target)
        pred_sig  = torch.sigmoid(pred)
        inter     = (pred_sig * target).sum(dim=(1, 2, 3))
        dice_loss = 1 - (2 * inter + 1e-6) / (pred_sig.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + 1e-6)
        return bce_loss + dice_loss.mean()


# ── TRAINING LOOP ────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_iou  = 0

    loop = tqdm(loader, desc="Training", leave=False)
    for images, masks in loop:
        images = images.to(device)
        masks  = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_iou  += iou_score(outputs, masks)
        loop.set_postfix(loss=loss.item())

    return total_loss / len(loader), total_iou / len(loader)


# ── VALIDATION LOOP ──────────────────────────────────
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_iou  = 0
    total_dice = 0

    with torch.no_grad():
        loop = tqdm(loader, desc="Validating", leave=False)
        for images, masks in loop:
            images  = images.to(device)
            masks   = masks.to(device)
            outputs = model(images)
            loss    = criterion(outputs, masks)

            total_loss += loss.item()
            total_iou  += iou_score(outputs, masks)
            total_dice += dice_score(outputs, masks)

    return (total_loss / len(loader),
            total_iou  / len(loader),
            total_dice / len(loader))


# ── MAIN ─────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")

    # Separate train and val datasets
    train_dataset = COCOSegmentationDataset(
        img_dir    = TRAIN_IMG,
        ann_file   = TRAIN_ANN,
        image_size = IMAGE_SIZE,
        augment    = True
    )

    val_dataset = COCOSegmentationDataset(
        img_dir    = VAL_IMG,
        ann_file   = VAL_ANN,
        image_size = IMAGE_SIZE,
        augment    = False
    )

    print(f"✅ Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    model     = UNet(in_channels=3, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = BCEDiceLoss()

    best_iou = 0.0
    print(f"\n🚀 Starting training for {EPOCHS} epochs...\n")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_iou = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_iou, val_dice = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f} | Val Dice: {val_dice:.4f}")

        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), CHECKPOINT)
            print(f"   💾 Best model saved! IoU: {best_iou:.4f}")

    print(f"\n🎉 Training complete! Best IoU: {best_iou:.4f}")
    print(f"💾 Model saved at: {CHECKPOINT}")   