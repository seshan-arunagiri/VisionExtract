import os
import sys
sys.path.append("Z:/VisionExtract")

import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from torch.utils.data import DataLoader

from model.unet import UNet
from preprocessing.dataset import COCOSegmentationDataset

# ── CONFIG ──────────────────────────────────────────
DATASET_DIR  = "Z:/VisionExtract/dataset/coco2017"
ANN_FILE     = os.path.join(DATASET_DIR, "annotations/instances_val2017.json")
IMG_DIR      = os.path.join(DATASET_DIR, "val2017")
CHECKPOINT = "Z:/VisionExtract/training/best_pretrained_model.pth"
OUTPUT_DIR   = "Z:/VisionExtract/training/results"
IMAGE_SIZE   = 256
NUM_SAMPLES  = 8
# ────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)


def iou_score(pred, target, threshold=0.5):
    pred  = (torch.sigmoid(pred) > threshold).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target).clamp(0, 1).sum(dim=(1, 2, 3))
    return ((inter + 1e-6) / (union + 1e-6)).mean().item()


def dice_score(pred, target, threshold=0.5):
    pred  = (torch.sigmoid(pred) > threshold).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    return ((2 * inter + 1e-6) / (pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + 1e-6)).mean().item()


def pixel_accuracy(pred, target, threshold=0.5):
    pred    = (torch.sigmoid(pred) > threshold).float()
    correct = (pred == target).float().sum()
    total   = torch.numel(pred)
    return (correct / total).item()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")

    # Load dataset
    dataset = COCOSegmentationDataset(
        img_dir    = IMG_DIR,
        ann_file   = ANN_FILE,
        image_size = IMAGE_SIZE,
        augment    = False
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    # Load model
    import segmentation_models_pytorch as smp
    model = smp.Unet(
    encoder_name    = "resnet34",
    encoder_weights = None,
    in_channels     = 3,
    classes         = 1,
    activation      = None
).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    print(f"✅ Model loaded from {CHECKPOINT}")

    # ── QUANTITATIVE EVALUATION ──────────────────────
    print("\n📊 Running evaluation on full validation set...")
    total_iou   = 0
    total_dice  = 0
    total_acc   = 0
    num_batches = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks  = masks.to(device)
            outputs = model(images)

            total_iou  += iou_score(outputs, masks)
            total_dice += dice_score(outputs, masks)
            total_acc  += pixel_accuracy(outputs, masks)
            num_batches += 1

    avg_iou  = total_iou  / num_batches
    avg_dice = total_dice / num_batches
    avg_acc  = total_acc  / num_batches

    print(f"\n{'='*50}")
    print(f"📈 FINAL EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"✅ IoU Score      : {avg_iou:.4f}")
    print(f"✅ Dice Score     : {avg_dice:.4f}")
    print(f"✅ Pixel Accuracy : {avg_acc:.4f} ({avg_acc*100:.2f}%)")
    print(f"{'='*50}")

    # ── VISUAL RESULTS ───────────────────────────────
    print(f"\n🖼️  Generating visual results for {NUM_SAMPLES} samples...")

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(NUM_SAMPLES, 4, figsize=(20, NUM_SAMPLES * 4))
    col_titles = ["Original Image", "Ground Truth Mask", "Predicted Mask", "Isolated Subject"]

    for col, title in enumerate(col_titles):
        axes[0][col].set_title(title, fontsize=14, fontweight="bold")

    sample_dataset = COCOSegmentationDataset(
        img_dir    = IMG_DIR,
        ann_file   = ANN_FILE,
        image_size = IMAGE_SIZE,
        augment    = False
    )

    with torch.no_grad():
        for i in range(NUM_SAMPLES):
            image_tensor, mask_tensor = sample_dataset[i * 50]

            # Denormalize image for display
            img_np = image_tensor.permute(1, 2, 0).numpy()
            img_np = (img_np * std + mean).clip(0, 1)

            # Ground truth mask
            gt_mask = mask_tensor.squeeze().numpy()

            # Predicted mask
            input_tensor = image_tensor.unsqueeze(0).to(device)
            output       = model(input_tensor)
            pred_mask    = (torch.sigmoid(output) > 0.5).float()
            pred_np      = pred_mask.squeeze().cpu().numpy()

            # Isolated subject
            isolated      = img_np.copy()
            isolated[pred_np == 0] = 0

            # Plot
            axes[i][0].imshow(img_np)
            axes[i][1].imshow(gt_mask, cmap="gray")
            axes[i][2].imshow(pred_np, cmap="gray")
            axes[i][3].imshow(isolated)

            for j in range(4):
                axes[i][j].axis("off")

    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, "evaluation_results.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n✅ Visual results saved: {output_path}")
    print(f"🎉 Week 4 Evaluation Complete!")