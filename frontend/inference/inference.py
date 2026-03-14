import os
import sys
sys.path.append("Z:/VisionExtract")

import torch
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp

# ── CONFIG ──────────────────────────────────────────
CHECKPOINT  = "Z:/VisionExtract/training/best_pretrained_model.pth"
IMAGE_SIZE  = 256
OUTPUT_DIR  = "Z:/VisionExtract/inference/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ────────────────────────────────────────────────────

# ── LOAD MODEL ───────────────────────────────────────
def load_model(checkpoint=CHECKPOINT):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = smp.Unet(
        encoder_name    = "resnet34",
        encoder_weights = None,
        in_channels     = 3,
        classes         = 1,
        activation      = None
    ).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    print(f"✅ Model loaded on {device}")
    return model, device


# ── PREPROCESS ───────────────────────────────────────
def preprocess(image_path, image_size=IMAGE_SIZE):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original = image.copy()
    original_size = (image.shape[1], image.shape[0])  # W, H

    transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    transformed = transform(image=image)
    tensor = transformed["image"].unsqueeze(0)  # [1, 3, 256, 256]
    return tensor, original, original_size


# ── INFERENCE ────────────────────────────────────────
def predict(model, device, tensor, threshold=0.5):
    with torch.no_grad():
        tensor = tensor.to(device)
        output = model(tensor)
        mask   = torch.sigmoid(output)
        mask   = (mask > threshold).float()
        mask   = mask.squeeze().cpu().numpy()  # [256, 256]
    return mask


# ── POSTPROCESS ──────────────────────────────────────
def postprocess(original, mask, original_size):
    # Resize mask back to original image size
    mask_resized = cv2.resize(
        mask,
        original_size,
        interpolation=cv2.INTER_NEAREST
    )

    # Apply mask to original image
    isolated = original.copy()
    isolated[mask_resized == 0] = 0

    # Convert to BGR for saving
    isolated_bgr = cv2.cvtColor(isolated, cv2.COLOR_RGB2BGR)
    mask_uint8   = (mask_resized * 255).astype(np.uint8)

    return isolated_bgr, mask_uint8


# ── FULL PIPELINE ────────────────────────────────────
def run_inference(image_path, model=None, device=None, save=True):
    if model is None:
        model, device = load_model()

    # Get filename
    filename = os.path.splitext(os.path.basename(image_path))[0]

    # Pipeline
    tensor, original, original_size = preprocess(image_path)
    mask                            = predict(model, device, tensor)
    isolated, mask_uint8            = postprocess(original, mask, original_size)

    if save:
        # Save isolated subject
        isolated_path = os.path.join(OUTPUT_DIR, f"{filename}_isolated.png")
        mask_path     = os.path.join(OUTPUT_DIR, f"{filename}_mask.png")
        cv2.imwrite(isolated_path, isolated)
        cv2.imwrite(mask_path, mask_uint8)
        print(f"✅ Isolated subject saved: {isolated_path}")
        print(f"✅ Mask saved            : {mask_path}")
        return isolated_path, mask_path

    return isolated, mask_uint8


# ── TEST ─────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Use a sample image from dataset
    TEST_IMAGE = "C:/Users/ASUS/Downloads/001.jpg"

    print("🚀 Running inference pipeline...\n")
    model, device = load_model()

    isolated_path, mask_path = run_inference(TEST_IMAGE, model, device)

    # Visualize
    original = cv2.cvtColor(cv2.imread(TEST_IMAGE), cv2.COLOR_BGR2RGB)
    mask     = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    isolated = cv2.cvtColor(cv2.imread(isolated_path), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original);  axes[0].set_title("Original");         axes[0].axis("off")
    axes[1].imshow(mask, cmap="gray"); axes[1].set_title("Mask");     axes[1].axis("off")
    axes[2].imshow(isolated);  axes[2].set_title("Isolated Subject"); axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "inference_test.png"), dpi=150)
    plt.show()
    print("\n🎉 Inference pipeline complete!")