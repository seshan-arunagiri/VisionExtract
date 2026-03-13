import os
import cv2
import numpy as np
from ultralytics import YOLO
import zipfile

# ── CONFIG ──────────────────────────────────────────
OUTPUT_DIR = "Z:/VisionExtract/inference/yolo_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ────────────────────────────────────────────────────

# Load YOLOv8 model (downloads automatically)
print("🔄 Loading YOLOv8 model...")
model = YOLO("yolov8n-seg.pt")
print("✅ YOLOv8 loaded!")


def extract_persons(image_path, save=True):
    """
    Detects all persons in image and isolates each one separately
    Returns list of isolated person images
    """
    image    = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    H, W     = image.shape[:2]

    # Run YOLOv8 inference
    results  = model(image_path, classes=[0])  # class 0 = person
    result   = results[0]

    filename = os.path.splitext(os.path.basename(image_path))[0]
    saved_paths = []

    if result.masks is None:
        print("⚠️ No persons detected!")
        return []

    masks = result.masks.data.cpu().numpy()
    boxes = result.boxes.data.cpu().numpy()

    print(f"✅ Detected {len(masks)} person(s)")

    for i, (mask, box) in enumerate(zip(masks, boxes)):
        # Resize mask to original image size
        mask_resized = cv2.resize(
            mask,
            (W, H),
            interpolation=cv2.INTER_NEAREST
        )

        # Isolate person
        isolated      = image_rgb.copy()
        isolated[mask_resized < 0.5] = 0
        isolated_bgr  = cv2.cvtColor(isolated, cv2.COLOR_RGB2BGR)

        # Crop to bounding box
        x1, y1, x2, y2 = map(int, box[:4])
        padding = 20
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(W, x2 + padding)
        y2 = min(H, y2 + padding)
        cropped = isolated_bgr[y1:y2, x1:x2]

        if save:
            output_path = os.path.join(
                OUTPUT_DIR, f"{filename}_person_{i+1}.png"
            )
            cv2.imwrite(output_path, cropped)
            saved_paths.append(output_path)
            print(f"✅ Person {i+1} saved: {output_path}")

    # Create ZIP of all persons
    if save and saved_paths:
        zip_path = os.path.join(OUTPUT_DIR, f"{filename}_all_persons.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for path in saved_paths:
                zf.write(path, os.path.basename(path))
        print(f"✅ ZIP saved: {zip_path}")
        return saved_paths, zip_path

    return saved_paths, None


# ── TEST ─────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Test with a COCO image with multiple people
    TEST_IMAGE = "Z:/VisionExtract/dataset/coco2017/val2017/000000000139.jpg"

    print(f"\n🚀 Running YOLOv8 multi-person extraction...\n")
    saved_paths, zip_path = extract_persons(TEST_IMAGE)

    if saved_paths:
        # Visualize results
        num_persons = len(saved_paths)
        fig, axes   = plt.subplots(1, num_persons + 1,
                                   figsize=(4 * (num_persons + 1), 5))

        # Original
        original = cv2.cvtColor(cv2.imread(TEST_IMAGE), cv2.COLOR_BGR2RGB)
        axes[0].imshow(original)
        axes[0].set_title("Original")
        axes[0].axis("off")

        # Each person
        for i, path in enumerate(saved_paths):
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            axes[i+1].imshow(img)
            axes[i+1].set_title(f"Person {i+1}")
            axes[i+1].axis("off")

        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "yolo_test_result.png"),
            dpi=150
        )
        plt.show()
        print(f"\n🎉 Multi-person extraction complete!")
    else:
        print("No persons found in test image. Try a different image.")