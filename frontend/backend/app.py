import os
import sys
import zipfile
sys.path.append("Z:/VisionExtract")

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
import torch
import uuid
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from rembg import remove
from PIL import Image
import io   

# ── CONFIG ──────────────────────────────────────────
CHECKPOINT   = "Z:/VisionExtract/training/best_pretrained_model.pth"
UPLOAD_DIR   = "Z:/VisionExtract/backend/uploads"
OUTPUT_DIR   = "Z:/VisionExtract/backend/outputs"
IMAGE_SIZE   = 256
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)

# ── LOAD MODEL ONCE AT STARTUP ───────────────────────
print("🔄 Loading model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = smp.Unet(
    encoder_name    = "resnet34",
    encoder_weights = None,
    in_channels     = 3,
    classes         = 1,
    activation      = None
).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()
print(f"✅ Model loaded on {device}")

# Load YOLOv8 once at startup
from ultralytics import YOLO
yolo_model = YOLO("yolov8n-seg.pt")
print("✅ YOLOv8 loaded!")

# ── TRANSFORM ────────────────────────────────────────
transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])


# ── INFERENCE FUNCTION ───────────────────────────────
def run_inference(image_path):
    image          = cv2.imread(image_path)
    image          = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original       = image.copy()
    orig_h, orig_w = image.shape[:2]

    transformed  = transform(image=image)
    tensor       = transformed["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        mask   = torch.sigmoid(output)
        mask   = (mask > 0.5).float()
        mask   = mask.squeeze().cpu().numpy()

    mask_resized = cv2.resize(mask, (orig_w, orig_h),
                              interpolation=cv2.INTER_NEAREST)
    isolated     = original.copy()
    isolated[mask_resized == 0] = 0
    isolated_bgr = cv2.cvtColor(isolated, cv2.COLOR_RGB2BGR)

    return isolated_bgr, mask_resized


# ── ROUTES ───────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(device)})


@app.route("/extract", methods=["POST"])
def extract():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    unique_id   = str(uuid.uuid4())[:8]
    ext         = os.path.splitext(file.filename)[1]
    input_path  = os.path.join(UPLOAD_DIR, f"{unique_id}{ext}")
    output_path = os.path.join(OUTPUT_DIR, f"{unique_id}_isolated.png")
    file.save(input_path)

    try:
        isolated, mask = run_inference(input_path)
        cv2.imwrite(output_path, isolated)
        return send_file(output_path, mimetype="image/png", as_attachment=False)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/extract-persons", methods=["POST"])
def extract_persons_route():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    unique_id  = str(uuid.uuid4())[:8]
    ext        = os.path.splitext(file.filename)[1]
    input_path = os.path.join(UPLOAD_DIR, f"{unique_id}{ext}")
    file.save(input_path)

    try:
        image        = cv2.imread(input_path)
        H_img, W_img = image.shape[:2]
        image_rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = yolo_model(input_path, classes=[0])
        result  = results[0]

        if result.masks is None:
            return jsonify({"error": "No persons detected"}), 400

        masks        = result.masks.data.cpu().numpy()
        boxes        = result.boxes.data.cpu().numpy()
        person_paths = []

        # ── Individual person extraction ──────────────
        for i, (mask, box) in enumerate(zip(masks, boxes)):
            mask_resized = cv2.resize(mask, (W_img, H_img),
                                      interpolation=cv2.INTER_NEAREST)
            isolated     = image_rgb.copy()
            isolated[mask_resized < 0.5] = 0
            isolated_bgr = cv2.cvtColor(isolated, cv2.COLOR_RGB2BGR)

            x1, y1, x2, y2 = map(int, box[:4])
            padding = 20
            x1 = max(0, x1-padding); y1 = max(0, y1-padding)
            x2 = min(W_img, x2+padding); y2 = min(H_img, y2+padding)
            cropped = isolated_bgr[y1:y2, x1:x2]

            person_path = os.path.join(OUTPUT_DIR, f"{unique_id}_person_{i+1}.png")
            cv2.imwrite(person_path, cropped)
            person_paths.append(person_path)

        # ── Combined image (all persons on black bg) ──
        combined = np.zeros_like(image)
        for mask, _ in zip(masks, boxes):
            mask_resized = cv2.resize(mask, (W_img, H_img),
                                      interpolation=cv2.INTER_NEAREST)
            combined[mask_resized >= 0.5] = image[mask_resized >= 0.5]

        combined_path = os.path.join(OUTPUT_DIR, f"{unique_id}_combined.png")
        cv2.imwrite(combined_path, combined)

        # ── ZIP with everything ───────────────────────
        zip_path = os.path.join(OUTPUT_DIR, f"{unique_id}_persons.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for path in person_paths:
                zf.write(path, os.path.basename(path))
            zf.write(combined_path, "all_persons_combined.png")

        return jsonify({
            "persons_count" : len(person_paths),
            "combined_url"  : f"/result/{unique_id}_combined.png",
            "zip_url"       : f"/result/{unique_id}_persons.zip"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/result/<filename>", methods=["GET"])
def get_result(filename):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(file_path):
        return send_file(file_path)
    return jsonify({"error": "File not found"}), 404
@app.route("/smart-extract", methods=["POST"])
def smart_extract():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    unique_id  = str(uuid.uuid4())[:8]
    ext        = os.path.splitext(file.filename)[1]
    input_path = os.path.join(UPLOAD_DIR, f"{unique_id}{ext}")
    file.save(input_path)

    try:
        # ── Step 1: Detect image type ──────────────────
        from inference.smart_router import detect_image_type
        image_type = detect_image_type(input_path)
        print(f"🔍 Detected image type: {image_type}")

        # ── Step 2: Route to correct model ─────────────
        if image_type == "single_person":
            # Use your ResNet34 U-Net
            print("→ Using ResNet34 U-Net")
            output_path = os.path.join(OUTPUT_DIR, f"{unique_id}_isolated.png")
            isolated, _ = run_inference(input_path)
            cv2.imwrite(output_path, isolated)
            return jsonify({
                "type"   : "single_person",
                "model"  : "ResNet34 U-Net",
                "url"    : f"/result/{unique_id}_isolated.png"
            })

        elif image_type == "multi_person":
            # Use YOLOv8 instance segmentation
            print("→ Using YOLOv8 segmentation")
            image        = cv2.imread(input_path)
            H_img, W_img = image.shape[:2]
            image_rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results      = yolo_model(input_path, classes=[0])
            result       = results[0]

            if result.masks is None:
                # Fallback to REMBG
                image_type = "object"
            else:
                masks        = result.masks.data.cpu().numpy()
                boxes        = result.boxes.data.cpu().numpy()
                person_paths = []

                for i, (mask, box) in enumerate(zip(masks, boxes)):
                    mask_resized = cv2.resize(mask, (W_img, H_img),
                                              interpolation=cv2.INTER_NEAREST)
                    isolated     = image_rgb.copy()
                    isolated[mask_resized < 0.5] = 0
                    isolated_bgr = cv2.cvtColor(isolated, cv2.COLOR_RGB2BGR)
                    x1,y1,x2,y2 = map(int, box[:4])
                    pad = 20
                    x1=max(0,x1-pad); y1=max(0,y1-pad)
                    x2=min(W_img,x2+pad); y2=min(H_img,y2+pad)
                    cropped = isolated_bgr[y1:y2, x1:x2]
                    p = os.path.join(OUTPUT_DIR, f"{unique_id}_person_{i+1}.png")
                    cv2.imwrite(p, cropped)
                    person_paths.append(p)

                combined = np.zeros_like(image)
                for mask, _ in zip(masks, boxes):
                    mask_resized = cv2.resize(mask, (W_img, H_img),
                                              interpolation=cv2.INTER_NEAREST)
                    combined[mask_resized >= 0.5] = image[mask_resized >= 0.5]

                combined_path = os.path.join(OUTPUT_DIR, f"{unique_id}_combined.png")
                cv2.imwrite(combined_path, combined)

                zip_path = os.path.join(OUTPUT_DIR, f"{unique_id}_persons.zip")
                with zipfile.ZipFile(zip_path, "w") as zf:
                    for p in person_paths:
                        zf.write(p, os.path.basename(p))
                    zf.write(combined_path, "all_combined.png")

                return jsonify({
                    "type"         : "multi_person",
                    "model"        : "YOLOv8 Instance Segmentation",
                    "persons_count": len(person_paths),
                    "combined_url" : f"/result/{unique_id}_combined.png",
                    "zip_url"      : f"/result/{unique_id}_persons.zip"
                })

        if image_type == "object":
            # Use REMBG for logos, products, objects, animals
            print("→ Using REMBG (U2Net)")
            with open(input_path, "rb") as f:
                input_data = f.read()

            output_data = remove(input_data)
            output_path = os.path.join(OUTPUT_DIR, f"{unique_id}_rembg.png")

            with open(output_path, "wb") as f:
                f.write(output_data)

            return jsonify({
                "type"  : "object",
                "model" : "REMBG U2Net",
                "url"   : f"/result/{unique_id}_rembg.png"
            })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── RUN ──────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 Starting VisionExtract API...")
    print("📡 API running at: http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)