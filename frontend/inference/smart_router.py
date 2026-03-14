import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8 for detection
detector = YOLO("yolov8n.pt")

def detect_image_type(image_path):
    """
    Detects what kind of image this is and returns routing decision.
    Returns: 'single_person', 'multi_person', 'object'
    """
    results = detector(image_path, verbose=False)
    result  = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return "object"

    # Count persons (class 0)
    classes     = result.boxes.cls.cpu().numpy().astype(int)
    person_count = int((classes == 0).sum())

    if person_count == 0:
        return "object"
    elif person_count == 1:
        return "single_person"
    else:
        return "multi_person"


if __name__ == "__main__":
    # Test
    test_images = [
        "C:/Users/ASUS/Pictures/test_person.jpg",
        "C:/Users/ASUS/Pictures/test_group.jpg",
        "C:/Users/ASUS/Pictures/test_logo.png",
    ]
    for img in test_images:
        try:
            result = detect_image_type(img)
            print(f"{img} → {result}")
        except:
            pass