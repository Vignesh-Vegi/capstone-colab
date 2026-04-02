import os
import json
import cv2
import torch
import timm
import numpy as np

from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best_mri_eva02_small.pth")
MAPPINGS_PATH = os.path.join(BASE_DIR, "model", "mappings.json")
INPUT_DIR = os.path.join(BASE_DIR, "input_scans")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

CFG = {
    "model_name": "eva02_small_patch14_224.mim_in22k",
    "img_size": 224,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(MAPPINGS_PATH, "r", encoding="utf-8") as f:
    mappings = json.load(f)

id2label = mappings["id2label"]
num_classes = len(id2label)

model = timm.create_model(CFG["model_name"], pretrained=False, num_classes=num_classes)
state = torch.load(MODEL_PATH, map_location=CFG["device"])
model.load_state_dict(state)
model.to(CFG["device"])
model.eval()

valid_transforms = transforms.Compose([
    transforms.Resize((CFG["img_size"], CFG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

target_layers = [model.blocks[-1].norm1]

def reshape_transform(tensor):
    tensor = tensor[:, 1:, :]
    grid_size = int(tensor.shape[1] ** 0.5)
    result = tensor.reshape(tensor.size(0), grid_size, grid_size, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def validate_mri_file(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()

        img = Image.open(image_path).convert("RGB")
        img.load()
        arr = np.array(img)

        if arr is None or arr.size == 0:
            return False, "FILE ERROR: Empty or unreadable image."

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        if gray.std() < 8:
            return False, "FILE ERROR: Blank or low-detail image."

        dark_ratio = np.mean(gray < 20)

        color_diff = (
            np.mean(np.abs(arr[:, :, 0].astype(float) - arr[:, :, 1].astype(float))) +
            np.mean(np.abs(arr[:, :, 1].astype(float) - arr[:, :, 2].astype(float)))
        )

        if dark_ratio < 0.15:
            return False, "FILE ERROR: Input does not look like an MRI scan."

        if color_diff > 25:
            return False, "FILE ERROR: Input appears to be a natural/color image, not MRI."

        return True, "OK"

    except (UnidentifiedImageError, OSError, SyntaxError):
        return False, "FILE ERROR: Invalid image file."

def get_brain_mask(rgb_uint8):
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.uint8(labels == largest_label) * 255

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    return mask

def make_report(filename, pred_label=None, confidence=None, error_message=None):
    if error_message:
        return f"""FILE: {filename}

STATUS: FILE ERROR
MESSAGE: {error_message}
"""

    if ("alz" in pred_label.lower()) or ("ad" in pred_label.lower()) or ("dement" in pred_label.lower()):
        meaning = "The model found Alzheimer-related patterns in this scan."
    else:
        meaning = "The model did not find strong Alzheimer-related patterns in this scan."

    return f"""FILE: {filename}

STATUS: SUCCESS
PREDICTION: {pred_label}
CONFIDENCE: {confidence:.1%}

INTERPRETATION:
{meaning}

NOTE:
This heatmap is an AI explanation aid only, not a final medical diagnosis.
"""

def process_scan(image_path, threshold_percent=95):
    filename = os.path.basename(image_path)
    name_no_ext = os.path.splitext(filename)[0]

    out_dir = os.path.join(OUTPUT_DIR, name_no_ext)
    os.makedirs(out_dir, exist_ok=True)

    is_valid, msg = validate_mri_file(image_path)
    if not is_valid:
        with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
            f.write(make_report(filename, error_message=msg))
        print(msg)
        return

    image = Image.open(image_path).convert("RGB")
    image_resized = image.resize((CFG["img_size"], CFG["img_size"]))
    rgb_img = np.array(image_resized).astype(np.float32) / 255.0
    rgb_uint8 = np.uint8(rgb_img * 255)

    input_tensor = valid_transforms(image).unsqueeze(0).to(CFG["device"])

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        pred_idx = output.argmax(dim=1).item()
        confidence = probs[0, pred_idx].item()

    cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform)
    targets = [ClassifierOutputTarget(pred_idx)]
    cam_map = cam(input_tensor=input_tensor, targets=targets)[0]

    cam_map = cam_map - cam_map.min()
    cam_map = cam_map / (cam_map.max() + 1e-8)
    cam_map = cv2.GaussianBlur(cam_map, (7, 7), 0)

    brain_mask = get_brain_mask(rgb_uint8) / 255.0
    cam_map = cam_map * brain_mask

    brain_values = cam_map[brain_mask > 0.2]
    thresh = np.percentile(brain_values, threshold_percent) if len(brain_values) > 0 else 0.5
    hot_mask = (cam_map >= thresh).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    hot_mask = cv2.morphologyEx(hot_mask, cv2.MORPH_OPEN, kernel)
    hot_mask = cv2.morphologyEx(hot_mask, cv2.MORPH_CLOSE, kernel)

    overlay = rgb_uint8.copy()
    red_layer = np.zeros_like(rgb_uint8)
    red_layer[:, :, 0] = 255

    alpha = 0.45
    for c in range(3):
        overlay[:, :, c] = np.where(
            hot_mask == 1,
            (1 - alpha) * overlay[:, :, c] + alpha * red_layer[:, :, c],
            overlay[:, :, c]
        )

    contour_img = overlay.copy()
    contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)

    try:
        pred_label = id2label[str(pred_idx)]
    except:
        pred_label = id2label[pred_idx]

    Image.fromarray(rgb_uint8).save(os.path.join(out_dir, "original.png"))
    Image.fromarray(np.uint8(cam_map * 255)).save(os.path.join(out_dir, "heatmap.png"))
    Image.fromarray(overlay).save(os.path.join(out_dir, "overlay.png"))
    Image.fromarray(contour_img).save(os.path.join(out_dir, "contour.png"))

    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(make_report(filename, pred_label, confidence))

    print(f"Done: {filename}")
    print(f"Saved to: {out_dir}")

if __name__ == "__main__":
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    if not files:
        print("Put one MRI image inside input_scans folder first.")
    else:
        for f in files:
            process_scan(os.path.join(INPUT_DIR, f))