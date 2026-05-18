import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2

ckpt_path = "output/runs/train_mobilenet_v2_20260512_095919/checkpoints/best.pt"

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
class_names = ckpt["class_names"]

model = mobilenet_v2()
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

fresh_idx  = class_names.index("fresh")
rotten_idx = class_names.index("rotten")   

# GRAD-CAM
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self.forward_hook)
        self.target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx):
        input_tensor = input_tensor.clone().detach().requires_grad_(True)

        output = self.model(input_tensor)
        self.model.zero_grad()

        loss = output[0, class_idx]
        loss.backward()

        grads = self.gradients[0].detach().numpy()
        acts  = self.activations[0].detach().numpy()

        weights = np.mean(grads, axis=(1, 2))

        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam

# SEGMENT MEAT — FIXED
def segment_meat(image):
    img = (image * 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    rgb = img.copy()
    r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]

    # 1. MASK WHITE/GRAY (đĩa trắng) 
    white_mask = (
        (r > 180) & (g > 180) & (b > 180) &
        (np.abs(r.astype(int) - g.astype(int)) < 25) &
        (np.abs(r.astype(int) - b.astype(int)) < 25)
    ).astype(np.uint8) * 255

    # 2. MASK BLUE/PURPLE BACKGROUND (đĩa xanh/tím) 
    lower_blue_bg = np.array([90, 20, 80])
    upper_blue_bg = np.array([145, 180, 255])
    blue_bg_mask  = cv2.inRange(hsv, lower_blue_bg, upper_blue_bg)

    # 3. MASK RED (thịt tươi: H=0-20 và 155-180, S cao) 
    lower_red1 = np.array([0,  50, 40])
    upper_red1 = np.array([20, 255, 255])
    lower_red2 = np.array([155, 50, 40])
    upper_red2 = np.array([180, 255, 255])
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + \
               cv2.inRange(hsv, lower_red2, upper_red2)

    # 4. MASK DARK MEAT (thịt rotten: nâu sẫm/đen)
    lower_dark = np.array([0,  20, 20])
    upper_dark = np.array([30, 255, 120])
    mask_dark  = cv2.inRange(hsv, lower_dark, upper_dark)

    lower_dark2 = np.array([0,  60, 40])
    upper_dark2 = np.array([25, 255, 180])
    mask_dark2  = cv2.inRange(hsv, lower_dark2, upper_dark2)

    # 5. COMBINE
    mask = cv2.add(mask_red, cv2.add(mask_dark, mask_dark2))

    mask[white_mask   == 255] = 0
    mask[blue_bg_mask == 255] = 0

    # 6. MORPHOLOGY CLEAN 
    kernel_close = np.ones((9, 9), np.uint8)  
    kernel_open  = np.ones((3, 3), np.uint8) 

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel_open)
    mask = cv2.medianBlur(mask, 5)

    return mask

def keep_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return mask

    # Lọc contour quá nhỏ
    contours = [c for c in contours if cv2.contourArea(c) > 800]

    if len(contours) == 0:
        return mask

    largest = max(contours, key=cv2.contourArea)

    new_mask = np.zeros_like(mask)
    cv2.drawContours(new_mask, [largest], -1, 255, -1)

    return new_mask

# CAM QUALITY CHECK — NEW
def cam_quality_check(cam: np.ndarray, mask: np.ndarray) -> float:
    mask_binary = (mask > 0).astype(np.float32)
    total_energy = cam.sum() + 1e-8
    inside_energy = (cam * mask_binary).sum()
    return float(inside_energy / total_energy)

# FEATURE EXTRACTION
def extract_features(image, cam, mask):
    # Chỉ quan tâm đến CAM trong vùng mask
    cam_masked = cam * (mask / 255.0)

    roi = image.copy()
    roi[mask == 0] = 0

    pixels = roi.reshape(-1, 3)
    pixels = pixels[np.any(pixels > 0, axis=1)]

    if len(pixels) == 0:
        return 0, 0, 0

    mean_rgb = np.mean(pixels, axis=0)
    r, g, b  = mean_rgb
    redness = (r - (g + b)/2) / 255.0
    redness = np.clip(redness, 0, 1)

    gray = cv2.cvtColor((roi * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = gray[gray > 0]

    brightness    = np.mean(gray) / 255.0 if len(gray) > 0 else 0
    texture       = np.var(gray) / 1000.0 if len(gray) > 0 else 0
    texture_score = 1 / (1 + texture)

    return redness, brightness, texture_score

# INIT
target_layer = model.features[-1]
gradcam = GradCAM(model, target_layer)

test_dir = "output/preprocessed/test"

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

test_ds = datasets.ImageFolder(test_dir, transform=tf)
loader  = DataLoader(test_ds, batch_size=32, shuffle=False)

save_dir = Path("output/gradcam")
csv_dir  = Path("output/csv")
save_dir.mkdir(parents=True, exist_ok=True)
csv_dir.mkdir(parents=True, exist_ok=True)

# INFERENCE
TEMPERATURE = 2.0

# Ngưỡng CAM quality: nếu < threshold thì giảm tin cậy vào features
CAM_QUALITY_THRESHOLD = 0.35

results = []
idx = 0

print("[INFO] Running inference + GradCAM...")

for images, labels in loader:

    with torch.no_grad():
        outputs = model(images)
        outputs = outputs / TEMPERATURE
        probs   = torch.softmax(outputs, dim=1)

    for i in range(len(images)):
        path, label  = test_ds.samples[idx]
        true_label   = class_names[label]

        prob_fresh   = probs[i][fresh_idx].item()
        prob_rotten  = probs[i][rotten_idx].item()
        pred_class   = class_names[torch.argmax(probs[i]).item()]

        # UNNORMALIZE
        img = images[i].permute(1, 2, 0).numpy()
        img = (img * np.array([0.229, 0.224, 0.225]) +
               np.array([0.485, 0.456, 0.406]))
        img = np.clip(img, 0, 1)

        # SEGMENT
        mask = segment_meat(img)
        mask = keep_largest_contour(mask)

        if mask.sum() == 0:
            mask = np.ones((224, 224), dtype=np.uint8) * 255

        img_segmented       = img.copy()
        img_segmented[mask == 0] = 0

        # RE-NORMALIZE 
        img_tensor  = torch.tensor(img_segmented.transpose(2, 0, 1)).float()
        img_tensor  = (img_tensor - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / \
                      torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        input_tensor = img_tensor.unsqueeze(0)

        pred_idx = rotten_idx if pred_class == "rotten" else fresh_idx
        cam      = gradcam.generate(input_tensor, pred_idx)

        # CAM QUALITY CHECK — NEW 
        cam_quality = cam_quality_check(cam, mask)
        cam_reliable = cam_quality >= CAM_QUALITY_THRESHOLD

        # FEATURE
        redness, brightness, texture_score = extract_features(img, cam, mask)

        # FINAL SCORE
        if cam_reliable:
            score = (
                0.80 * prob_fresh +
                0.11 * redness +
                0.045 * brightness +
                0.045 * texture_score
            )
        else:
            score = (
                0.90 * prob_fresh +
                0.05 * redness +
                0.025 * brightness +
                0.025 * texture_score
            )

        # Giới hạn score trong khoảng 0-1
        score = np.clip(score, 0, 1)

        freshness = score * 100

        # VISUAL: overlay CAM lên ảnh gốc 
        heatmap  = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap  = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
        overlay  = 0.6 * img + 0.4 * heatmap

        # Vẽ viền mask lên overlay để debug segmentation
        contours_vis, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay_vis      = (overlay * 255).astype(np.uint8)
        cv2.drawContours(overlay_vis, contours_vis, -1, (0, 255, 0), 2)

        img_name  = Path(path).stem
        save_path = save_dir / f"{img_name}_cam.jpg"
        cv2.imwrite(
            str(save_path),
            cv2.cvtColor(overlay_vis, cv2.COLOR_RGB2BGR)
        )

        results.append({
            "image":           img_name,
            "true_label":      true_label,
            "pred":            pred_class,
            "prob_fresh":      round(prob_fresh, 4),
            "prob_rotten":     round(prob_rotten, 4),
            "cam_quality":     round(cam_quality, 4),   
            "cam_reliable":    cam_reliable,             
            "redness":         round(redness, 4),
            "brightness":      round(brightness, 4),
            "texture":         round(texture_score, 4),
            "freshness_score": round(freshness, 2),
        })

        idx += 1

# DATAFRAME
df = pd.DataFrame(results)

def freshness_level(score: float) -> str:    
    if score >= 70:
        return "Fresh"
    elif score >= 55:
        return "Acceptable"
    elif score >= 35:
        return "Near Spoilage"
    else:
        return "Rotten"       

df["freshness_level"] = df["freshness_score"].apply(freshness_level)

csv_path = csv_dir / "freshness_final.csv"
df.to_csv(csv_path, index=False)

print(f"[INFO] Saved CSV: {csv_path}")

# Stats về CAM quality
n_unreliable = (~df["cam_reliable"]).sum()
print(f"\n[CAM Quality] Unreliable CAMs: {n_unreliable}/{len(df)} "
      f"({100*n_unreliable/len(df):.1f}%) → fallback to prob-only scoring")

print("\nDistribution:")
print(df["freshness_level"].value_counts())