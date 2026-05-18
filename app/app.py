import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import json, base64, io

# CONFIG 
st.set_page_config(page_title="Beef Freshness Detector", layout="centered")
st.markdown("""
<style>
.main-title { font-size:32px; font-weight:700; text-align:center; margin-bottom:10px; }
.subtitle   { text-align:center; color:gray; margin-bottom:30px; }
.card       { padding:20px; border-radius:16px; background-color:#f9f9f9;
              box-shadow:0 4px 12px rgba(0,0,0,0.05); margin-bottom:20px; }
.result-good { color:#16a34a; font-weight:600; }
.result-bad  { color:#dc2626; font-weight:600; }
.center      { text-align:center; }
button[kind="primary"] { width:100%; height:50px; border-radius:12px; font-size:16px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🥩 Beef Freshness Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI giúp bạn kiểm tra độ tươi của thịt bò</div>', unsafe_allow_html=True)

_HERE = Path(__file__).resolve().parent
if (_HERE / "src").exists():
    PROJECT_ROOT = _HERE            # app.py cùng cấp với src/
elif (_HERE.parent / "src").exists():
    PROJECT_ROOT = _HERE.parent     # app.py nằm trong app/, src/ ở thư mục cha
else:
    PROJECT_ROOT = _HERE            # fallback

SRC_DIR = PROJECT_ROOT / "src"

def get_latest_model_path():
    runs_dir = PROJECT_ROOT / "output" / "runs"
    if not runs_dir.exists():
        return None
    train_folders = sorted(
        [d for d in runs_dir.iterdir()
         if d.is_dir() and "train_mobilenet_v2" in d.name],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )
    for folder in train_folders:
        model_path = folder / "checkpoints" / "best.pt"
        if model_path.exists():
            return model_path
    return None

_FIXED_MODEL = PROJECT_ROOT / "output" / "runs" \
               / "train_mobilenet_v2_20260506_105252" \
               / "checkpoints" / "best.pt"

MODEL_PATH = _FIXED_MODEL if _FIXED_MODEL.exists() else get_latest_model_path()

if MODEL_PATH is None or not MODEL_PATH.exists():
    st.error(f"Không tìm thấy model trong: {PROJECT_ROOT / 'output' / 'runs'}")
    st.stop()

# LOAD MODEL
@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

    class_names = ["fresh", "rotten"]
    model_name  = "mobilenet_v2"

    if isinstance(checkpoint, dict):
        class_names = checkpoint.get("class_names", class_names)
        config = checkpoint.get("config", {})
        if isinstance(config, dict):
            model_name = config.get("model_name", model_name)

    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("models_module", SRC_DIR / "3_train_models.py")
    if _spec is not None and _spec.loader is not None:
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        model = _mod.build_model(model_name, num_classes=len(class_names))
    else:
        from torchvision import models as _tvm
        if model_name == "efficientnet_b0":
            model = _tvm.efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
        elif model_name == "resnet50":
            model = _tvm.resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(class_names))
        else:
            model = _tvm.mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))

    if isinstance(checkpoint, dict):
        key = "model_state_dict" if "model_state_dict" in checkpoint else "state_dict"
        if key in checkpoint:
            model.load_state_dict(checkpoint[key])
        else:
            model.load_state_dict(checkpoint)
    else:
        model = checkpoint

    model.eval()
    return model, class_names, model_name

model, class_names, MODEL_NAME = load_model()

# PREPROCESS
from torchvision import transforms
def preprocess(image):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return tf(image).unsqueeze(0)

# SEGMENT MEAT
def segment_meat(image):
    img = (image * 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    r, g, b = img[:,:,0], img[:,:,1], img[:,:,2]

    white_mask = (
        (r > 180) & (g > 180) & (b > 180) &
        (np.abs(r.astype(int) - g.astype(int)) < 25) &
        (np.abs(r.astype(int) - b.astype(int)) < 25)
    ).astype(np.uint8) * 255

    blue_bg_mask = cv2.inRange(hsv, np.array([90,20,80]),  np.array([145,180,255]))
    mask_red     = cv2.inRange(hsv, np.array([0,50,40]),   np.array([20,255,255])) + \
                   cv2.inRange(hsv, np.array([155,50,40]), np.array([180,255,255]))
    mask_dark    = cv2.inRange(hsv, np.array([0,20,20]),   np.array([30,255,120]))
    mask_dark2   = cv2.inRange(hsv, np.array([0,60,40]),   np.array([25,255,180]))

    mask = cv2.add(mask_red, cv2.add(mask_dark, mask_dark2))
    mask[white_mask   == 255] = 0
    mask[blue_bg_mask == 255] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((3,3), np.uint8))
    mask = cv2.medianBlur(mask, 5)
    return mask

def keep_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 800]
    if not contours:
        return mask
    largest  = max(contours, key=cv2.contourArea)
    new_mask = np.zeros_like(mask)
    cv2.drawContours(new_mask, [largest], -1, 255, -1)
    return new_mask

def cam_quality_check(cam, mask):
    mask_bin = (mask > 0).astype(np.float32)
    return float((cam * mask_bin).sum() / (cam.sum() + 1e-8))

def extract_features(image, cam, mask):
    roi    = image.copy(); roi[mask == 0] = 0
    pixels = roi.reshape(-1, 3)
    pixels = pixels[np.any(pixels > 0, axis=1)]
    if len(pixels) == 0:
        return 0, 0, 0
    r, g, b  = np.mean(pixels, axis=0)
    redness  = r / (r + g + b + 1e-8)
    gray     = cv2.cvtColor((roi * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray     = gray[gray > 0]
    brightness    = np.mean(gray) / 255.0 if len(gray) > 0 else 0
    texture_score = 1 / (1 + np.var(gray) / 1000.0) if len(gray) > 0 else 0
    return redness, brightness, texture_score

# GRADCAM
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model; self.gradients = None; self.activations = None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o): self.activations = o
    def _bwd(self, m, gi, go): self.gradients = go[0]

    def generate(self, input_tensor, class_idx):
        inp = input_tensor.clone().detach().requires_grad_(True)
        self.model(inp)[0, class_idx].backward()
        grads   = self.gradients[0].detach().numpy()
        acts    = self.activations[0].detach().numpy()
        weights = np.mean(grads, axis=(1, 2))
        cam     = np.sum(weights[:, None, None] * acts, axis=0)
        cam     = np.maximum(cam, 0)
        cam     = cv2.resize(cam, (224, 224))
        cam     = cam - cam.min()
        cam     = cam / (cam.max() + 1e-8)
        return cam

# FRESHNESS
FRESHNESS_LEVELS = {
    "Fresh":         {"color": "🟢", "desc": "Thịt tươi ngon, màu đỏ tươi đặc trưng. An toàn sử dụng ngay."},
    "Acceptable":    {"color": "🟡", "desc": "Thịt ở mức chấp nhận được. Nên chế biến ngay trong ngày."},
    "Near Spoilage": {"color": "🟠", "desc": "Thịt gần hỏng. Màu sắc thay đổi rõ rệt. Cần kiểm tra kỹ trước khi dùng."},
    "Rotten":        {"color": "🔴", "desc": "Thịt đã hỏng. Không an toàn để sử dụng."},
}

def get_freshness_level(score):
    if score >= 70: return "Fresh"
    if score >= 55: return "Acceptable"
    if score >= 35: return "Near Spoilage"
    return "Rotten"

def predict(image_pil):
    input_tensor = preprocess(image_pil)
    with torch.no_grad():
        prob = torch.softmax(model(input_tensor), dim=1)[0]
    pred_idx   = torch.argmax(prob).item()
    pred_class = class_names[pred_idx]
    confidence = prob[pred_idx].item()
    fresh_idx  = class_names.index("fresh") if "fresh" in class_names else 0
    return pred_class, confidence, prob[fresh_idx].item(), input_tensor

def get_freshness_and_heatmap(image_pil, pred_class, prob_fresh, input_tensor):
    img_np = np.array(image_pil.resize((224, 224))) / 255.0
    mask   = keep_largest_contour(segment_meat(img_np))
    if mask.sum() == 0:
        mask = np.ones((224, 224), dtype=np.uint8) * 255

    target_layer = model.layer4[-1] if MODEL_NAME == "resnet50" else model.features[-1]
    cam          = GradCAM(model, target_layer).generate(input_tensor, class_names.index(pred_class))

    cam_reliable = cam_quality_check(cam, mask) >= 0.35
    redness, brightness, texture = extract_features(img_np, cam, mask)

    if cam_reliable:
        score = 0.6*prob_fresh + 0.2*redness + 0.1*brightness + 0.1*texture
    else:
        score = 0.8*prob_fresh + 0.1*redness + 0.05*brightness + 0.05*texture

    heatmap     = cv2.cvtColor(cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB) / 255.0
    overlay     = (0.6*img_np + 0.4*heatmap * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    freshness = score * 100
    return freshness, get_freshness_level(freshness), overlay

# HISTORY PERSISTENCE
HISTORY_FILE = PROJECT_ROOT / "output" / "history.json"
HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

def _img_to_b64(img) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()

def _b64_to_img(b64str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64str)))

def load_history() -> list:
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for entry in raw:
            entry["thumbnail"] = _b64_to_img(entry["thumbnail_b64"])
            entry["heatmap"]   = np.array(_b64_to_img(entry["heatmap_b64"]))
        return raw
    except Exception:
        return []

def save_history(history: list) -> None:
    try:
        serializable = []
        for entry in history[:20]:
            row = {k: v for k, v in entry.items()
                   if k not in ("thumbnail", "heatmap")}
            row["thumbnail_b64"] = (
                entry["thumbnail_b64"] if "thumbnail_b64" in entry
                else _img_to_b64(entry["thumbnail"])
            )
            row["heatmap_b64"] = (
                entry["heatmap_b64"] if "heatmap_b64" in entry
                else _img_to_b64(entry["heatmap"])
            )
            serializable.append(row)
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"Không thể lưu lịch sử: {e}")

# SESSION STATE INIT 
for _key in ("upload_result", "camera_result"):
    if _key not in st.session_state:
        st.session_state[_key] = None

# Load lịch sử từ file khi khởi động (chỉ load 1 lần)
if "history" not in st.session_state:
    st.session_state["history"] = load_history()

# HELPER: hiển thị kết quả 
def show_results(image: Image.Image, key_prefix: str = "default") -> None:
    result_key = f"{key_prefix}_result" 

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.image(image, caption="Ảnh đầu vào", use_container_width=True)

    if st.button("🔍 Phân tích ngay", key=f"{key_prefix}_analyze_btn", type="primary"):
        with st.spinner("Đang phân tích bằng AI..."):
            pred_class, confidence, prob_fresh, input_tensor = predict(image)
            freshness, level, heatmap = get_freshness_and_heatmap(
                image, pred_class, prob_fresh, input_tensor
            )
        from datetime import datetime
        entry = {
            "time":       datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
            "source":     "📤 Upload" if key_prefix == "upload" else "📷 Camera",
            "pred_class": pred_class,
            "confidence": confidence,
            "freshness":  freshness,
            "level":      level,
            "heatmap":    heatmap,
            "thumbnail":  image.resize((80, 80)),
        }
        # Lưu vào session_state tab hiện tại
        st.session_state[result_key] = entry
        st.session_state["history"].insert(0, entry)
        st.session_state["history"] = st.session_state["history"][:20]
        save_history(st.session_state["history"])

    # Hiển thị kết quả nếu đã có (dù vừa phân tích hay load lại từ session)
    result = st.session_state.get(result_key)
    if result:
        pred_class = result["pred_class"]
        confidence = result["confidence"]
        freshness  = result["freshness"]
        level      = result["level"]
        heatmap    = result["heatmap"]

        st.success("✔️ Phân tích hoàn tất")
        st.markdown("### 📊 Kết quả")

        col1, col2 = st.columns(2)
        with col1:
            if pred_class == "fresh":
                st.markdown("<div class='result-good'>🥩 FRESH</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-bad'>⚠️ ROTTEN</div>", unsafe_allow_html=True)
            st.write(f"Độ tin cậy: **{confidence:.2%}**")

        with col2:
            st.metric("Điểm tươi", f"{freshness:.1f}/100")
            lvl = FRESHNESS_LEVELS.get(level, {})
            st.markdown(f"{lvl.get('color','')} **{level}**")
            st.caption(lvl.get("desc", ""))

        st.markdown("#### 🔋 Mức độ tươi")
        st.progress(int(min(freshness, 100)))

        with st.expander("ℹ️ Bảng phân mức độ tươi"):
            st.markdown("""
                | Mức độ | Điểm | Mô tả |
                |--------|------|-------|
                | 🟢 Fresh | 70–100 | Thịt tươi ngon, màu đỏ tươi đặc trưng |
                | 🟡 Acceptable | 55–69 | Chấp nhận được, nên chế biến ngay |
                | 🟠 Near Spoilage | 35–54 | Gần hỏng, kiểm tra kỹ trước khi dùng |
                | 🔴 Rotten | 0–34 | Đã hỏng, không an toàn sử dụng |

                *Điểm tươi = 60% xác suất mô hình + 20% redness + 10% brightness + 10% texture*
                """)

        st.markdown("### 🔬 AI đang nhìn gì?")
        st.image(heatmap, use_container_width=True)
        st.caption("🔥 Vùng đỏ = AI tập trung | 🟢 Viền = vùng thịt được segment")

    st.markdown('</div>', unsafe_allow_html=True)

# UI 
tab_upload, tab_camera, tab_history = st.tabs(["📤 Upload ảnh", "📷 Camera", "🕐 Lịch sử"])

with tab_upload:
    st.markdown("### 📂 Chọn ảnh từ máy")
    uploaded_file = st.file_uploader("", type=[".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"])
    if uploaded_file is not None:
        file_id = uploaded_file.file_id
        if st.session_state.get("upload_file_id") != file_id:
            st.session_state["upload_file_id"] = file_id
            st.session_state["upload_result"]   = None
        image = Image.open(uploaded_file).convert("RGB")
        show_results(image, key_prefix="upload")

with tab_camera:
    st.markdown("### 📸 Chụp ảnh trực tiếp")
    st.info("Hướng camera vào miếng thịt, đảm bảo ánh sáng đủ và thịt chiếm phần lớn khung hình.")
    camera_photo = st.camera_input("")
    if camera_photo is not None:
        photo_id = camera_photo.file_id
        if st.session_state.get("camera_file_id") != photo_id:
            st.session_state["camera_file_id"] = photo_id
            st.session_state["camera_result"]   = None
        image = Image.open(camera_photo).convert("RGB")
        show_results(image, key_prefix="camera")

with tab_history:
    st.markdown("### 🕐 Lịch sử phân tích")

    history = st.session_state.get("history", [])

    if not history:
        st.info("Chưa có lịch sử. Hãy phân tích ảnh đầu tiên!")
    else:
        # Nút xóa lịch sử
        if st.button("🗑️ Xóa toàn bộ lịch sử", type="secondary"):
            st.session_state["history"] = []
            if HISTORY_FILE.exists():
                HISTORY_FILE.unlink()
            st.rerun()

        st.markdown(f"**{len(history)} lần phân tích gần nhất**")
        st.divider()

        for i, entry in enumerate(history):
            lvl  = FRESHNESS_LEVELS.get(entry["level"], {})
            icon = lvl.get("color", "")

            with st.container():
                col_thumb, col_info, col_heat = st.columns([1, 2, 2])

                with col_thumb:
                    st.image(entry["thumbnail"], width=80)
                    st.caption(entry["source"])

                with col_info:
                    st.markdown(f"**#{len(history)-i}** — {entry['time']}")
                    if entry["pred_class"] == "fresh":
                        st.markdown("<span class='result-good'>🥩 FRESH</span>",
                                    unsafe_allow_html=True)
                    else:
                        st.markdown("<span class='result-bad'>⚠️ ROTTEN</span>",
                                    unsafe_allow_html=True)
                    st.write(f"Tin cậy: **{entry['confidence']:.2%}**")
                    st.write(f"Điểm tươi: **{entry['freshness']:.1f}/100**")
                    st.markdown(f"{icon} **{entry['level']}**")

                with col_heat:
                    st.image(entry["heatmap"], use_container_width=True)
                    st.caption("Grad-CAM heatmap")

            st.divider()

# DEBUG
with st.expander("Debug info"):
    st.write("Project root :", PROJECT_ROOT)
    st.write("Src dir      :", SRC_DIR)
    st.write("Model path   :", MODEL_PATH)
    st.write("Model arch   :", MODEL_NAME)