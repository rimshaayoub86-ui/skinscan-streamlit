import os, cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models
import segmentation_models_pytorch as smp

# ----------------------------------------------------------------------------
# Settings (training se match hone chahiye)
# ----------------------------------------------------------------------------
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']   # training wali sorted tarteeb
NAMES = {'akiec': 'Actinic Keratoses', 'bcc': 'Basal Cell Carcinoma',
         'bkl': 'Benign Keratosis', 'df': 'Dermatofibroma',
         'mel': 'Melanoma', 'nv': 'Melanocytic Nevi', 'vasc': 'Vascular Lesion'}
NAME_TO_CODE = {v: k for k, v in NAMES.items()}
RISK_CLASSES = ['akiec', 'bcc', 'mel']      # concerning classes
device = 'cuda' if torch.cuda.is_available() else 'cpu'

HERE = os.path.dirname(os.path.abspath(__file__))
SEG_PATH = os.environ.get("SEG_PATH", os.path.join(HERE, "models", "seg_model.pt"))
CLF_PATH = os.environ.get("CLF_PATH", os.path.join(HERE, "models", "best_model_b2_crop.pt"))

SIZE = 288
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ----------------------------------------------------------------------------
# Models load karna
# ----------------------------------------------------------------------------
def _load(path):
    try:
        return torch.load(path, map_location=device)
    except Exception:
        # purane tareeqe se save kiya hua poora model ho to ye chalta hai
        return torch.load(path, map_location=device, weights_only=False)

def _state(obj):
    return obj if isinstance(obj, dict) else obj.state_dict()

seg = smp.Unet('resnet34', encoder_weights=None, in_channels=3, classes=1)
seg.load_state_dict(_state(_load(SEG_PATH)))
seg.to(device).eval()

clf = models.efficientnet_b2(weights=None)
clf.classifier[1] = nn.Linear(clf.classifier[1].in_features, len(CLASSES))
clf.load_state_dict(_state(_load(CLF_PATH)))
clf.to(device).eval()
print("Models loaded on", device)

# ----------------------------------------------------------------------------
# Risk (pehle jaisa hi)
# ----------------------------------------------------------------------------
def risk_level(prob_by_code):
    """Attention level: total probability of concerning classes (mel, bcc, akiec)."""
    score = float(sum(prob_by_code[c] for c in RISK_CLASSES))
    level = 'high' if score >= 0.5 else 'moderate' if score >= 0.25 else 'low'
    return {"level": level, "score": score}

def risk_from_names(prob_by_name):
    return risk_level({NAME_TO_CODE[n]: p for n, p in prob_by_name.items()})

# ----------------------------------------------------------------------------
# Pipeline ke hisse
# ----------------------------------------------------------------------------
def to_tensor(pil_img):
    x = (np.asarray(pil_img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(device)

def find_lesion(pil_img):
    """Segmentation: normal + horizontal flip ka average."""
    x = to_tensor(pil_img)
    with torch.no_grad():
        p = (seg(x).sigmoid() + seg(x.flip(3)).sigmoid().flip(3)) / 2
    return (p > 0.5)[0, 0].cpu().numpy()

def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if n <= 2:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k

def crop_to_lesion(pil_img, mask, out_size=SIZE, margin=1.25, min_area=0.01):
    """Returns (crop, found, mask_used)."""
    mask = mask.astype(bool)
    if mask.sum() < min_area * mask.size:
        return pil_img, False, mask
    mask = largest_component(mask)
    ys, xs = np.where(mask)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = min(max(xs.max() - xs.min(), ys.max() - ys.min()) * margin, min(pil_img.size))
    side = max(side, 64)
    x0 = float(np.clip(cx - side / 2, 0, pil_img.size[0] - side))
    y0 = float(np.clip(cy - side / 2, 0, pil_img.size[1] - side))
    box = (x0, y0, x0 + side, y0 + side)
    return pil_img.crop(box).resize((out_size, out_size), Image.BICUBIC), True, mask

def classify(crop):
    """Classification: original + horizontal flip + vertical flip ka average."""
    x = to_tensor(crop)
    with torch.no_grad():
        p = (clf(x).softmax(1) + clf(x.flip(3)).softmax(1) + clf(x.flip(2)).softmax(1)) / 3
    return p[0].cpu().numpy()

def make_cam_image(crop, class_idx):
    """Grad-CAM: model ne crop ke kis hisse ko dekh kar decide kiya."""
    try:
        feats, grads = [], []

        def fwd(module, inputs, output):
            feats.append(output)
            output.register_hook(lambda g: grads.append(g))

        handle = clf.features[-1].register_forward_hook(fwd)
        try:
            x = to_tensor(crop)
            with torch.enable_grad():
                clf.zero_grad()
                out = clf(x)
                out[0, class_idx].backward()
        finally:
            handle.remove()

        w = grads[0].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * feats[0]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        base = np.asarray(crop.resize((SIZE, SIZE)))
        return (0.55 * base + 0.45 * heat).astype(np.uint8)
    except Exception as e:           # heatmap fail ho to bhi prediction chalti rahe
        print("Grad-CAM skipped:", e)
        return None

# ----------------------------------------------------------------------------
# Main function (main.py isi ko call karta hai)
# ----------------------------------------------------------------------------
def analyze(img):
    """img: RGB numpy array. Returns dict with results + overlay + cam arrays."""
    h, w = img.shape[:2]
    small = Image.fromarray(img).resize((SIZE, SIZE), Image.BICUBIC)

    mask = find_lesion(small)
    crop, found, used = crop_to_lesion(small, mask)

    probs = classify(crop)
    top = int(probs.argmax())
    by_code = {c: float(p) for c, p in zip(CLASSES, probs)}

    # mask ko asli photo ke size par le jayein taake overlay theek aaye
    mask_full = cv2.resize(used.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    overlay = img.copy()
    m = mask_full > 0
    overlay[m] = (0.5 * overlay[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    cnts, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 2)

    return {
        "prediction": NAMES[CLASSES[top]],
        "class_code": CLASSES[top],
        "confidence": float(probs[top]),
        "probabilities": {NAMES[c]: float(p) for c, p in zip(CLASSES, probs)},
        "lesion_area_percent": float(mask_full.mean() * 100),
        "risk": risk_level(by_code),
        "overlay": overlay,
        "cam": make_cam_image(crop, top),
    }
