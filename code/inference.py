"""One X-ray in -> lung masking -> Stage 1 probability -> Grad-CAM. Used by predict.py and app.py."""
import cv2
import numpy as np
import torch
from common import prep_cxr, get_transforms, build_model, GradCAM


def load_model(ckpt, dev):
    c = torch.load(ckpt, map_location="cpu", weights_only=True)
    m, layer = build_model(c["arch"], pretrained=False)
    m.load_state_dict(c["state"]); m.to(dev).eval()
    return m, layer, c


def classify(model, layer, gray, dev, size=224, crop=0.0, cam_thr=0.5):
    """gray: uint8 image as the model expects it (already lung-masked for v3).
    Returns P(positive class), the 224px model input, and a Grad-CAM heatmap (0..1, same size as gray)
    of the decided class: positive if p >= cam_thr. cam_thr=0.5 = argmax, as in the project figures."""
    img = prep_cxr(gray, size, crop=crop)
    x = get_transforms(False)(img).unsqueeze(0).to(dev).requires_grad_(True)
    with torch.no_grad():
        p = float(torch.softmax(model(x), 1)[0, 1].cpu())
    cam = GradCAM(model, layer)(x, int(p >= cam_thr))
    h, w = gray.shape[:2]
    if crop > 0:  # heatmap covers only the cropped centre: paste it back
        dy, dx = int(h * crop), int(w * crop)
        full = np.zeros((h, w), np.float32)
        full[dy:h - dy, dx:w - dx] = cv2.resize(cam, (w - 2 * dx, h - 2 * dy))
        cam = full
    else:
        cam = cv2.resize(cam, (w, h))
    return p, img, cam


def overlay(gray, cam, alpha=0.4, lungs_only=False):
    """Colour heatmap on top of the grayscale image (BGR uint8).
    lungs_only: keep the black background of a lung-masked image black (heatmap only on the lungs)."""
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)
    if lungs_only:
        out[gray == 0] = 0
    return out
