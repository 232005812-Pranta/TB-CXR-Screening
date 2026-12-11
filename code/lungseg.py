"""Lung segmentation shared by make_lung_masked.py (training data), predict.py and app.py.

Same steps used for the v3 training images, so a new X-ray is prepared exactly like them:
PSPNet (torchxrayvision, trained on ChestX-Det) -> left + right lung -> widen ~3% ->
black out everything else -> crop to the lungs.
"""
import cv2
import numpy as np
import torch
import torchxrayvision as xrv


def lung_mask(model, gray, dev, li, ri):
    x = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = xrv.datasets.normalize(x, 255)[None, None]
    with torch.no_grad():
        o = torch.sigmoid(model(torch.from_numpy(x).to(dev)))[0].cpu().numpy()
    m = ((o[li] > 0.5) | (o[ri] > 0.5)).astype(np.uint8)
    # widen ~3% so lung edges and hila (where TB often sits) are not cut off
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    return cv2.resize(m, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)


class LungMasker:
    def __init__(self, dev, weights_dir=None):
        """weights_dir: folder holding pspnet_chestxray_best_model_4.pth (default ~/.torchxrayvision)."""
        self.dev = dev
        self.model = xrv.baseline_models.chestx_det.PSPNet(cache_dir=weights_dir).to(dev).eval()
        self.li = self.model.targets.index("Left Lung")
        self.ri = self.model.targets.index("Right Lung")

    def __call__(self, gray, min_lung=0.05):
        """Return (lung-only cropped image or None if no clear lungs, lung area fraction)."""
        m = lung_mask(self.model, gray, self.dev, self.li, self.ri)
        frac = float(m.mean())
        if frac < min_lung:
            return None, frac
        ys, xs = np.where(m > 0)
        out = (gray * m)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return out, frac
