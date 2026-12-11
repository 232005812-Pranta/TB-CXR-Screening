"""Make lung-only copies of every X-ray (removes text markers, borders, abdomen).

A pretrained lung segmentation model (torchxrayvision PSPNet, trained on ChestX-Det)
finds the left + right lung. Everything outside a slightly widened lung mask is set to
black, then the image is cropped to the lungs. Class folders and file names are kept.

python make_lung_masked.py --src ..\\data\\stage1 --dst ..\\data\\stage1_lung
python make_lung_masked.py --src ..\\data\\stage1_external --dst ..\\data\\stage1_external_lung

Safe to re-run after a power cut: images already done are skipped.
"""
import argparse, os
import cv2
import numpy as np
import torchxrayvision as xrv
from tqdm import tqdm
from common import IMG_EXT, get_device
from lungseg import lung_mask   # same function used by predict.py and app.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--min_lung", type=float, default=0.05,
                    help="if the found lung area is smaller than this fraction, keep the full image")
    a = ap.parse_args()

    dev = get_device("auto")
    model = xrv.baseline_models.chestx_det.PSPNet().to(dev).eval()
    li, ri = model.targets.index("Left Lung"), model.targets.index("Right Lung")

    jobs = []
    for root, _, files in os.walk(a.src):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                src = os.path.join(root, f)
                dst = os.path.join(a.dst, os.path.relpath(src, a.src))
                dst = os.path.splitext(dst)[0] + ".png"
                if not os.path.exists(dst):
                    jobs.append((src, dst))
    print(f"{len(jobs)} images to process (already done ones skipped)")

    fallback = []
    for src, dst in tqdm(jobs):
        gray = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        m = lung_mask(model, gray, dev, li, ri)
        if m.mean() < a.min_lung:       # segmentation failed -> keep original, log it
            out = gray; fallback.append(src)
        else:
            out = gray * m
            ys, xs = np.where(m > 0)
            out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]  # crop to lungs
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst[:-4] + ".tmp.png"
        if not cv2.imwrite(tmp, out):
            raise IOError(f"could not write {tmp}")
        os.replace(tmp, dst)

    if fallback:
        log = os.path.join(a.dst, "segmentation_failed.txt")
        with open(log, "a") as fh:
            fh.write("\n".join(fallback) + "\n")
        print(f"{len(fallback)} images had no clear lungs and were kept whole -> {log}")
    print("done")


if __name__ == "__main__":
    main()
