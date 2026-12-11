"""Two-stage inference + Grad-CAM from the command line.

v3 (lung-masked model): give the ORIGINAL X-ray, lung masking is done here automatically.
python predict.py --image xray.png --stage1 runs_v3_lung/stage1_densenet121/best.pt --thr1 0.4592 --lung on

Old models (v1/v2) were trained on whole images: --lung off (default unless the model file says otherwise).
The web app (app.py) does the same thing with a browser interface.
"""
import argparse, json, os
import cv2
from common import get_device, TASK_CLASSES
from inference import load_model, classify, overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2")
    ap.add_argument("--thr1", type=float, default=None, help="default: 'threshold' stored in the model file, else 0.5")
    ap.add_argument("--lung", choices=["auto", "on", "off"], default="auto",
                    help="lung masking before Stage 1; auto = use what the model file says (v3 demo file: on)")
    ap.add_argument("--weights_dir", default=None, help="folder with the PSPNet lung weights")
    a = ap.parse_args()
    dev = get_device("auto")

    stem = os.path.splitext(os.path.basename(a.image))[0]  # unique output name per image
    gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"Cannot read {a.image}")

    m1, l1, c1 = load_model(a.stage1, dev)
    thr = a.thr1 if a.thr1 is not None else c1.get("threshold", 0.5)
    use_lung = a.lung == "on" or (a.lung == "auto" and c1.get("lung_mask", False))
    if use_lung:
        from lungseg import LungMasker
        gray, frac = LungMasker(dev, a.weights_dir)(gray)
        if gray is None:
            raise SystemExit(f"No clear lungs found (lung area {frac:.1%}). Is this a frontal chest X-ray?")

    p, _, cam = classify(m1, l1, gray, dev, c1.get("size", 224), c1.get("crop", 0.0))
    out_png = f"gradcam_stage1_{stem}.png"
    # imwrite fails silently (returns False) e.g. if the file is open/locked in a viewer
    if not cv2.imwrite(out_png, overlay(gray, cam)):
        raise IOError(f"Could not write {out_png} (is it open in another program?)")
    is_tb = p >= thr
    r = {"stage1": {"label": "tb" if is_tb else "non_tb", "prob_positive": p, "threshold": thr,
                    "lung_masked": bool(use_lung), "gradcam": out_png}}

    if is_tb and a.stage2:
        m2, l2, c2 = load_model(a.stage2, dev)
        p2, _, cam2 = classify(m2, l2, gray, dev, c2.get("size", 224), c2.get("crop", 0.0))
        out2 = f"gradcam_stage2_{stem}.png"
        cv2.imwrite(out2, overlay(gray, cam2))
        r["stage2"] = {"label": TASK_CLASSES["stage2"][int(p2 >= 0.5)], "prob_positive": p2, "gradcam": out2}
    print(json.dumps(r, indent=2))
    print("\nResearch prototype only - not for clinical diagnosis. DR status must be confirmed by DST/GeneXpert.")


if __name__ == "__main__":
    main()
