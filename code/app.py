"""Local web demo: upload a chest X-ray -> lung masking -> TB screening -> Grad-CAM -> printable report.

python app.py            (then the browser opens http://127.0.0.1:5000 by itself)

Runs only on this computer (127.0.0.1). Uploaded images and patient details are kept in memory
for the one report and never written to disk.
"""
import argparse, base64, json, os, threading, webbrowser
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, render_template, request, abort
from common import get_device, IMG_EXT
from inference import load_model, classify, overlay
from lungseg import LungMasker

HERE = os.path.dirname(os.path.abspath(__file__))


def first_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return os.path.normpath(p)
    return None


# Works in both layouts: SIR_DEMO (model/ next to code/) and the THESIS PC (runs_v3_lung/)
DEFAULT_MODEL = first_existing(os.path.join(HERE, "..", "model", "stage1_v3_lung.pt"),
                               os.path.join(HERE, "runs_v3_lung", "stage1_densenet121", "best.pt"))
DEFAULT_WEIGHTS = os.path.join(HERE, "..", "model")
if not os.path.exists(os.path.join(DEFAULT_WEIGHTS, "pspnet_chestxray_best_model_4.pth")):
    DEFAULT_WEIGHTS = None  # use torchxrayvision's own cache (~/.torchxrayvision)
DEFAULT_SAMPLES = first_existing(os.path.join(HERE, "..", "sample_images"),
                                 os.path.join(HERE, "..", "SIR_DEMO", "sample_images"))

# External (Montgomery) performance of v3 at the Youden threshold: shown on every report
EXTERNAL = dict(auc=0.804, sens=56.9, spec=83.8, n=138)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
S = {}  # loaded models and settings


def to_b64(img, max_side=640):
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    if f < 1:
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def samples():
    d = S.get("samples")
    if not d:
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def analyse(gray, patient, source):
    masked, frac = S["masker"](gray)
    if masked is None:
        return render_template("index.html", samples=samples(), patient=patient,
                               error=f"No clear lungs were found in this image (lung area {frac:.0%}). "
                                     "Please upload a frontal (PA/AP) chest X-ray that is upright and not cropped.")
    thr = S["thr"]
    p, _, cam = classify(S["model"], S["layer"], masked, S["dev"], S["size"], S["crop"], cam_thr=thr)
    band = 0.10  # scores this close to the threshold are reported as borderline
    if p >= thr + band:
        verdict = "tb"
    elif p >= thr - band:
        verdict = "borderline"
    else:
        verdict = "normal"
    now = datetime.now()
    return render_template(
        "report.html", patient=patient, source=source, verdict=verdict,
        score=p, thr=thr, band=band, ext=EXTERNAL, lung_frac=frac,
        img_orig=to_b64(gray), img_lung=to_b64(masked), img_cam=to_b64(overlay(masked, cam, lungs_only=True)),
        report_id=now.strftime("TB-%Y%m%d-%H%M%S"), when=now.strftime("%d %b %Y, %I:%M %p"))


def patient_from_form(f):
    keys = ("name", "pid", "age", "sex", "referred", "notes")
    return {k: (f.get(k) or "").strip()[:200] for k in keys}


@app.get("/")
def index():
    return render_template("index.html", samples=samples(), patient={}, error=None)


@app.post("/analyse")
def analyse_upload():
    patient = patient_from_form(request.form)
    f = request.files.get("xray")
    if not f or not f.filename:
        return render_template("index.html", samples=samples(), patient=patient,
                               error="Please choose an X-ray image first.")
    gray = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return render_template("index.html", samples=samples(), patient=patient,
                               error="This file could not be read as an image. Use PNG, JPG, BMP or TIFF "
                                     "(DICOM is not supported: export it as PNG first).")
    return analyse(gray, patient, f.filename)


@app.get("/sample/<name>")
def analyse_sample(name):
    if name not in samples():  # only files listed in the sample folder
        abort(404)
    gray = cv2.imread(os.path.join(S["samples"], name), cv2.IMREAD_GRAYSCALE)
    return analyse(gray, {"notes": "Demo sample image"}, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--weights_dir", default=DEFAULT_WEIGHTS, help="folder with the PSPNet lung weights")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no_browser", action="store_true")
    a = ap.parse_args()
    if not a.model:
        raise SystemExit("No model file found. Pass --model path\\to\\best.pt")

    print("Loading models (first start can take ~20 s)...")
    dev = get_device(a.device)
    model, layer, c = load_model(a.model, dev)
    thr = a.threshold
    if thr is None:
        thr = c.get("threshold")
    if thr is None:  # THESIS layout: threshold lives in results.json next to best.pt
        rj = os.path.join(os.path.dirname(a.model), "results.json")
        thr = json.load(open(rj))["threshold"] if os.path.exists(rj) else 0.5
    S.update(model=model, layer=layer, dev=dev, thr=float(thr), size=c.get("size", 224),
             crop=c.get("crop", 0.0), masker=LungMasker(dev, a.weights_dir), samples=a.samples)
    print(f"model {a.model} | threshold {S['thr']:.3f} | device {dev}")

    url = f"http://127.0.0.1:{a.port}"
    print(f"\n  Demo ready:  {url}\n  Close this window (or press Ctrl+C) to stop.\n")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    # one request at a time: the GPU/DirectML model is not shared between threads
    app.run(host="127.0.0.1", port=a.port, threaded=False)


if __name__ == "__main__":
    main()
