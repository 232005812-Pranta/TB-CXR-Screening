"""Final Stage 1 comparison on the external set (no training).

1. Predicts every Montgomery image with v1, v2 and v3 and saves the per-image scores.
2. DeLong test: is the AUC difference between two models real or luck? (paired: same images)
3. Screening threshold for v3: the threshold that keeps >= 90% sensitivity on VALIDATION,
   then what it gives on Montgomery.
4. ROC curves of the three versions in one figure.

python compare_models.py --device dml
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from common import load_table, CXRDataset, build_model, get_device

# name: (run folder, external folder the model expects, label for the paper)
MODELS = {
    "v1": ("runs_full/stage1_densenet121", "../data/stage1_external", "v1 baseline"),
    "v2": ("runs_v2/stage1_densenet121", "../data/stage1_external", "v2 + strong aug"),
    "v3": ("runs_v3_lung/stage1_densenet121", "../data/stage1_external_lung", "v3 + lung mask"),
}


def load(run, dev):
    c = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=True)
    m, _ = build_model(c["arch"], pretrained=False)
    m.load_state_dict(c["state"]); m.to(dev).eval()
    return m, c.get("size", 224), c.get("crop", 0.0)


@torch.no_grad()
def scores(model, df, size, crop, dev):
    dl = DataLoader(CXRDataset(df, False, size, crop=crop), batch_size=32, num_workers=0)
    return np.concatenate([torch.softmax(model(x.to(dev)), 1)[:, 1].cpu().numpy() for x, _ in dl])


# ---- DeLong test for two correlated AUCs (Sun & Xu 2014 fast version) ----
def midrank(x):
    order = np.argsort(x); xs = x[order]; n = len(x)
    r = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        r[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n); out[order] = r
    return out


def delong(y, p1, p2):
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        tx, ty, tz = midrank(p[pos]), midrank(p[neg]), midrank(np.concatenate([p[pos], p[neg]]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v10.append((tz[:m] - tx) / n)          # per-positive contribution
        v01.append(1 - (tz[m:] - ty) / m)      # per-negative contribution
    s = np.cov(np.array(v10)) / m + np.cov(np.array(v01)) / n
    diff = aucs[0] - aucs[1]
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    z = diff / se
    return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), diff=float(diff),
                diff_95ci=[float(diff - 1.96 * se), float(diff + 1.96 * se)],
                z=float(z), p_value=float(2 * norm.sf(abs(z))))


def sens_spec(y, p, thr):
    pr = p >= thr
    return float((pr & (y == 1)).sum() / (y == 1).sum()), float((~pr & (y == 0)).sum() / (y == 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--target_sens", type=float, default=0.90)
    ap.add_argument("--out", default="results_compare")
    a = ap.parse_args()
    dev = get_device(a.device)
    os.makedirs(a.out, exist_ok=True)

    table, res = None, {"models": {}, "delong": {}}
    for name, (run, ext, _) in MODELS.items():
        model, size, crop = load(run, dev)
        df = load_table(ext, "stage1")
        df["image"] = df["path"].map(lambda s: os.path.splitext(os.path.basename(s))[0])
        df[f"p_{name}"] = scores(model, df, size, crop, dev)
        part = df[["image", "label", f"p_{name}"]]
        table = part if table is None else table.merge(part, on=["image", "label"])
        thr = json.load(open(os.path.join(run, "results.json")))["threshold"]
        se, sp = sens_spec(part["label"].values, part[f"p_{name}"].values, thr)
        res["models"][name] = dict(auc=float(roc_auc_score(part["label"], part[f"p_{name}"])),
                                   threshold=thr, sensitivity=se, specificity=sp)
        print(f"{name}: external AUC {res['models'][name]['auc']:.4f}")

        if name == "v3":   # screening threshold, chosen on validation only
            val = pd.read_csv(os.path.join(run, "split_val.csv"))
            pv, yv = scores(model, val, size, crop, dev), val["label"].values
            fpr, tpr, th = roc_curve(yv, pv)
            t = float(th[np.argmax(tpr >= a.target_sens)])   # highest threshold reaching target
            vse, vsp = sens_spec(yv, pv, t)
            ese, esp = sens_spec(part["label"].values, part[f"p_{name}"].values, t)
            res["screening_v3"] = dict(target_sensitivity=a.target_sens, threshold=t,
                                       val_sensitivity=vse, val_specificity=vsp,
                                       external_sensitivity=ese, external_specificity=esp)

    assert len(table) == 138, f"expected 138 matched images, got {len(table)}"
    table.to_csv(os.path.join(a.out, "external_predictions.csv"), index=False)
    y = table["label"].values
    for x, z in (("v3", "v1"), ("v3", "v2"), ("v2", "v1")):
        res["delong"][f"{x}_vs_{z}"] = delong(y, table[f"p_{x}"].values, table[f"p_{z}"].values)

    plt.figure(figsize=(5.2, 5))
    for name, (_, _, lab) in MODELS.items():
        f, t, _ = roc_curve(y, table[f"p_{name}"])
        plt.plot(f, t, lw=2, label=f"{lab} (AUC {res['models'][name]['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    plt.xlabel("False positive rate (1 - specificity)"); plt.ylabel("True positive rate (sensitivity)")
    plt.title("External test: Montgomery (n=138)"); plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_roc_external.png"), dpi=150)

    json.dump(res, open(os.path.join(a.out, "comparison.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
    print(f"saved external_predictions.csv, comparison.json, fig_roc_external.png in {a.out}")


if __name__ == "__main__":
    main()
