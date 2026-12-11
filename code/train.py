"""Train Stage 1 (TB vs Non-TB) or Stage 2 (DR vs DS).

Examples:
  python train.py --task stage1 --data ../data/stage1 --external ../data/stage1_external
  python train.py --task stage2 --data ../data/stage2 --arch densenet121 --epochs 30
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import load_table, CXRDataset, build_model, get_device, TASK_CLASSES


def to_cpu(o):
    if torch.is_tensor(o):
        return o.detach().cpu()
    if isinstance(o, dict):
        return {k: to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(to_cpu(v) for v in o)
    return o


def patient_split(df, test_frac, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    a, b = next(gss.split(df, df.label, groups=df.patient_id))
    return df.iloc[a], df.iloc[b]


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); ps, ys = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(dev)), 1)[:, 1].cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def metrics(y, p, thr=0.5, n_boot=1000, seed=0):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = dict(auc=roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
               accuracy=accuracy_score(y, pred), f1=f1_score(y, pred, zero_division=0),
               sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
               confusion=[[int(tn), int(fp)], [int(fn), int(tp)]], n=int(len(y)))
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1:
            aucs.append(roc_auc_score(y[i], p[i]))
    if aucs:
        out["auc_95ci"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASK_CLASSES), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--external", help="optional external test folder (never trained on)")
    ap.add_argument("--arch", default="densenet121", choices=["densenet121", "resnet50", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"],
                    help="dml = AMD/Intel GPU on Windows via torch-directml")
    ap.add_argument("--aug", default="basic", choices=["basic", "strong"],
                    help="strong = more rotation/contrast/blur + random erasing (anti-shortcut)")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="label smoothing, e.g. 0.1 (less over-confident probabilities)")
    ap.add_argument("--crop", type=float, default=0.0,
                    help="cut this fraction from each image border, e.g. 0.08 (drops edge text markers)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/last.pt after a power cut (use the SAME command + --resume)")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = get_device(a.device)
    out_dir = os.path.join(a.out, f"{a.task}_{a.arch}"); os.makedirs(out_dir, exist_ok=True)

    df = load_table(a.data, a.task)
    trval, test = patient_split(df, 0.15, a.seed)
    train, val = patient_split(trval, 0.15, a.seed)
    print(f"device={dev} | train {len(train)} val {len(val)} test {len(test)} | "
          f"class counts {df.label.value_counts().to_dict()}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(os.path.join(out_dir, f"split_{name}.csv"), index=False)

    print(f"settings: arch={a.arch} aug={a.aug} label_smoothing={a.smooth} border_crop={a.crop}")
    mk = lambda d, tr: DataLoader(CXRDataset(d, tr, a.size, a.aug, a.crop), batch_size=a.bs, shuffle=tr,
                                  num_workers=a.workers, pin_memory=dev.type == "cuda")
    tl, vl, sl = mk(train, True), mk(val, False), mk(test, False)

    model, _ = build_model(a.arch); model.to(dev)
    counts = np.bincount(train.label, minlength=2)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=a.smooth)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4,
                            foreach=False if dev.type != "cuda" else None)  # DirectML-safe
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    best, patience, bad, start = -1.0, 6, 0, 0
    ckpt = os.path.join(out_dir, "best.pt")
    last = os.path.join(out_dir, "last.pt")        # save point, rewritten every epoch
    hist = os.path.join(out_dir, "history.csv")    # epoch,train_loss,val_auc (for project plots)
    if a.resume and os.path.exists(last):
        r = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(r["state"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
        start, best, bad = r["epoch"], r["best"], r["bad"]
        print(f"RESUMED: continuing after epoch {start} (best val_auc so far {best:.4f})")
    elif a.resume and os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state"])
        print("RESUMED (partial): no last.pt, starting from best.pt weights; epoch count restarts")
    elif a.resume:
        print("nothing to resume in", out_dir, "- starting fresh")
    if start == 0 and not os.path.exists(hist):
        open(hist, "w").write("epoch,train_loss,val_auc\n")

    for ep in range(start, a.epochs):
        model.train(); tot = 0
        for x, y in tqdm(tl, desc=f"epoch {ep+1}/{a.epochs}", leave=False):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        yv, pv = predict(model, vl, dev)
        vauc = roc_auc_score(yv, pv) if len(set(yv)) > 1 else 0
        vauc = float(vauc)
        print(f"epoch {ep+1}: train_loss {tot/len(train):.4f} val_auc {vauc:.4f}")
        open(hist, "a").write(f"{ep+1},{tot/len(train):.5f},{vauc:.5f}\n")
        state = to_cpu(model.state_dict())
        if vauc > best:
            best, bad = vauc, 0
            torch.save({"arch": a.arch, "task": a.task, "size": a.size, "crop": a.crop, "state": state}, ckpt)
        else:
            bad += 1
        # save point: written to a temp file first so a power cut mid-save can't corrupt it
        torch.save({"state": state, "opt": to_cpu(opt.state_dict()), "sched": sched.state_dict(),
                    "epoch": ep + 1, "best": best, "bad": bad}, last + ".tmp")
        os.replace(last + ".tmp", last)
        if bad >= patience:
            print("early stop"); break

    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state"])
    # choose threshold on validation set (Youden's J), then apply to test sets
    yv, pv = predict(model, vl, dev)
    from sklearn.metrics import roc_curve
    fpr, tpr, th = roc_curve(yv, pv); thr = float(th[np.argmax(tpr - fpr)]) if len(th) else 0.5
    thr = min(max(thr, 0.0), 1.0)
    res = {"threshold": thr, "val": metrics(yv, pv, thr), "test": metrics(*predict(model, sl, dev), thr)}
    if a.external:
        ext = load_table(a.external, a.task)
        res["external"] = metrics(*predict(model, mk(ext, False), dev), thr)
    json.dump(res, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
