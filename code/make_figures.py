"""Project figures from a finished run: training curve + confusion matrices.

python make_figures.py --run runs_full\\stage1_densenet121
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
a = ap.parse_args()

# 1) training curve (history.csv: epoch,train_loss,val_auc)
h = pd.read_csv(os.path.join(a.run, "history.csv"))
fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(h.epoch, h.train_loss, "o-", color="#1f77b4", label="Train loss")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Train loss", color="#1f77b4")
ax2 = ax1.twinx()
ax2.plot(h.epoch, h.val_auc, "s-", color="#d62728", label="Validation AUC")
ax2.set_ylabel("Validation AUC", color="#d62728")
ax1.set_title("Training curve"); fig.tight_layout()
fig.savefig(os.path.join(a.run, "fig_training_curve.png"), dpi=150); plt.close(fig)

# 2) confusion matrices for internal test and external set
r = json.load(open(os.path.join(a.run, "results.json")))
sets = [k for k in ("test", "external") if k in r]
fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4.2))
axes = axes if len(sets) > 1 else [axes]
for ax, k in zip(axes, sets):
    cm = r[k]["confusion"]
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
    ax.set_xticks([0, 1], ["Non-TB", "TB"]); ax.set_yticks([0, 1], ["Non-TB", "TB"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    name = "Internal test" if k == "test" else "External (Montgomery)"
    ax.set_title(f"{name}\nAUC {r[k]['auc']:.3f}, Sens {r[k]['sensitivity']:.1%}, Spec {r[k]['specificity']:.1%}")
fig.tight_layout(); fig.savefig(os.path.join(a.run, "fig_confusion.png"), dpi=150); plt.close(fig)
print("saved fig_training_curve.png and fig_confusion.png in", a.run)
