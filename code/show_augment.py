"""Project figure: one X-ray as the model sees it with basic vs strong augmentation.

python show_augment.py --image ..\\data\\stage1_external\\tb\\mc_MCUCXR_0104_1.png --crop 0.08
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from common import read_cxr, get_transforms

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--crop", type=float, default=0.08)
ap.add_argument("--out", default="fig_augmentation.png")
a = ap.parse_args()

torch.manual_seed(0)
show = lambda t: (t[0] * 0.229 + 0.485).clamp(0, 1).numpy()  # undo normalisation, 1 channel
rows = [("Original (no crop)", [read_cxr(a.image)[:, :, 0] / 255.0]),
        (f"Border crop {a.crop:.0%}", [read_cxr(a.image, crop=a.crop)[:, :, 0] / 255.0])]
img = read_cxr(a.image, crop=a.crop)
for aug in ("basic", "strong"):
    tf = get_transforms(True, aug)
    rows.append((f"{aug} augmentation", [show(tf(img)) for _ in range(4)]))

fig, axes = plt.subplots(len(rows), 4, figsize=(10, 2.7 * len(rows)))
for r, (title, ims) in enumerate(rows):
    for c in range(4):
        ax = axes[r][c]; ax.axis("off")
        if c < len(ims):
            ax.imshow(ims[c], cmap="gray", vmin=0, vmax=1)
    axes[r][0].set_title(title, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(a.out, dpi=120)
print("saved", a.out)
