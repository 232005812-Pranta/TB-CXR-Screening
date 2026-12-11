"""Remove exact-duplicate images between training data and the external test set.

The Kaggle TB database (Rahman et al.) re-packs Shenzhen and Montgomery images, so a
Montgomery 'external' test would leak into training. Run before training:

  python prepare_data.py --train ../data/stage1 --external ../data/stage1_external
It MOVES training-side duplicates into ../data/_removed_duplicates (nothing is deleted).
Note: catches identical/resized-identical files via a small perceptual hash.
"""
import argparse, os, shutil
import cv2
import numpy as np
from common import IMG_EXT


def phash(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    d = cv2.dct(np.float32(cv2.resize(g, (32, 32))))[:8, :8]
    return (d > np.median(d)).flatten().tobytes()


def files(root):
    for r, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(IMG_EXT):
                yield os.path.join(r, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--external", required=True)
    a = ap.parse_args()
    ext = {h for h in map(phash, files(a.external)) if h}
    dest = os.path.join(os.path.dirname(os.path.abspath(a.train)), "_removed_duplicates")
    moved = 0
    for p in list(files(a.train)):
        if phash(p) in ext:
            os.makedirs(dest, exist_ok=True)
            shutil.move(p, os.path.join(dest, f"{moved}_{os.path.basename(p)}")); moved += 1
    print(f"external hashes: {len(ext)} | moved {moved} duplicates to {dest}")


if __name__ == "__main__":
    main()
