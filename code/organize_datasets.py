"""Copy downloaded public datasets into the folder layout train.py expects.

python organize_datasets.py --tbx11k <TBX11K folder> --rahman <TB_Chest_Radiography_Database folder> \
                            --montgomery <MontgomerySet folder> --out ../data

Layout created:
  data/stage1/tb, data/stage1/non_tb            (TBX11K + Rahman)
  data/stage1_external/tb, .../non_tb           (Montgomery, test only)
Any argument can be left out. Files are copied, originals are untouched.
"""
import argparse, os, shutil
from common import IMG_EXT


def imgs(folder):
    if not os.path.isdir(folder):
        print(f"  ! not found: {folder}"); return []
    return [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs if f.lower().endswith(IMG_EXT)]


def copy(files, dest, prefix):
    os.makedirs(dest, exist_ok=True)
    for p in files:
        shutil.copy2(p, os.path.join(dest, f"{prefix}_{os.path.basename(p)}"))
    print(f"  {len(files):5d} -> {dest}")


def find_dir(root, *names):
    """Find the first sub-folder (case-insensitive) whose name is in names."""
    names = {n.lower() for n in names}
    for r, ds, _ in os.walk(root):
        for d in ds:
            if d.lower() in names:
                return os.path.join(r, d)
    return os.path.join(root, list(names)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tbx11k"); ap.add_argument("--rahman"); ap.add_argument("--montgomery")
    ap.add_argument("--out", default="../data")
    a = ap.parse_args()
    s1, ext = os.path.join(a.out, "stage1"), os.path.join(a.out, "stage1_external")

    if a.tbx11k:  # TBX11K/imgs/{health,sick,tb}
        print("TBX11K")
        copy(imgs(find_dir(a.tbx11k, "tb")), os.path.join(s1, "tb"), "tbx")
        copy(imgs(find_dir(a.tbx11k, "health")), os.path.join(s1, "non_tb"), "tbx_health")
        copy(imgs(find_dir(a.tbx11k, "sick")), os.path.join(s1, "non_tb"), "tbx_sick")
    if a.rahman:  # TB_Chest_Radiography_Database/{Tuberculosis,Normal}
        print("Rahman TB database")
        copy(imgs(find_dir(a.rahman, "tuberculosis")), os.path.join(s1, "tb"), "rah")
        copy(imgs(find_dir(a.rahman, "normal")), os.path.join(s1, "non_tb"), "rah")
    if a.montgomery:  # CXR_png/MCUCXR_xxxx_0.png (normal) / _1.png (TB)
        print("Montgomery (external test)")
        files = imgs(a.montgomery)
        copy([f for f in files if os.path.splitext(f)[0].endswith("_1")], os.path.join(ext, "tb"), "mc")
        copy([f for f in files if os.path.splitext(f)[0].endswith("_0")], os.path.join(ext, "non_tb"), "mc")
    print("done. Next: python prepare_data.py --train ../data/stage1 --external ../data/stage1_external")


if __name__ == "__main__":
    main()
