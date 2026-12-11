# TB Chest X-ray Screening: Cross-Dataset Reliability (Stage 1)

Undergraduate thesis project, Dept. of Computer Science and Engineering, East Delta University.
**Team:** Kalpita Chakraborty, Shahria Khanom Nowrin, Pranta Dey · **Supervisor:** Antu Chowdhury

The project takes a chest X-ray (CXR) and does three things:

1. Finds the lungs with a pretrained segmentation model and removes everything else, such as text markers, film borders and the abdomen.
2. Gives a **TB vs Non-TB** score with DenseNet121.
3. Shows a **Grad-CAM** heatmap of where the model looked, and produces a printable report.

The research question is whether a model that scores almost perfectly on its own data still works on X-rays from a **different hospital**, and what lung segmentation changes.

> ⚠️ Research prototype only. This is not a medical device, it has not been clinically validated and it does not give a diagnosis.

---

## Run the demo (Windows, 3 steps)

**You need:** Windows 10/11, internet for the first setup, and about 3 GB of free disk space.

1. **Install Python 3.12** from <https://www.python.org/downloads/>.
   On the first install screen, tick **"Add python.exe to PATH"**.
2. **Get the project:** on this GitHub page, click **Code → Download ZIP** and extract it.
   If you use git, run `git clone <this repo URL>` instead.
3. In the project folder, double-click:
   - **`SETUP_LAPTOP.bat`**: run this **once**. It takes about 10–15 minutes. It installs PyTorch (CPU) and the packages, and downloads the lung segmentation weights (about 260 MB).
   - **`START_DEMO.bat`**: starts the demo. The browser opens at `http://127.0.0.1:5000` by itself.
     **Keep the black window open** while you use the demo. Close it to stop.

In the browser, either upload a chest X-ray (PNG/JPG) or click one of the **sample images**. The report shows:

- the TB score and the decision threshold;
- the lung region that was analysed;
- the Grad-CAM heatmap.

Use **Print / Save as PDF** to save the report.
Everything runs on the local computer only. Uploaded images are not saved.

**Progress report:** open **`report.html`** in a browser. It covers the full write-up, figures and results.

---

## Results (Stage 1)

Training and internal test data: TBX11K + Tuberculosis Chest X-ray Database (Rahman et al.), 12,597 images, patient-level split 72:13:15.
External test: **Montgomery County** (58 TB, 80 normal). It was never used for training or model selection.

| Version | What changed | Internal AUC | External AUC (95% CI) | Ext. sensitivity | Ext. specificity |
|---|---|---|---|---|---|
| v1 baseline | whole CXR, basic augmentation | 0.9998 | 0.770 (0.685–0.846) | 25.9% | 96.3% |
| v2 | + strong augmentation, label smoothing, 8% border crop | 0.9995 | 0.733 (0.637–0.817) | 62.1% | 82.5% |
| **v3 (proposed)** | v2 settings, **lung-masked input** | 0.998 | **0.804 (0.722–0.875)** | 56.9% | 83.8% |

- **Paired DeLong test (external set):** v3 vs v2 gives ΔAUC +0.071, **p = 0.047**. This is the effect of lung masking alone. v3 vs v1 gives +0.034, p = 0.43, which is not significant.
- **Grad-CAM:** v1 sometimes looked at the "PA ERECT" text marker or at the abdomen. v3's attention stays inside the lungs.
- **Thresholds:** a threshold tuned for 90% sensitivity on validation gives only 46.6% sensitivity on Montgomery. Thresholds must be re-calibrated at each new hospital.
- **Limitations:**
  - v3 still misses about 4 in 10 TB cases on unfamiliar X-rays.
  - There is only one external dataset.
  - Each version was trained once, with seed 42.

---

## What is in this repository

| Folder / file | Contents |
|---|---|
| `code/app.py`, `code/templates/` | Local web demo (Flask) |
| `code/lungseg.py`, `code/inference.py`, `code/predict.py` | Lung masking, model loading, Grad-CAM, command-line prediction |
| `code/organize_datasets.py`, `code/prepare_data.py`, `code/make_lung_masked.py` | Dataset layout, duplicate (leakage) check against the external set, lung-masked copies |
| `code/train.py` | Training (DenseNet121, class-weighted loss, early stopping on validation AUC) |
| `code/compare_models.py`, `code/make_figures.py` | DeLong test, bootstrap CI, ROC, training curves |
| `model/` | Trained weights: `stage1_v3_lung.pt` (used by the demo), `stage1_v1_baseline.pt`. The lung segmentation weights are downloaded here by the setup script. |
| `sample_images/` | 6 example X-rays (4 Montgomery, 2 Rahman) for the demo |
| `results*/`, `results_compare/`, `gradcam*/`, `figures/` | Metrics, per-image external predictions, ROC and Grad-CAM figures |
| `report.html` | Progress report |

**Not included:** the datasets themselves. They are large and have their own licences. Download them from the original sources below.

---

## Reproduce the training (optional)

The project was trained on an AMD RX 6700 XT GPU with `torch-directml`. Use `--device cuda` for NVIDIA or `--device cpu`.

```bat
cd code
python organize_datasets.py --tbx11k <TBX11K folder> --rahman <TB_Chest_Radiography_Database folder> --montgomery <MontgomerySet folder> --out ..\data
python prepare_data.py --train ..\data\stage1 --external ..\data\stage1_external
python make_lung_masked.py --src ..\data\stage1 --dst ..\data\stage1_lung
python make_lung_masked.py --src ..\data\stage1_external --dst ..\data\stage1_external_lung
python train.py --task stage1 --data ..\data\stage1_lung --external ..\data\stage1_external_lung --device dml --epochs 20 --bs 16 --workers 0 --aug strong --smooth 0.1 --out runs_v3_lung
```

v1 is the same `train.py` command on `..\data\stage1` with no `--aug strong` and no `--smooth`. v2 adds `--aug strong --smooth 0.1 --crop 0.08`.

---

## Datasets and credits

- **TBX11K**: Y. Liu et al., "Rethinking computer-aided tuberculosis diagnosis," CVPR 2020.
- **Tuberculosis Chest X-ray Database**: T. Rahman et al., "Reliable tuberculosis detection using chest X-ray with deep learning, segmentation and visualization," IEEE Access, 2020.
- **Montgomery County CXR set**: S. Jaeger et al., Quant. Imaging Med. Surg., 2014 (U.S. National Library of Medicine).
- **Lung segmentation**: PSPNet from TorchXRayVision (J. P. Cohen et al.), trained on ChestX-Det.
- DenseNet: G. Huang et al., CVPR 2017. Grad-CAM: R. R. Selvaraju et al., ICCV 2017. DeLong test: E. R. DeLong et al., Biometrics 1988.

**Stage 2 (drug-resistant vs drug-sensitive TB) is planned but not built.** No Stage 2 data is in this repository.
