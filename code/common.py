"""Shared helpers: data loading, preprocessing, model building."""
import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models, transforms

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
TASK_CLASSES = {
    "stage1": ["non_tb", "tb"],   # index 1 = positive class
    "stage2": ["ds", "dr"],
}


def load_table(data_dir, task):
    """Return DataFrame(path, label, patient_id).

    Uses data_dir/labels.csv if present (columns: path,label[,patient_id]),
    otherwise reads class sub-folders named as in TASK_CLASSES.
    """
    classes = TASK_CLASSES[task]
    csv = os.path.join(data_dir, "labels.csv")
    if os.path.exists(csv):
        df = pd.read_csv(csv)
        df["path"] = df["path"].apply(lambda p: p if os.path.isabs(p) else os.path.join(data_dir, p))
        df["label"] = df["label"].map(lambda v: classes.index(v) if isinstance(v, str) else int(v))
    else:
        rows = []
        for idx, c in enumerate(classes):
            folder = os.path.join(data_dir, c)
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"Missing folder {folder}")
            for root, _, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith(IMG_EXT):
                        rows.append((os.path.join(root, f), idx))
        df = pd.DataFrame(rows, columns=["path", "label"])
    if "patient_id" not in df.columns:
        df["patient_id"] = df["path"]  # no patient info -> each image is its own patient
    return df.reset_index(drop=True)


def read_cxr(path, size=224, clahe=True, crop=0.0):
    """crop = fraction cut from EACH border (e.g. 0.08) to drop text markers / film edges."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return prep_cxr(img, size, clahe, crop)


def prep_cxr(img, size=224, clahe=True, crop=0.0):
    """Same as read_cxr but for a grayscale array already in memory (used by the web app)."""
    if crop > 0:
        h, w = img.shape
        dy, dx = int(h * crop), int(w * crop)
        img = img[dy:h - dy, dx:w - dx]
    if clahe:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.stack([img] * 3, axis=-1)  # HxWx3 uint8


NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def get_transforms(train, aug="basic"):
    if not train:
        return transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(), NORM])
    if aug == "basic":
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(), NORM])
    # "strong": mimic other hospitals/machines (tilted films, different exposure, blur)
    # and hide random patches so the model can't rely on one small spot such as a text marker
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomAffine(degrees=15, translate=(0.10, 0.10), scale=(0.85, 1.15), shear=5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        transforms.ToTensor(), NORM,
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.12), value=0)])


class CXRDataset(Dataset):
    def __init__(self, df, train, size=224, aug="basic", crop=0.0):
        self.df, self.tf, self.size = df.reset_index(drop=True), get_transforms(train, aug), size
        self.crop = crop

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(read_cxr(r.path, self.size, crop=self.crop)), int(r.label)


def get_device(name="auto"):
    """auto -> NVIDIA CUDA, else AMD/Intel via DirectML (torch-directml), else CPU."""
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if name in ("auto", "dml"):
        try:
            import torch_directml
            return torch_directml.device()
        except ImportError:
            if name == "dml":
                raise
    return torch.device("cpu")


def build_model(arch="densenet121", num_classes=2, pretrained=True):
    w = "DEFAULT" if pretrained else None
    if arch == "densenet121":
        m = models.densenet121(weights=w)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        target = m.features.denseblock4
    elif arch == "resnet50":
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        target = m.layer4
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        target = m.features[-1]
    else:
        raise ValueError(arch)
    return m, target


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, cls):
        self.model.zero_grad()
        out = self.model(x)
        out[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
