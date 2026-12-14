import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import json
import os

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = os.getenv("FIRE_SEGMENTATION_DATASET", "data/mask_dataset")
MODEL_PATH = os.getenv("FIRE_UNET_MODEL", "outputs/unet/unet_batch2_epoch50.pth")
OUTPUT_JSON = os.getenv("FIRE_UNET_METRICS", "outputs/unet/metrics.json")

SIZE = 512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")
print(f"Modèle : {MODEL_PATH}")

# ============================================================
# ARCHITECTURE UNET
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4  = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3  = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.out  = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.out(d1))

# ============================================================
# DATASET
# ============================================================

class FireDataset(Dataset):
    def __init__(self, image_paths, mask_paths):
        self.image_paths = image_paths
        self.mask_paths  = mask_paths
        self.img_tf = transforms.Compose([
            transforms.Resize((SIZE, SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        self.mask_tf = transforms.Compose([
            transforms.Resize((SIZE, SIZE)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, i):
        img  = Image.open(self.image_paths[i]).convert("RGB")
        mask = Image.open(self.mask_paths[i]).convert("L")
        img  = self.img_tf(img)
        mask = self.mask_tf(mask)
        mask = (mask > 0.5).float()
        return img, mask

# ============================================================
# CHARGER LES DONNÉES
# ============================================================

image_dir = Path(DATASET_DIR) / "images"
mask_dir  = Path(DATASET_DIR) / "masques"

image_paths = sorted(image_dir.glob("*.jpg"))
mask_paths  = []

for img_p in list(image_paths):
    mask_p = mask_dir / f"{img_p.stem}_masque.png"
    if mask_p.exists():
        mask_paths.append(mask_p)
    else:
        image_paths.remove(img_p)

print(f"Paires image/masque trouvées : {len(image_paths)}")

# Split validation (20%)
n_val   = max(1, int(len(image_paths) * 0.2))
n_train = len(image_paths) - n_val

val_imgs  = image_paths[n_train:]
val_masks = mask_paths[n_train:]

print(f"Set de validation : {n_val} images")

val_ds     = FireDataset(val_imgs, val_masks)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

# ============================================================
# CHARGER LE MODÈLE
# ============================================================

model = UNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("✅ Modèle UNet chargé")
print()

# ============================================================
# MÉTRIQUES
# ============================================================

def compute_metrics(pred, target, threshold=0.5):
    pred_bin = (pred > threshold).float()
    
    tp = (pred_bin * target).sum().item()
    fp = (pred_bin * (1 - target)).sum().item()
    fn = ((1 - pred_bin) * target).sum().item()
    tn = ((1 - pred_bin) * (1 - target)).sum().item()
    
    iou       = tp / (tp + fp + fn + 1e-8)
    dice      = 2 * tp / (2 * tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    accuracy  = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    
    return {
        "iou"       : iou,
        "dice"      : dice,
        "precision" : precision,
        "recall"    : recall,
        "accuracy"  : accuracy,
        "f1"        : f1,
    }

# ============================================================
# ÉVALUATION
# ============================================================

print("=" * 60)
print("Évaluation du modèle UNet")
print("=" * 60)

all_metrics = {
    "iou"       : [],
    "dice"      : [],
    "precision" : [],
    "recall"    : [],
    "accuracy"  : [],
    "f1"        : [],
}

with torch.no_grad():
    for imgs, masks in tqdm(val_loader, desc="Évaluation"):
        imgs  = imgs.to(device)
        masks = masks.to(device)

        preds = model(imgs)
        m = compute_metrics(preds, masks)

        for k in all_metrics:
            all_metrics[k].append(m[k])

# Calcul des moyennes
results = {}
print()
print("=" * 60)
print("RÉSULTATS FINAUX")
print("=" * 60)

for k, values in all_metrics.items():
    mean_val = np.mean(values)
    std_val  = np.std(values)
    results[k] = {
        "mean" : round(mean_val, 4),
        "std"  : round(std_val, 4),
    }
    print(f"{k.capitalize():12} : {mean_val:.4f} ± {std_val:.4f}")

print("=" * 60)

# Sauvegarde JSON
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Métriques sauvegardées : {OUTPUT_JSON}")
print("DONE !")
