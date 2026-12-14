import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import SegformerForSemanticSegmentation, SegformerConfig
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import os

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = os.getenv("FIRE_SEGMENTATION_DATASET", "data/mask_dataset")
SORTIE_DIR = os.getenv("FIRE_SEGFORMER_OUTPUT", "outputs/segformer")

CONFIG = {
    "image_size"  : 512,
    "batch_size"  : 4,
    "epochs"      : 50,
    "lr"          : 6e-5,
    "val_split"   : 0.2,
    "model_name"  : "nvidia/mit-b2",  # backbone SegFormer-B2
}

Path(SORTIE_DIR).mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

SIZE = CONFIG["image_size"]

# ============================================================
# DATASET
# ============================================================

class FireDataset(Dataset):
    def __init__(self, image_paths, mask_paths, augment=False):
        self.image_paths = image_paths
        self.mask_paths  = mask_paths
        self.augment     = augment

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

        if self.augment and torch.rand(1) > 0.5:
            img  = transforms.functional.hflip(img)
            mask = transforms.functional.hflip(mask)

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

n_val   = max(1, int(len(image_paths) * CONFIG["val_split"]))
n_train = len(image_paths) - n_val

train_imgs  = list(image_paths)[:n_train]
train_masks = mask_paths[:n_train]
val_imgs    = list(image_paths)[n_train:]
val_masks   = mask_paths[n_train:]

print(f"Train : {n_train} | Validation : {n_val}")

train_ds = FireDataset(train_imgs, train_masks, augment=True)
val_ds   = FireDataset(val_imgs,   val_masks,   augment=False)

train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False)

# ============================================================
# MODÈLE SEGFORMER
# ============================================================

print(f"Chargement SegFormer ({CONFIG['model_name']})...")

# Configuration pour segmentation binaire (2 classes : fond + feu)
model = SegformerForSemanticSegmentation.from_pretrained(
    CONFIG["model_name"],
    num_labels=2,
    ignore_mismatched_sizes=True,
)
model = model.to(device)
print("✅ SegFormer chargé")

# ============================================================
# LOSS ET MÉTRIQUES
# ============================================================

def dice_loss(pred, target, smooth=1):
    pred   = pred.reshape(-1)
    target = target.reshape(-1)
    inter  = (pred * target).sum()
    return 1 - (2 * inter + smooth) / (pred.sum() + target.sum() + smooth)

def combined_loss(logits, target):
    # Upsampling des logits vers la taille cible
    upsampled = F.interpolate(logits, size=target.shape[-2:],
                               mode='bilinear', align_corners=False)
    # Proba classe feu (index 1)
    pred = torch.softmax(upsampled, dim=1)[:, 1:2, :, :]
    bce  = F.binary_cross_entropy(pred, target)
    dice = dice_loss(pred, target)
    return bce + dice

def iou_score(logits, target, threshold=0.5):
    upsampled = F.interpolate(logits, size=target.shape[-2:],
                               mode='bilinear', align_corners=False)
    pred   = (torch.softmax(upsampled, dim=1)[:, 1:2, :, :] > threshold).float()
    inter  = (pred * target).sum()
    union  = pred.sum() + target.sum() - inter
    return (inter / (union + 1e-8)).item()

# ============================================================
# ENTRAÎNEMENT
# ============================================================

optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=5, factor=0.5
)

train_losses = []
val_losses   = []
val_ious     = []
best_iou     = 0

print("=" * 60)
print("Entraînement SegFormer")
print("=" * 60)

for epoch in range(CONFIG["epochs"]):

    # ---- TRAIN ----
    model.train()
    train_loss = 0

    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}"):
        imgs  = imgs.to(device)
        masks = masks.to(device)

        outputs = model(pixel_values=imgs)
        logits  = outputs.logits

        loss = combined_loss(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0
    val_iou  = 0

    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs  = imgs.to(device)
            masks = masks.to(device)

            outputs  = model(pixel_values=imgs)
            logits   = outputs.logits
            val_loss += combined_loss(logits, masks).item()
            val_iou  += iou_score(logits, masks)

    val_loss /= len(val_loader)
    val_iou  /= len(val_loader)
    val_losses.append(val_loss)
    val_ious.append(val_iou)

    scheduler.step(val_loss)

    print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | IoU: {val_iou:.4f}")

    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), f"{SORTIE_DIR}/segformer_best.pth")
        print(f"  ✓ Meilleur modèle sauvegardé (IoU={best_iou:.4f})")

# ============================================================
# COURBES
# ============================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses, label="Train Loss")
ax1.plot(val_losses,   label="Val Loss")
ax1.set_title("Loss"); ax1.legend(); ax1.grid(True)
ax2.plot(val_ious, label="Val IoU", color="green")
ax2.set_title("IoU Score"); ax2.legend(); ax2.grid(True)
plt.tight_layout()
plt.savefig(f"{SORTIE_DIR}/courbes_segformer.png")
plt.close()

print()
print(f"Meilleur IoU : {best_iou:.4f}")
print(f"Modèle sauvegardé : {SORTIE_DIR}/segformer_best.pth")
print("DONE — SegFormer entraîné !")

# Sauvegarde métriques
with open(f"{SORTIE_DIR}/metriques_segformer.json", "w") as f:
    json.dump({"best_iou": best_iou}, f, indent=2)
