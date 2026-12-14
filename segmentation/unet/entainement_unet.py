# ============================================================
# UNET — SEGMENTATION DU FRONT DE FEU
# ============================================================
# Entrée  : images + masques générés à l'étape 1
# Sortie  : modèle UNet entraîné + test sur vidéo
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = os.getenv("FIRE_SEGMENTATION_DATASET", "data/mask_dataset")
SORTIE_DIR = os.getenv("FIRE_UNET_OUTPUT", "outputs/unet")

CONFIG = {
    "image_size"  : 512,
    "batch_size"  : 16,
    "epochs"      : 100,
    "lr"          : 1e-4,
    "val_split"   : 0.2,   # 20% pour validation
}

Path(SORTIE_DIR).mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

SIZE = CONFIG["image_size"]

# ============================================================
# ARCHITECTURE UNET
# ============================================================

class DoubleConv(nn.Module):
    """Deux convolutions consécutives avec BatchNorm + ReLU"""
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

        # Encodeur (descente)
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        # Fond (bottleneck)
        self.bottleneck = DoubleConv(512, 1024)

        # Décodeur (montée)
        self.up4    = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4   = DoubleConv(1024, 512)

        self.up3    = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3   = DoubleConv(512, 256)

        self.up2    = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2   = DoubleConv(256, 128)

        self.up1    = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1   = DoubleConv(128, 64)

        # Sortie
        self.out = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        # Encodeur
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Fond
        b = self.bottleneck(self.pool(e4))

        # Décodeur avec skip connections
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return torch.sigmoid(self.out(d1))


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

        # Augmentation simple
        if self.augment and torch.rand(1) > 0.5:
            img  = transforms.functional.hflip(img)
            mask = transforms.functional.hflip(mask)

        img  = self.img_tf(img)
        mask = self.mask_tf(mask)
        mask = (mask > 0.5).float()  # binariser

        return img, mask


# ============================================================
# CHARGER LES DONNÉES
# ============================================================

image_dir = Path(DATASET_DIR) / "images"
mask_dir  = Path(DATASET_DIR) / "masques"

image_paths = sorted(image_dir.glob("*.jpg"))
mask_paths  = []

for img_p in image_paths:
    mask_p = mask_dir / f"{img_p.stem}_masque.png"
    if mask_p.exists():
        mask_paths.append(mask_p)
    else:
        image_paths.remove(img_p)

print(f"Paires image/masque trouvées : {len(image_paths)}")

# Split train / validation
n_val   = max(1, int(len(image_paths) * CONFIG["val_split"]))
n_train = len(image_paths) - n_val

train_imgs  = image_paths[:n_train]
train_masks = mask_paths[:n_train]
val_imgs    = image_paths[n_train:]
val_masks   = mask_paths[n_train:]

print(f"Train : {n_train} | Validation : {n_val}")
print()

train_ds = FireDataset(train_imgs, train_masks, augment=True)
val_ds   = FireDataset(val_imgs,   val_masks,   augment=False)

train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False)

# ============================================================
# LOSS : BCE + DICE (meilleur pour la segmentation)
# ============================================================

def dice_loss(pred, target, smooth=1):
    pred   = pred.view(-1)
    target = target.view(-1)
    inter  = (pred * target).sum()
    return 1 - (2 * inter + smooth) / (pred.sum() + target.sum() + smooth)

def combined_loss(pred, target):
    bce  = F.binary_cross_entropy(pred, target)
    dice = dice_loss(pred, target)
    return bce + dice

# ============================================================
# MÉTRIQUES
# ============================================================

def iou_score(pred, target, threshold=0.5):
    pred   = (pred > threshold).float()
    inter  = (pred * target).sum()
    union  = pred.sum() + target.sum() - inter
    return (inter / (union + 1e-8)).item()

# ============================================================
# ENTRAÎNEMENT
# ============================================================

model     = UNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=5, factor=0.5,
)

train_losses = []
val_losses   = []
val_ious     = []
best_iou     = 0

print("=" * 60)
print("Entraînement UNet")
print("=" * 60)

for epoch in range(CONFIG["epochs"]):

    # ---- TRAIN ----
    model.train()
    train_loss = 0

    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}"):
        imgs  = imgs.to(device)
        masks = masks.to(device)

        preds = model(imgs)
        loss  = combined_loss(preds, masks)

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

            preds    = model(imgs)
            val_loss += combined_loss(preds, masks).item()
            val_iou  += iou_score(preds, masks)

    val_loss /= len(val_loader)
    val_iou  /= len(val_loader)
    val_losses.append(val_loss)
    val_ious.append(val_iou)

    scheduler.step(val_loss)

    print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | IoU: {val_iou:.4f}")

    # Sauvegarder le meilleur modèle
    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), f"{SORTIE_DIR}/unet_best.pth")
        print(f"  ✓ Meilleur modèle sauvegardé (IoU={best_iou:.4f})")

# ============================================================
# COURBES D'APPRENTISSAGE
# ============================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, label="Train Loss")
ax1.plot(val_losses,   label="Val Loss")
ax1.set_title("Loss")
ax1.legend()
ax1.grid(True)

ax2.plot(val_ious, label="Val IoU", color="green")
ax2.set_title("IoU Score")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(f"{SORTIE_DIR}/courbes.png")
plt.close()

print()
print(f"Meilleur IoU : {best_iou:.4f}")
print(f"Modèle sauvegardé : {SORTIE_DIR}/unet_best.pth")

# ============================================================
# VISUALISATION SUR QUELQUES IMAGES
# ============================================================

print()
print("Génération des visualisations...")

model.load_state_dict(torch.load(f"{SORTIE_DIR}/unet_best.pth"))
model.eval()

img_tf_vis = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

n_vis = min(5, len(val_imgs))

fig, axes = plt.subplots(n_vis, 3, figsize=(12, 4 * n_vis))

for i in range(n_vis):
    img_orig = Image.open(val_imgs[i]).convert("RGB").resize((SIZE, SIZE))
    mask_gt  = Image.open(val_masks[i]).convert("L").resize((SIZE, SIZE))

    inp  = img_tf_vis(img_orig).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(inp).squeeze().cpu().numpy()

    pred_bin = (pred > 0.5).astype(np.uint8) * 255

    axes[i][0].imshow(img_orig)
    axes[i][0].set_title("Image originale")
    axes[i][0].axis("off")

    axes[i][1].imshow(mask_gt, cmap="gray")
    axes[i][1].set_title("Masque réel")
    axes[i][1].axis("off")

    axes[i][2].imshow(pred_bin, cmap="gray")
    axes[i][2].set_title("Prédiction UNet")
    axes[i][2].axis("off")

plt.tight_layout()
plt.savefig(f"{SORTIE_DIR}/predictions.png")
plt.close()

print(f"Visualisations sauvegardées : {SORTIE_DIR}/predictions.png")
print()
print("DONE — UNet entraîné ! Prochaine étape : test sur vidéo.")

