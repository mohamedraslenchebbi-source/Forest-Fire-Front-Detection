import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import json
import os

DATASET_DIR = os.getenv("FIRE_SEGMENTATION_DATASET", "data/mask_dataset")
MODEL_PATH = os.getenv("FIRE_DEEPLAB_MODEL", "outputs/deeplab/deeplab_best.pth")
OUTPUT_JSON = os.getenv("FIRE_DEEPLAB_METRICS", "outputs/deeplab/metrics.json")

SIZE = 512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        backbone = models.segmentation.deeplabv3_resnet50(weights=None)
        self.backbone = backbone.backbone
        self.aspp = backbone.classifier[0]
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, num_classes, 1),
        )
    def forward(self, x):
        input_shape = x.shape[-2:]
        features = self.backbone(x)
        high_level = features["out"]
        aspp_out = self.aspp(high_level)
        x = self.decoder(aspp_out)
        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=False)
        return torch.sigmoid(x)

class FireDataset(Dataset):
    def __init__(self, image_paths, mask_paths):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.img_tf = transforms.Compose([transforms.Resize((SIZE,SIZE)), transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        self.mask_tf = transforms.Compose([transforms.Resize((SIZE,SIZE)), transforms.ToTensor()])
    def __len__(self): return len(self.image_paths)
    def __getitem__(self, i):
        img = self.img_tf(Image.open(self.image_paths[i]).convert("RGB"))
        mask = self.mask_tf(Image.open(self.mask_paths[i]).convert("L"))
        return img, (mask > 0.5).float()

image_dir = Path(DATASET_DIR) / "images"
mask_dir  = Path(DATASET_DIR) / "masques"
image_paths = sorted(image_dir.glob("*.jpg"))
mask_paths = []
for img_p in list(image_paths):
    mask_p = mask_dir / f"{img_p.stem}_masque.png"
    if mask_p.exists(): mask_paths.append(mask_p)
    else: image_paths.remove(img_p)

n_val = max(1, int(len(image_paths) * 0.2))
val_imgs = image_paths[len(image_paths)-n_val:]
val_masks = mask_paths[len(mask_paths)-n_val:]
print(f"Validation : {n_val} images")

val_loader = DataLoader(FireDataset(val_imgs, val_masks), batch_size=1, shuffle=False)

model = DeepLabV3Plus().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
model.eval()
print("✅ Modèle DeepLab chargé")

def compute_metrics(pred, target, threshold=0.5):
    p = (pred > threshold).float()
    tp = (p * target).sum().item()
    fp = (p * (1-target)).sum().item()
    fn = ((1-p) * target).sum().item()
    tn = ((1-p) * (1-target)).sum().item()
    return {
        "iou"       : tp / (tp+fp+fn+1e-8),
        "dice"      : 2*tp / (2*tp+fp+fn+1e-8),
        "precision" : tp / (tp+fp+1e-8),
        "recall"    : tp / (tp+fn+1e-8),
        "accuracy"  : (tp+tn) / (tp+tn+fp+fn+1e-8),
        "f1"        : 2*tp / (2*tp+fp+fn+1e-8),
    }

all_metrics = {k: [] for k in ["iou","dice","precision","recall","accuracy","f1"]}

with torch.no_grad():
    for imgs, masks in tqdm(val_loader, desc="Évaluation DeepLab"):
        imgs = imgs.to(device); masks = masks.to(device)
        preds = model(imgs)
        m = compute_metrics(preds, masks)
        for k in all_metrics: all_metrics[k].append(m[k])

print("\n" + "="*50)
print("RÉSULTATS DEEPLAB V3+")
print("="*50)
results = {}
for k, values in all_metrics.items():
    mean_val = np.mean(values); std_val = np.std(values)
    results[k] = {"mean": round(mean_val,4), "std": round(std_val,4)}
    print(f"{k.capitalize():12} : {mean_val:.4f} ± {std_val:.4f}")

with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n✅ Métriques sauvegardées : {OUTPUT_JSON}")
print("DONE !")
