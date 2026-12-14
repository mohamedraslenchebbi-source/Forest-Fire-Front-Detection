import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil

# ============================================================
# CONFIG
# ============================================================
INPUT_DIR  = os.getenv("FIRE_FILTER_INPUT", "data/generated/04_img2img")
OUTPUT_DIR = os.getenv("FIRE_FILTER_OUTPUT", "data/filtered")
SEUIL_FEU_CIEL = 0.10  # max 10% de feu dans le tiers supérieur

# ============================================================
# CRÉATION DOSSIERS
# ============================================================
Path(f"{OUTPUT_DIR}/images").mkdir(parents=True, exist_ok=True)
Path(f"{OUTPUT_DIR}/masques").mkdir(parents=True, exist_ok=True)

# ============================================================
# FONCTION FILTRAGE
# ============================================================
def has_fire_in_sky(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return True  # rejeter si image invalide

    height = img.shape[0]
    top_third = img[:height//3, :]  # tiers supérieur

    hsv_top = cv2.cvtColor(top_third, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv_top, (0,  120, 120), (10,  255, 255))
    mask2 = cv2.inRange(hsv_top, (170, 120, 120), (180, 255, 255))
    mask3 = cv2.inRange(hsv_top, (10,  100, 150), (35,  255, 255))
    fire_mask = mask1 | mask2 | mask3

    fire_ratio = fire_mask.sum() / (fire_mask.size * 255)

    return fire_ratio > SEUIL_FEU_CIEL

# ============================================================
# FILTRAGE
# ============================================================
image_dir = Path(INPUT_DIR) / "images"
mask_dir  = Path(INPUT_DIR) / "masques"

images = sorted(image_dir.glob("*.jpg"))

acceptees = 0
rejetees  = 0

for img_path in tqdm(images, desc="Filtrage"):
    mask_path = mask_dir / f"{img_path.stem}_masque.png"

    if not mask_path.exists():
        continue

    if has_fire_in_sky(img_path):
        rejetees += 1
    else:
        # Copier image + masque
        shutil.copy(img_path, f"{OUTPUT_DIR}/images/{img_path.name}")
        shutil.copy(mask_path, f"{OUTPUT_DIR}/masques/{mask_path.name}")
        acceptees += 1

print(f"\n✅ Images acceptées : {acceptees}")
print(f"❌ Images rejetées  : {rejetees}")
print(f"Taux de rétention  : {acceptees/(acceptees+rejetees)*100:.1f}%")
print(f"Dataset filtré     : {OUTPUT_DIR}")
print("DONE !")
