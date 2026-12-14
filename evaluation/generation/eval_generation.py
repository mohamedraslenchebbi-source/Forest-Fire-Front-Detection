import os
import cv2
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from tqdm import tqdm

DIR_REAL = os.getenv("FIRE_EVAL_REAL", "data/real_images")
DIR_GENERATED = os.getenv("FIRE_EVAL_GENERATED", "data/generated/04_img2img")

real_images = sorted(Path(DIR_REAL).glob("*.jpg"))[:50]  # 50 premières images

ssim_scores = []
psnr_scores = []

for img_path in tqdm(real_images):
    img_real = cv2.imread(str(img_path))
    img_real = cv2.resize(img_real, (512, 512))
    img_real = cv2.cvtColor(img_real, cv2.COLOR_BGR2RGB)

    # Chercher l'image générée correspondante
    idx = list(real_images).index(img_path)
    gen_name = f"i2i_fire_{idx:04d}_v00.jpg"
    gen_path = Path(DIR_GENERATED) / gen_name

    if gen_path.exists():
        img_gen = cv2.imread(str(gen_path))
        img_gen = cv2.resize(img_gen, (512, 512))
        img_gen = cv2.cvtColor(img_gen, cv2.COLOR_BGR2RGB)

        s = ssim(img_real, img_gen, channel_axis=2, data_range=255)
        p = psnr(img_real, img_gen, data_range=255)

        ssim_scores.append(s)
        psnr_scores.append(p)

print(f"SSIM moyen : {np.mean(ssim_scores):.4f}")
print(f"PSNR moyen : {np.mean(psnr_scores):.2f} dB")
print("DONE !")
