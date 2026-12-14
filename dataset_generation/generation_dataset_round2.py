# ============================================================
 
try:
    import torch
except ImportError:
    raise ImportError("PyTorch is not installed. Please install it with 'pip install torch' or visit https://pytorch.org/ to get installation instructions.")
import torch.nn.functional as F
import numpy as np
import os, shutil, json
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
import albumentations as A
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
 
 
# ============================================================
# ÉTAPE 0 — VÉRIFICATION GPU
# ============================================================
print("=" * 55)
print(" PIFE — Génération dataset fronts de feu")
print("=" * 55)
 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"✅ GPU détecté  : {gpu}")
    print(f"   VRAM         : {vram:.1f} GB")
else:
    print("⚠️  Pas de GPU CUDA détecté — le code tournera sur CPU (très lent)")
    print("   Vérifie que CUDA 11.8 est bien installé")
 
print()
 
 
# ============================================================
# ÉTAPE 1 — CONFIGURATION
# MODIFIE CES CHEMINS SELON TON PC
# ============================================================
 
# Dossier où tu as mis tes 500 images
DOSSIER_IMAGES = os.getenv("FIRE_DATASET_INPUT", "data/filtered_images")
 
# Dossier où le dataset généré sera sauvegardé
DOSSIER_SORTIE = os.getenv("FIRE_DATASET_OUTPUT", "data/generated_round2")
 
# Paramètres du modèle
CONFIG = {
    "model_id"        : "runwayml/stable-diffusion-v1-5",
    "image_size"      : 512,       # taille des images (512×512)
    "lora_rank"       : 4,         # rang LoRA (4=rapide, 8=meilleur)
    "lora_lr"         : 1e-4,      # taux d'apprentissage
    "lora_epochs"     : 5,         # nombre d'époques
    "trigger_word"    : "firefront",
    "n_img2img"       : 2,         # variations par image
    "img2img_strength": 0.3,
    "n_per_prompt"    : 8,         # images par prompt
    "inference_steps" : 30,
    "guidance_scale"  : 7.5,
    "min_fire_ratio"  : 0.03,
}
 
# Création des dossiers de travail
DIRS = {
    "original"  : Path(DOSSIER_SORTIE) / "01_original",
    "prepared"  : Path(DOSSIER_SORTIE) / "02_prepared",
    "augmented" : Path(DOSSIER_SORTIE) / "03_augmented",
    "img2img"   : Path(DOSSIER_SORTIE) / "04_img2img",
    "txt2img"   : Path(DOSSIER_SORTIE) / "05_txt2img",
    "final"     : Path(DOSSIER_SORTIE) / "06_final",
    "lora"      : Path(DOSSIER_SORTIE) / "model_lora",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)
 
print(" Dossiers créés dans :", DOSSIER_SORTIE)
print()
 
 
# ============================================================
# ÉTAPE 2 — COPIE DES IMAGES DEPUIS TON DOSSIER
# ============================================================
print("Lecture de tes images...")
 
source_dir = Path(DOSSIER_IMAGES)
 
# Vérifie que le dossier existe
if not source_dir.exists():
    print(f"Dossier introuvable : {DOSSIER_IMAGES}")
    print("   Crée le dossier et mets tes images dedans")
    exit()
 
# Récupère toutes les images
extensions = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
all_images = [
    p for p in source_dir.iterdir()
    if p.suffix.lower() in extensions
]
 
print(f" {len(all_images)} images trouvées dans {DOSSIER_IMAGES}")
 
# Copie dans le dossier de travail
for i, img_path in enumerate(all_images):
    dst = DIRS["original"] / f"orig_{i:04d}{img_path.suffix.lower()}"
    shutil.copy(img_path, dst)
 
print(f"Images copiées dans {DIRS['original']}")
print()
 
 
# ============================================================
# ÉTAPE 3 — PRÉPARATION DES IMAGES (resize + nettoyage)
# ============================================================
print("🔧 Préparation des images (512×512)...")
 
SIZE = CONFIG["image_size"]
prepared_count = 0
rejets = 0
 
originals = list(DIRS["original"].glob("*"))
originals = [p for p in originals if p.suffix.lower() in extensions]
 
for i, img_path in enumerate(tqdm(originals, desc="Préparation")):
    try:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
 
        # Crop carré centré (évite la déformation)
        min_side = min(w, h)
        left = (w - min_side) // 2
        top  = (h - min_side) // 2
        img  = img.crop((left, top, left + min_side, top + min_side))
        img  = img.resize((SIZE, SIZE), Image.LANCZOS)
 
        # Contrôle qualité
        arr = np.array(img)
        if arr.mean() < 8 or arr.mean() > 250 or arr.std() < 5:
            rejets += 1
            continue
 
        img.save(DIRS["prepared"] / f"fire_{prepared_count:04d}.jpg", quality=95)
        prepared_count += 1
 
    except Exception as e:
        rejets += 1
 
print(f"✅ {prepared_count} images préparées / {rejets} rejetées")
print()
 
 
# ============================================================
# ÉTAPE 4 — AUGMENTATION CLASSIQUE (×8 variations)
# ============================================================
print("🔄 Augmentation des images (×8)...")
 
aug_pipeline = A.Compose([
    A.OneOf([
        A.HorizontalFlip(p=1.0),
        A.VerticalFlip(p=1.0),
        A.RandomRotate90(p=1.0),
        A.Rotate(limit=30, p=1.0),
    ], p=0.85),
 
    A.RandomResizedCrop(
        
        size=(SIZE, SIZE), scale=(0.7, 1.0), p=0.4
    ),
 
    A.OneOf([
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3, p=1.0
        ),
        A.RandomGamma(gamma_limit=(70, 140), p=1.0),
    ], p=0.7),
 
    A.OneOf([
        A.GaussNoise(var_limit=(10, 50), p=1.0),
        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        A.MotionBlur(blur_limit=7, p=1.0),
    ], p=0.4),
 
    A.RandomFog(
        fog_coef_lower=0.05,
        fog_coef_upper=0.2,
        alpha_coef=0.1, p=0.2
    ),
 
    A.HueSaturationValue(
        hue_shift_limit=10,
        sat_shift_limit=25,
        val_shift_limit=20, p=0.4
    ),
 
    A.Resize(SIZE, SIZE),
])
 
prepared_imgs = sorted(DIRS["prepared"].glob("*.jpg"))
N_AUG = 7  # 7 variations + 1 originale = ×8
 
aug_count = 0
for img_path in tqdm(prepared_imgs, desc="Augmentation"):
    shutil.copy(img_path, DIRS["augmented"] / img_path.name)
    aug_count += 1
 
    img_cv  = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
 
    for aug_idx in range(N_AUG):
        augmented  = aug_pipeline(image=img_rgb)["image"]
        save_path  = DIRS["augmented"] / f"{img_path.stem}_aug{aug_idx:02d}.jpg"
        cv2.imwrite(
            str(save_path),
            cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 93]
        )
        aug_count += 1
 
print(f"✅ {aug_count} images augmentées")
print()
 
 
# ============================================================
# ÉTAPE 5 — FINE-TUNING LORA DE STABLE DIFFUSION
# ============================================================
print("🧠 Chargement de Stable Diffusion...")
print("   (premier téléchargement : ~10 min, ~5 GB)")
print("   Les téléchargements suivants seront instantanés (cache)")
print()
 
from diffusers import DDPMScheduler, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model
 
MODEL_ID     = CONFIG["model_id"]
TRIGGER_WORD = CONFIG["trigger_word"]
 
tokenizer    = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", torch_dtype=torch.float16).to(device)
vae          = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float16).to(device)
unet         = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", torch_dtype=torch.float16).to(device)
noise_sched  = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
 
# Gel de VAE et text encoder
vae.requires_grad_(False)
text_encoder.requires_grad_(False)
 
# Configuration LoRA
lora_config = LoraConfig(
    r=CONFIG["lora_rank"],
    lora_alpha=CONFIG["lora_rank"] * 2,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.05,
    bias="none",
)
unet = get_peft_model(unet, lora_config)
 
trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
total     = sum(p.numel() for p in unet.parameters())
print(f"✅ LoRA configuré : {trainable:,} / {total:,} paramètres entraînables")
print()
 
 
# Dataset d'entraînement
class FireDataset(Dataset):
    PROMPTS = [
        "{tw}, wildfire front burning forest, active fire line",
        "{tw}, fire front advancing, flames and smoke",
        "{tw}, active wildfire, orange flames, burning trees",
        "{tw}, forest fire front, intense heat",
        "{tw}, wildfire spreading, fire line visible",
        "{tw}, fire in dry vegetation, wind-driven flames",
        "{tw}, wildfire flames burning, fire perimeter",
        "{tw}, fire front, glowing embers, heat haze",
    ]
 
    def __init__(self, image_dir, tokenizer, trigger_word, size=512):
        self.paths = sorted(Path(image_dir).glob("*.jpg"))
        self.tokenizer = tokenizer
        self.tw = trigger_word
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
 
    def __len__(self):
        return len(self.paths)
 
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        pixel_values = self.transform(img)
        prompt    = self.PROMPTS[idx % len(self.PROMPTS)].format(tw=self.tw)
        input_ids = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids[0]
        return {"pixel_values": pixel_values, "input_ids": input_ids}
 
 
train_dataset = FireDataset(DIRS["prepared"], tokenizer, TRIGGER_WORD, SIZE)
train_loader  = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=0)
optimizer     = torch.optim.AdamW(unet.parameters(), lr=CONFIG["lora_lr"])
 
print(f"🚀 Fine-tuning LoRA...")
print(f"   {len(train_dataset)} images · {CONFIG['lora_epochs']} époques")
print(f"   Durée estimée : ~{CONFIG['lora_epochs'] * len(train_dataset) // 60} min")
print()
 
losses_log = []
unet.train()
 
for epoch in range(CONFIG["lora_epochs"]):
    epoch_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Époque {epoch+1}/{CONFIG['lora_epochs']}")
 
    for batch in pbar:
        pixel_values = batch["pixel_values"].to(device)
        input_ids    = batch["input_ids"].to(device)
 
        with torch.no_grad():
            pixel_values = pixel_values.half()
            latents = vae.encode(pixel_values).latent_dist.sample() * 0.18215
            encoder_hidden = text_encoder(input_ids)[0]
            encoder_hidden = encoder_hidden.half()
 
        noise        = torch.randn_like(latents)
        t            = torch.randint(0, 1000, (latents.shape[0],), device=device)
        noisy_latents = noise_sched.add_noise(latents, noise, t)
 
        noise_pred = unet(noisy_latents, t, encoder_hidden_states=encoder_hidden).sample
        loss       = F.mse_loss(noise_pred, noise)
 
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
 
        epoch_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.5f}"})
 
    avg = epoch_loss / len(train_loader)
    losses_log.append(avg)
    print(f"  Époque {epoch+1} | Loss : {avg:.5f}")
 
# Sauvegarde du modèle LoRA
unet.save_pretrained(str(DIRS["lora"]), safe_serialization=False)
with open(DIRS["lora"] / "config.json", "w") as f:
    json.dump({"trigger_word": TRIGGER_WORD, "rank": CONFIG["lora_rank"]}, f)
 
print(f"\n✅ Modèle LoRA sauvegardé dans {DIRS['lora']}")
 
# Courbe de loss
plt.figure(figsize=(8, 3))
plt.plot(losses_log, "o-", color="#C04828")
plt.title("Loss LoRA")
plt.xlabel("Époque")
plt.ylabel("MSE Loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(str(Path(DOSSIER_SORTIE) / "loss_lora.png"))
plt.show()
print()
 
 
# ============================================================
# ÉTAPE 6 — GÉNÉRATION IMG2IMG
# ============================================================
print("🎨 Génération img2img...")
 
from diffusers import StableDiffusionImg2ImgPipeline
 
pipe_i2i = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
).to(device)
from peft import PeftModel; pipe_i2i.unet = PeftModel.from_pretrained(pipe_i2i.unet, str(DIRS["lora"]))
 
TW = TRIGGER_WORD
IMG2IMG_PROMPTS = [
    f"{TW}, wildfire front strong wind, fast spreading flames",
    f"{TW}, fire front calm conditions, slow fire line",
    f"{TW}, wildfire at golden hour, orange glow",
    f"{TW}, forest fire at night, glowing red front",
    f"{TW}, wildfire at dawn, misty smoke rising",
    f"{TW}, fire burning pine forest, tall flames",
    f"{TW}, fire in dry garrigue, mediterranean scrubland",
    f"{TW}, wildfire dense black smoke, heavy smoke column",
]
 
NEGATIVE = "blurry, low quality, cartoon, watermark, text, overexposed"
 
source_imgs = sorted(DIRS["prepared"].glob("*.jpg"))
gen_i2i = 0
 
for img_idx, img_path in enumerate(tqdm(source_imgs, desc="img2img")):
    source_img = Image.open(img_path).convert("RGB").resize((SIZE, SIZE))
 
    for var_idx in range(CONFIG["n_img2img"]):
        prompt = IMG2IMG_PROMPTS[var_idx % len(IMG2IMG_PROMPTS)]
        try:
            with torch.inference_mode():
                result = pipe_i2i(
                    prompt=prompt,
                    negative_prompt=NEGATIVE,
                    image=source_img,
                    strength=CONFIG["img2img_strength"],
                    guidance_scale=CONFIG["guidance_scale"],
                    num_inference_steps=CONFIG["inference_steps"],
                    generator=torch.Generator(device).manual_seed(img_idx * 100 + var_idx)
                ).images[0]
 
            fname = f"i2i_{img_path.stem}_v{var_idx:02d}.jpg"
            result.save(DIRS["img2img"] / fname, quality=92)
            gen_i2i += 1
 
        except Exception as e:
            print(f"  ⚠️ Erreur : {str(e)[:50]}")
 
    if img_idx % 50 == 0:
        torch.cuda.empty_cache()
 
print(f"✅ {gen_i2i} images img2img générées")
print()
 
 
# ============================================================
# ÉTAPE 7 — GÉNÉRATION TEXT2IMAGE
# ============================================================
print("✨ Génération text2image...")
 
from diffusers import StableDiffusionPipeline
 
pipe_t2i = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
).to(device)
from peft import PeftModel; pipe_t2i.unet = PeftModel.from_pretrained(pipe_t2i.unet, str(DIRS["lora"]))
 
TEXT2IMG_PROMPTS = [
    f"{TW}, wildfire front strong mistral wind, flames horizontal",
    f"{TW}, fire line calm wind, flames vertical",
    f"{TW}, crown fire extreme wind, tree torching",
    f"{TW}, fire burning pine forest, tall intense flames",
    f"{TW}, fire in garrigue, low flames, mediterranean",
    f"{TW}, fire in dry grass, fast thin flame front",
    f"{TW}, fire in mixed forest, irregular burning",
    f"{TW}, wildfire at midday, harsh sunlight",
    f"{TW}, wildfire at sunset, orange sky",
    f"{TW}, wildfire at night, glowing red, dark background",
    f"{TW}, wildfire at dawn, purple sky",
    f"{TW}, wildfire heavy black smoke, visibility low",
    f"{TW}, fire white smoke rising straight, no wind",
    f"{TW}, fire running uphill, steep slope, accelerating",
    f"{TW}, extreme intensity wildfire, massive flames",
    f"{TW}, low intensity surface fire, creeping flames",
    f"{TW}, spotting fire, embers ahead of front",
    f"{TW}, fire front valley, flanking spread",
    f"{TW}, fire rocky terrain, patchy burning",
    f"{TW}, wildfire smoke blown sideways, strong wind",
]
 
gen_t2i = 0
 
for p_idx, prompt in enumerate(tqdm(TEXT2IMG_PROMPTS, desc="text2image")):
    for v in range(CONFIG["n_per_prompt"]):
        try:
            with torch.inference_mode():
                result = pipe_t2i(
                    prompt=prompt,
                    negative_prompt=NEGATIVE,
                    
                    guidance_scale=8.0,
                    num_inference_steps=CONFIG["inference_steps"],
                    generator=torch.Generator(device).manual_seed(p_idx * 1000 + v)
                ).images[0]
 
            fname = f"t2i_p{p_idx:02d}_v{v:02d}.jpg"
            result.save(DIRS["txt2img"] / fname, quality=92)
            gen_t2i += 1
 
        except Exception as e:
            print(f"  ⚠️ Erreur prompt {p_idx} : {str(e)[:50]}")
 
    if p_idx % 5 == 0:
        torch.cuda.empty_cache()
 
print(f"✅ {gen_t2i} images text2image générées")
print()
 
 
# ============================================================
# ÉTAPE 8 — FILTRAGE QUALITÉ
# ============================================================
print("🔍 Filtrage qualité...")
 
def score_fire_image(img_path):
    try:
        img = np.array(Image.open(img_path).convert("RGB"))
        r = img[:,:,0].astype(float)
        g = img[:,:,1].astype(float)
        b = img[:,:,2].astype(float)
 
        mean_val = img.mean()
        std_val  = img.std()
 
        if mean_val < 8   : return 0, "trop sombre"
        if mean_val > 248 : return 0, "surexposée"
        if std_val < 8    : return 0, "uniforme"
 
        fire_mask  = (r > 140) & (r > g * 1.2) & (r > b * 2.0) & (g > 20)
        fire_ratio = fire_mask.sum() / fire_mask.size
 
        if fire_ratio < CONFIG["min_fire_ratio"]:
            return 0, f"pas assez de feu ({fire_ratio:.3f})"
 
        return fire_ratio * 100 + std_val / 10, "ok"
 
    except Exception as e:
        return 0, "erreur"
 
 
all_images_to_filter = (
    list(DIRS["prepared"].glob("*.jpg"))  +
    list(DIRS["augmented"].glob("*.jpg")) +
    list(DIRS["img2img"].glob("*.jpg"))   +
    list(DIRS["txt2img"].glob("*.jpg"))
)
 
accepted = []
for img_path in tqdm(all_images_to_filter, desc="Filtrage"):
    score, reason = score_fire_image(img_path)
    if score > 0:
        accepted.append((img_path, score))
 
accepted.sort(key=lambda x: x[1], reverse=True)
 
for i, (src, score) in enumerate(tqdm(accepted, desc="Copie finale")):
    dst = DIRS["final"] / f"fire_{i:05d}.jpg"
    shutil.copy(src, dst)
 
 
# ============================================================
# ÉTAPE 9 — BILAN FINAL
# ============================================================
n_original  = len(list(DIRS["prepared"].glob("*.jpg")))
n_augmented = len(list(DIRS["augmented"].glob("*.jpg")))
n_img2img   = len(list(DIRS["img2img"].glob("*.jpg")))
n_txt2img   = len(list(DIRS["txt2img"].glob("*.jpg")))
n_final     = len(list(DIRS["final"].glob("*.jpg")))
 
print()
print("=" * 52)
print("🔥 BILAN DU DATASET GÉNÉRÉ")
print("=" * 52)
print(f"  Images originales         : {n_original:>6}")
print(f"  + Augmentation classique  : {n_augmented:>6}")
print(f"  + Génération img2img      : {n_img2img:>6}")
print(f"  + Génération text2image   : {n_txt2img:>6}")
print(f"  ─────────────────────────────────")
print(f"  Dataset final (filtré)    : {n_final:>6}")
print(f"  Facteur multiplicateur    : ×{n_final // max(n_original,1)}")
print("=" * 52)
print(f"\n✅ Dataset sauvegardé dans : {DIRS['final']}")
print(f"✅ Modèle LoRA sauvegardé  : {DIRS['lora']}")
print("\n🎉 Génération terminée !")
 
# Sauvegarde des métadonnées
metadata = {
    "n_original" : n_original,
    "n_final"    : n_final,
    "trigger"    : TRIGGER_WORD,
    "config"     : CONFIG,
}
with open(Path(DOSSIER_SORTIE) / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2) 
