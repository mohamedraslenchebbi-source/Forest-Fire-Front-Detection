# ============================================================
# GÉNÉRATION AUTOMATIQUE DE MASQUES — FRONT DE FEU
# ============================================================
# Entrée  : dossier de photos réelles d'incendie
# Sortie  : masques binaires (blanc=feu, noir=fond)jeeif
# ============================================================

 
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os
 
# ============================================================
# CONFIG
# ============================================================
 
DOSSIER_IMAGES = os.getenv("FIRE_MASK_INPUT", "data/generated/04_img2img")
DOSSIER_SORTIE = os.getenv("FIRE_MASK_OUTPUT", "data/mask_dataset")
 
# Taille des images (doit être la même pour images ET masques)
IMAGE_SIZE = 512
 
# ============================================================
# DOSSIERS DE SORTIE
# ============================================================
 
DIRS = {
    "images":  Path(DOSSIER_SORTIE) / "images",   # photos redimensionnées
    "masques": Path(DOSSIER_SORTIE) / "masques",  # masques binaires
    "verif":   Path(DOSSIER_SORTIE) / "verification", # superposition pour vérifier
}
 
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)
 
# ============================================================
# FONCTION : DÉTECTER LE FEU DANS UNE IMAGE
# Méthode : détection par couleur dans l'espace HSV
# Le feu = teintes rouge/orange + haute saturation + haute luminosité
# ============================================================
 
def generer_masque_feu(img_bgr):
    """
    Prend une image BGR (OpenCV) et retourne un masque binaire.
    Blanc (255) = feu détecté
    Noir  (0)   = pas de feu
    """
 
    # Convertir en HSV (Hue Saturation Value)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
 
    # Rouge vif
    rouge_bas_1  = np.array([0,   120, 120])
    rouge_haut_1 = np.array([10,  255, 255])

    # Rouge foncé
    rouge_bas_2  = np.array([170, 120, 120])
    rouge_haut_2 = np.array([180, 255, 255])

    # Orange/Jaune
    orange_bas  = np.array([10,  100, 150])
    orange_haut = np.array([35,  255, 255])
 
    masque_rouge_1 = cv2.inRange(hsv, rouge_bas_1, rouge_haut_1)
    masque_rouge_2 = cv2.inRange(hsv, rouge_bas_2, rouge_haut_2)
    masque_orange  = cv2.inRange(hsv, orange_bas, orange_haut)

    # ---- Combiner les 3 masques ----
    masque = cv2.bitwise_or(masque_rouge_1, masque_rouge_2)
    masque = cv2.bitwise_or(masque, masque_orange)
 
    # ---- Nettoyage morphologique ----
    # Supprimer les petits pixels isolés (bruit)
    kernel_small = np.ones((3, 3), np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, kernel_small)
 
    # Remplir les petits trous dans les zones de feu
    kernel_large = np.ones((7, 7), np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, kernel_large)
 
    # Dilater légèrement pour capturer les bords du feu
    kernel_dilate = np.ones((5, 5), np.uint8)
    masque = cv2.dilate(masque, kernel_dilate, iterations=1)
   # Détection fumée chaude)
 
    return masque
 
# ============================================================
# TRAITEMENT DE TOUTES LES IMAGES
# ============================================================
 
extensions = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
 
source = Path(DOSSIER_IMAGES)
images = [p for p in source.iterdir() if p.suffix.lower() in extensions]
 
print("=" * 60)
print(" Génération des masques de feu")
print("=" * 60)
print(f"Images trouvées : {len(images)}")
print(f"Sortie          : {DOSSIER_SORTIE}")
print()
 
compteur_ok  = 0
compteur_vide = 0
 
for img_path in tqdm(images):
 
    try:
        # Charger l'image
        img_bgr = cv2.imread(str(img_path))
 
        if img_bgr is None:
            continue
 
        # Redimensionner
        img_bgr = cv2.resize(img_bgr, (IMAGE_SIZE, IMAGE_SIZE))
 
        # Générer le masque
        masque = generer_masque_feu(img_bgr)
 
        # Vérifier que le masque n'est pas vide
        ratio_feu = masque.sum() / (IMAGE_SIZE * IMAGE_SIZE * 255)
 
        nom = img_path.stem
 
        # Sauvegarder l'image redimensionnée
        cv2.imwrite(
            str(DIRS["images"] / f"{nom}.jpg"),
            img_bgr
        )
 
        # Sauvegarder le masque
        cv2.imwrite(
            str(DIRS["masques"] / f"{nom}_masque.png"),
            masque
        )
 
        # Créer image de vérification (superposition rouge sur l'image)
        verif = img_bgr.copy()
        verif[masque > 0] = [0, 0, 255]  # rouge sur les zones de feu
        superpose = cv2.addWeighted(img_bgr, 0.6, verif, 0.4, 0)
        cv2.imwrite(
            str(DIRS["verif"] / f"{nom}_verif.jpg"),
            superpose
        )
 
        if ratio_feu > 0.01:
            compteur_ok += 1
        else:
            compteur_vide += 1
 
    except Exception as e:
        print(f"Erreur sur {img_path.name}: {e}")
 
# ============================================================
# RAPPORT FINAL
# ============================================================
 
print()
print("=" * 60)
print("RAPPORT")
print("=" * 60)
print(f"Images traitées          : {compteur_ok + compteur_vide}")
print(f"Avec feu détecté (>1%)   : {compteur_ok}")
print(f"Sans feu détecté         : {compteur_vide}")
print(f"Dossier images           : {DIRS['images']}")
print(f"Dossier masques          : {DIRS['masques']}")
print(f"Dossier vérification     : {DIRS['verif']}")
print("=" * 60)
print()
print("IMPORTANT : Vérifie les images dans le dossier 'verification'")
print("Si les masques sont mauvais, ajuste les seuils HSV dans le code.")
print()
print("DONE — Masques générés !")

