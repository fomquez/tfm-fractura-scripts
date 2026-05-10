"""
=============================================================================
TFM - Regenerar splits train/val multiclase
=============================================================================

Qué hace:
  Sobre las 8.389 imágenes oficiales de train de VinDr-SpineXR, regenera
  los splits train (~85%) / val (~15%) cumpliendo:
    - Estratificación por has_vc (presencia de fractura).
    - Agrupación por study_id (sin fugas entre splits).
    - Misma semilla aleatoria que en Fase 0 para reproducibilidad.

  Las 2.077 imágenes del test oficial de VinDr quedan completamente
  fuera y SIN TOCAR hasta el final del proyecto.

Salidas:
  data/train_split_2cls.csv
  data/val_split_2cls.csv
=============================================================================
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
DATA_DIR     = PROJECT_ROOT / "data"

# =============================================================================
# 1. CARGA
# =============================================================================
labels = pd.read_csv(DATA_DIR / "image_labels_2cls.csv")
train_orig = pd.read_csv(DATA_DIR / "train_split.csv")  # de Fase 0
val_orig   = pd.read_csv(DATA_DIR / "val_split.csv")    # de Fase 0

# Las imágenes que estaban en los splits de Fase 0 son las 8.389 de train oficial
# (las 2.077 de test no entran en nuestra construcción)
imgs_oficiales_train = set(train_orig["image_id"]).union(set(val_orig["image_id"]))
print(f"Imágenes en splits oficiales de train (Fase 0): {len(imgs_oficiales_train):,}")

# Filtrar labels solo a esas imágenes
labels_train = labels[labels["image_id"].isin(imgs_oficiales_train)].copy()
print(f"Tras filtrar labels al split de train: {len(labels_train):,}")
print()
print("Distribución a estratificar:")
print(f"  has_vc=1: {labels_train['has_vc'].sum():,}")
print(f"  has_vc=0: {(labels_train['has_vc']==0).sum():,}")
print()

# =============================================================================
# 2. SPLIT (mismo método y misma semilla que Fase 0)
# =============================================================================
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(sgkf.split(
    X=labels_train.index,
    y=labels_train["has_vc"],
    groups=labels_train["study_id"],
))
train_idx, val_idx = splits[0]

train_df = labels_train.iloc[train_idx].copy()
val_df   = labels_train.iloc[val_idx].copy()

# =============================================================================
# 3. GUARDAR Y VERIFICAR
# =============================================================================
train_df.to_csv(DATA_DIR / "train_split_2cls.csv", index=False)
val_df.to_csv(DATA_DIR / "val_split_2cls.csv", index=False)

# Verificación
overlap = set(train_df["study_id"]) & set(val_df["study_id"])

print("=" * 70)
print("SPLITS GENERADOS")
print("=" * 70)
print(f"TRAIN: {len(train_df):>5,} imgs ({train_df['study_id'].nunique():>4,} estudios) | "
      f"has_vc={train_df['has_vc'].sum():>3} ({100*train_df['has_vc'].mean():.2f}%) | "
      f"has_osteo={train_df['has_osteo'].sum():>4} ({100*train_df['has_osteo'].mean():.2f}%)")
print(f"VAL  : {len(val_df):>5,} imgs ({val_df['study_id'].nunique():>4,} estudios) | "
      f"has_vc={val_df['has_vc'].sum():>3} ({100*val_df['has_vc'].mean():.2f}%) | "
      f"has_osteo={val_df['has_osteo'].sum():>4} ({100*val_df['has_osteo'].mean():.2f}%)")
print(f"\nSolapamiento de estudios entre train y val: {len(overlap)}  "
      f"{'OK' if len(overlap)==0 else 'ALERTA'}")
print(f"\nGuardados:")
print(f"  {DATA_DIR / 'train_split_2cls.csv'}")
print(f"  {DATA_DIR / 'val_split_2cls.csv'}")
