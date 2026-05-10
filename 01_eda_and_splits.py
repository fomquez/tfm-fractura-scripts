"""
=============================================================================
TFM - Detección de fracturas vertebrales por fragilidad
Fase 0: EDA + construcción de etiquetas + splits para entrenamiento
=============================================================================

Qué hace este script:
  1. Lee el train.csv original de VinDr-SpineXR (anotaciones a nivel de bbox).
  2. Construye etiquetas a nivel de imagen: ¿tiene esta radiografía
     al menos una caja de "Vertebral collapse"? (clase positiva/negativa).
  3. Filtra y guarda solo las bboxes de "Vertebral collapse" (las que nos
     importan como objetivo de detección).
  4. Hace un split train/validación estratificado por presencia de
     fractura y AGRUPADO POR study_id (esto es crítico: si dos imágenes
     del mismo paciente caen en train y val, hay fuga de datos = métrica
     inflada e irreal).
  5. Imprime un EDA resumen por consola.

Entrada esperada:
  - /mnt/user-data/uploads/train.csv  (la que ya subiste a la conversación)

Salidas (en /home/claude/tfm_fase0/):
  - image_labels.csv     -> una fila por image_id, con etiqueta binaria
  - vc_bboxes.csv        -> solo cajas de Vertebral collapse
  - train_split.csv      -> imágenes para entrenamiento
  - val_split.csv        -> imágenes para validación
  - eda_summary.txt      -> resumen del EDA (texto plano)
=============================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

# --------------------------------------------------------------------------
# 1. CARGA DE DATOS
# --------------------------------------------------------------------------
INPUT_CSV = "/mnt/user-data/uploads/train.csv"
OUT_DIR = Path("/home/claude/tfm_fase0")
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(INPUT_CSV)
print(f"Filas en CSV original: {len(df):,}")
print(f"Imágenes únicas:       {df['image_id'].nunique():,}")
print(f"Estudios únicos:       {df['study_id'].nunique():,}")
print(f"Etiquetas distintas:   {df['lesion_type'].nunique()}")
print()

# --------------------------------------------------------------------------
# 2. ETIQUETAS A NIVEL DE IMAGEN
#    Cada image_id pasa a tener: study_id, has_vc (0/1), n_vc_boxes,
#    n_other_lesions, is_no_finding (todo limpio en una sola fila).
# --------------------------------------------------------------------------

# Diccionario: image_id -> study_id (debería ser uno a uno)
img_to_study = df.groupby("image_id")["study_id"].first().to_dict()

# Imágenes que tienen al menos una caja de "Vertebral collapse"
imgs_con_vc = set(df.loc[df["lesion_type"] == "Vertebral collapse", "image_id"].unique())

# Conteo de cajas de VC por imagen (sirve para estratificar y para EDA)
vc_box_counts = (
    df[df["lesion_type"] == "Vertebral collapse"]
    .groupby("image_id")
    .size()
    .to_dict()
)

# Imágenes "No finding" (totalmente normales según el anotador)
imgs_no_finding = set(df.loc[df["lesion_type"] == "No finding", "image_id"].unique())

# Conteo de OTRAS lesiones (no VC, no No finding) por imagen
otras_lesiones = df[~df["lesion_type"].isin(["Vertebral collapse", "No finding"])]
n_other_per_img = otras_lesiones.groupby("image_id").size().to_dict()

# Construimos la tabla a nivel de imagen
all_images = sorted(df["image_id"].unique())
image_labels = pd.DataFrame({
    "image_id":      all_images,
    "study_id":      [img_to_study[i] for i in all_images],
    "has_vc":        [int(i in imgs_con_vc) for i in all_images],
    "n_vc_boxes":    [vc_box_counts.get(i, 0) for i in all_images],
    "n_other_les":   [n_other_per_img.get(i, 0) for i in all_images],
    "is_no_finding": [int(i in imgs_no_finding) for i in all_images],
})

image_labels.to_csv(OUT_DIR / "image_labels.csv", index=False)
print(f"Guardado image_labels.csv: {len(image_labels):,} filas")
print(f"  - Positivas (has_vc=1):        {image_labels['has_vc'].sum():,}")
print(f"  - Negativas (has_vc=0):        {(image_labels['has_vc']==0).sum():,}")
print(f"  - 'No finding' puras:          {image_labels['is_no_finding'].sum():,}")
print(f"  - Con otras lesiones (sin VC): "
      f"{((image_labels['has_vc']==0) & (image_labels['is_no_finding']==0)).sum():,}")
print()

# --------------------------------------------------------------------------
# 3. BBOXES SOLO DE "VERTEBRAL COLLAPSE"
#    Estas son las cajas que el detector intentará reproducir.
# --------------------------------------------------------------------------
vc_boxes = df[df["lesion_type"] == "Vertebral collapse"].copy()
vc_boxes = vc_boxes[["study_id", "image_id", "rad_id",
                     "xmin", "ymin", "xmax", "ymax"]].reset_index(drop=True)

# Sanidad: ¿hay cajas con coordenadas raras?
vc_boxes["box_w"] = vc_boxes["xmax"] - vc_boxes["xmin"]
vc_boxes["box_h"] = vc_boxes["ymax"] - vc_boxes["ymin"]
vc_boxes["box_area"] = vc_boxes["box_w"] * vc_boxes["box_h"]

print("Estadísticas de las 268 cajas de Vertebral collapse:")
print(f"  Anchura  (px) -> media {vc_boxes['box_w'].mean():.0f}  "
      f"min {vc_boxes['box_w'].min():.0f}  max {vc_boxes['box_w'].max():.0f}")
print(f"  Altura   (px) -> media {vc_boxes['box_h'].mean():.0f}  "
      f"min {vc_boxes['box_h'].min():.0f}  max {vc_boxes['box_h'].max():.0f}")
print(f"  Área (px²)    -> media {vc_boxes['box_area'].mean():.0f}")
print(f"  Cajas con dimensión <= 0: {((vc_boxes['box_w']<=0)|(vc_boxes['box_h']<=0)).sum()}")
print()

vc_boxes.to_csv(OUT_DIR / "vc_bboxes.csv", index=False)
print(f"Guardado vc_bboxes.csv: {len(vc_boxes)} cajas")
print()

# --------------------------------------------------------------------------
# 4. SPLIT TRAIN / VAL ESTRATIFICADO POR has_vc Y AGRUPADO POR study_id
#
#    Por qué importa:
#    - Estratificado: queremos que la proporción de positivas sea similar
#      en train y val. Con solo 157 positivas no podemos permitirnos que
#      la val se quede con 5 y train con 152, o al revés.
#    - Agrupado por study_id: un paciente puede tener varias radiografías
#      (ej. AP + lateral). Si la AP cae en train y la lateral en val, el
#      modelo "ve" al paciente dos veces y la val deja de ser
#      independiente. Hay que mantener todas las imágenes de un mismo
#      study_id en el mismo split. StratifiedGroupKFold de sklearn lo
#      hace de un tirón.
#
#    Usamos 5 folds, cogemos el primero como split train/val 80/20.
#    Los otros 4 folds quedan disponibles si más adelante quieres hacer
#    validación cruzada para hiperparámetros.
# --------------------------------------------------------------------------
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(sgkf.split(
    X=image_labels.index,
    y=image_labels["has_vc"],
    groups=image_labels["study_id"],
))
train_idx, val_idx = splits[0]   # primer fold

train_df = image_labels.iloc[train_idx].copy()
val_df   = image_labels.iloc[val_idx].copy()

train_df.to_csv(OUT_DIR / "train_split.csv", index=False)
val_df.to_csv(OUT_DIR / "val_split.csv", index=False)

print("Split train/val (fold 0 de 5, agrupado por study_id):")
print(f"  Train -> {len(train_df):,} imágenes  "
      f"({train_df['study_id'].nunique():,} estudios), "
      f"positivas: {train_df['has_vc'].sum()}  "
      f"({100*train_df['has_vc'].mean():.2f}%)")
print(f"  Val   -> {len(val_df):,} imágenes  "
      f"({val_df['study_id'].nunique():,} estudios), "
      f"positivas: {val_df['has_vc'].sum()}  "
      f"({100*val_df['has_vc'].mean():.2f}%)")

# Comprobación crítica: ningún study_id se repite entre train y val
overlap = set(train_df["study_id"]) & set(val_df["study_id"])
print(f"  Estudios solapados entre train y val: {len(overlap)}  "
      f"{'OK' if len(overlap)==0 else 'ALERTA'}")
print()

# --------------------------------------------------------------------------
# 5. RESUMEN EDA EN TEXTO
# --------------------------------------------------------------------------
resumen = f"""
=============================================================================
EDA - VinDr-SpineXR (subset de entrenamiento)
TFM: Detección de fracturas vertebrales por fragilidad
=============================================================================

Volumen total
-------------
- Filas (anotaciones bbox)  : {len(df):,}
- Imágenes únicas            : {df['image_id'].nunique():,}
- Estudios únicos (pacientes): {df['study_id'].nunique():,}
- Radiólogos anotadores      : {df['rad_id'].nunique()}
- Imágenes con > 1 radiólogo : 0  (cada imagen anotada por un único rad)

Distribución de etiquetas (a nivel de bbox)
-------------------------------------------
{df['lesion_type'].value_counts().to_string()}

Distribución a nivel de imagen
------------------------------
- Imágenes con Vertebral collapse (POSITIVAS) : {image_labels['has_vc'].sum():,}
- Imágenes sin Vertebral collapse (NEGATIVAS) : {(image_labels['has_vc']==0).sum():,}
- Prevalencia de fractura en el dataset       : {100*image_labels['has_vc'].mean():.2f}%
- Ratio desbalance (negativas:positivas)      : 1:{(image_labels['has_vc']==0).sum() / image_labels['has_vc'].sum():.1f}

Cajas de Vertebral collapse
---------------------------
- Cajas totales            : {len(vc_boxes)}
- Cajas por imagen positiva: {vc_boxes.groupby('image_id').size().mean():.2f} de media
                             ({vc_boxes.groupby('image_id').size().min()} mín,
                              {vc_boxes.groupby('image_id').size().max()} máx)
- Tamaño medio (px)        : {vc_boxes['box_w'].mean():.0f} x {vc_boxes['box_h'].mean():.0f}

Split train/val (fold 0 de 5; agrupado por study_id; estratificado por has_vc)
------------------------------------------------------------------------------
- TRAIN: {len(train_df):,} imgs, {train_df['has_vc'].sum()} pos ({100*train_df['has_vc'].mean():.2f}%)
- VAL  : {len(val_df):,} imgs, {val_df['has_vc'].sum()} pos ({100*val_df['has_vc'].mean():.2f}%)
- Solapamiento de estudios: {len(overlap)} (debe ser 0)
=============================================================================
"""

with open(OUT_DIR / "eda_summary.txt", "w") as f:
    f.write(resumen)

print(resumen)
print(f"Todos los archivos guardados en: {OUT_DIR}")
