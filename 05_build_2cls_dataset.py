"""
=============================================================================
TFM - Construcción del dataset multiclase (Fractura + Osteofitos)
=============================================================================

Qué hace:
  1. Lee el train.csv original de VinDr-SpineXR.
  2. Filtra solo las cajas de las dos clases que vamos a usar:
        - Vertebral collapse  -> class_id = 0  (la importante)
        - Osteophytes         -> class_id = 1  (distractor clínico)
  3. Reescala las coordenadas a la resolución 800 (multiplicando por scale).
  4. Guarda 'bboxes_2cls_800.csv' con TODAS las cajas multiclase.

  Adicionalmente:
    Reconstruye etiquetas a nivel de imagen para esta nueva configuración
    (image_labels_2cls.csv) — útil para análisis y para los splits.

Salidas:
  data/bboxes_2cls_800.csv     Cajas multiclase reescaladas (lista para detector)
  data/image_labels_2cls.csv   Etiquetas a nivel de imagen
=============================================================================
"""

from pathlib import Path
import pandas as pd
import numpy as np

# Rutas
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
DATA_DIR     = PROJECT_ROOT / "data"

ORIG_CSV     = Path(r"C:\Users\Fernando\VinDR-SpineXR\annotations\train.csv")
META_CSV     = DATA_DIR / "image_meta_800.csv"

OUT_BBOX     = DATA_DIR / "bboxes_2cls_800.csv"
OUT_LABELS   = DATA_DIR / "image_labels_2cls.csv"

# Mapeo de clases que nos interesan
CLASS_MAP = {
    "Vertebral collapse": 0,
    "Osteophytes":        1,
}

# =============================================================================
# 1. CARGA Y FILTRADO
# =============================================================================
print("Cargando datos...")
df = pd.read_csv(ORIG_CSV)
meta = pd.read_csv(META_CSV)

print(f"  Anotaciones originales:        {len(df):,}")
print(f"  Imágenes con metadatos (800):  {len(meta):,}")

# Filtramos solo las clases relevantes
df_filt = df[df["lesion_type"].isin(CLASS_MAP.keys())].copy()
print(f"  Anotaciones tras filtrar:      {len(df_filt):,}")
print()
print("  Distribución por clase:")
print(df_filt["lesion_type"].value_counts().to_string())
print()

# Asignar class_id
df_filt["class_id"] = df_filt["lesion_type"].map(CLASS_MAP)

# =============================================================================
# 2. MERGE CON METADATOS Y REESCALADO
# =============================================================================
print("Reescalando bboxes a 800 px...")
merged = df_filt.merge(
    meta[["image_id", "scale", "h_new", "w_new"]],
    on="image_id",
    how="left",
)

# Sanity check: no debe haber imágenes sin metadatos ahora (las arreglamos antes)
sin_meta = merged["scale"].isna().sum()
if sin_meta > 0:
    print(f"  AVISO: {sin_meta} cajas sin metadatos. Investigar.")
    print(merged[merged["scale"].isna()]["image_id"].unique()[:5])
    merged = merged.dropna(subset=["scale"])

# Reescalar coordenadas
for col in ["xmin", "ymin", "xmax", "ymax"]:
    merged[f"{col}_800"] = (merged[col] * merged["scale"]).round().astype(int)

merged["box_w_800"] = merged["xmax_800"] - merged["xmin_800"]
merged["box_h_800"] = merged["ymax_800"] - merged["ymin_800"]

# Filtrar cajas degeneradas
bad = (merged["box_w_800"] <= 0) | (merged["box_h_800"] <= 0)
n_bad = bad.sum()
if n_bad > 0:
    print(f"  AVISO: {n_bad} cajas degeneradas tras escalar (descartadas).")
    print("    Por clase:")
    print(merged[bad]["lesion_type"].value_counts().to_string())
    merged = merged[~bad]

# Quedarnos con las columnas relevantes
out_cols = ["study_id", "image_id", "rad_id", "lesion_type", "class_id",
            "xmin", "ymin", "xmax", "ymax",
            "scale", "h_new", "w_new",
            "xmin_800", "ymin_800", "xmax_800", "ymax_800",
            "box_w_800", "box_h_800"]
merged_out = merged[out_cols].reset_index(drop=True)
merged_out.to_csv(OUT_BBOX, index=False)
print(f"  Guardado: {OUT_BBOX}  ({len(merged_out):,} cajas)")
print()

# =============================================================================
# 3. ETIQUETAS A NIVEL DE IMAGEN (para análisis y splits)
# =============================================================================
print("Construyendo etiquetas a nivel de imagen...")

# Cuántas cajas de cada clase hay por imagen
counts_pivot = (
    merged_out.groupby(["image_id", "lesion_type"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

# Asegurar que ambas columnas existan aunque alguna clase no aparezca
for col in CLASS_MAP.keys():
    if col not in counts_pivot.columns:
        counts_pivot[col] = 0

# Renombrar para más claridad
counts_pivot = counts_pivot.rename(columns={
    "Vertebral collapse": "n_vc_boxes",
    "Osteophytes":        "n_osteo_boxes",
})

# Añadir study_id (uno por image_id)
img_to_study = merged_out.groupby("image_id")["study_id"].first().to_dict()
counts_pivot["study_id"] = counts_pivot["image_id"].map(img_to_study)

# Añadir las imágenes que NO aparecen en este merge (no tienen ni VC ni osteofitos)
all_images = set(meta["image_id"].unique())
imgs_con_alguna = set(counts_pivot["image_id"].unique())
imgs_sin = all_images - imgs_con_alguna

# Para esas necesitamos su study_id de alguna fuente. Usamos el train.csv original
study_lookup = df.drop_duplicates("image_id").set_index("image_id")["study_id"].to_dict()

filas_extra = []
for img in imgs_sin:
    filas_extra.append({
        "image_id":      img,
        "n_vc_boxes":    0,
        "n_osteo_boxes": 0,
        "study_id":      study_lookup.get(img, None),
    })

if filas_extra:
    extras_df = pd.DataFrame(filas_extra)
    image_labels = pd.concat([counts_pivot, extras_df], ignore_index=True)
else:
    image_labels = counts_pivot

# Etiquetas binarias derivadas (útiles para estratificar splits)
image_labels["has_vc"]    = (image_labels["n_vc_boxes"]    > 0).astype(int)
image_labels["has_osteo"] = (image_labels["n_osteo_boxes"] > 0).astype(int)

# Reordenar columnas
image_labels = image_labels[
    ["image_id", "study_id", "has_vc", "has_osteo",
     "n_vc_boxes", "n_osteo_boxes"]
].sort_values("image_id").reset_index(drop=True)

image_labels.to_csv(OUT_LABELS, index=False)
print(f"  Guardado: {OUT_LABELS}  ({len(image_labels):,} imágenes)")
print()

# =============================================================================
# 4. RESUMEN
# =============================================================================
print("=" * 70)
print("RESUMEN")
print("=" * 70)
print(f"Cajas Vertebral collapse: {(merged_out['class_id']==0).sum():>6}")
print(f"Cajas Osteophytes:        {(merged_out['class_id']==1).sum():>6}")
print(f"Total cajas multiclase:   {len(merged_out):>6}")
print()
print(f"Imágenes con fractura:           {image_labels['has_vc'].sum():>6}")
print(f"Imágenes con osteofitos:         {image_labels['has_osteo'].sum():>6}")
print(f"Imágenes con AMBOS:              "
      f"{((image_labels['has_vc']==1)&(image_labels['has_osteo']==1)).sum():>6}")
print(f"Imágenes con SOLO fractura:      "
      f"{((image_labels['has_vc']==1)&(image_labels['has_osteo']==0)).sum():>6}")
print(f"Imágenes con SOLO osteofitos:    "
      f"{((image_labels['has_vc']==0)&(image_labels['has_osteo']==1)).sum():>6}")
print(f"Imágenes sin nada (puro fondo):  "
      f"{((image_labels['has_vc']==0)&(image_labels['has_osteo']==0)).sum():>6}")
print(f"Total imágenes:                  {len(image_labels):>6}")
