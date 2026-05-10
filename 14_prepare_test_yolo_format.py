"""
=============================================================================
TFM - Preparar split TEST oficial en formato YOLO
=============================================================================

Qué hace:
  1. Copia (en realidad enlaza por nombre) las 2.077 PNGs preprocesadas
     desde data/images_800/test/ a data/yolo_dataset/images/test/.
  2. Lee el CSV oficial de anotaciones de test (test.csv de VinDr).
  3. Filtra las anotaciones para conservar SOLO las 2 clases que usamos
     en train/val:
        - "Vertebral collapse"  → clase 0
        - "Osteophytes"         → clase 1
  4. Convierte las cajas (xmin, ymin, xmax, ymax en píxeles del DICOM original)
     al formato YOLO: (cx, cy, w, h) normalizadas en [0,1] respecto a las
     dimensiones de la imagen PNG preprocesada (que ya está reescalada a 800
     en su lado mayor).
  5. Genera un .txt por imagen en data/yolo_dataset/labels/test/.
     Imágenes sin anotaciones de las 2 clases tendrán .txt vacío (válido,
     significa "imagen normal").

ATENCIÓN — sobre el reescalado:
  Las cajas en el CSV original están en coordenadas del DICOM ORIGINAL.
  Las imágenes PNG en data/images_800/ están reescaladas a 800px en su
  lado mayor. La conversión a YOLO (cx, cy, w, h normalizados) NO necesita
  saber el tamaño original porque las coordenadas se normalizan respecto
  a las dimensiones del PNG, no del DICOM.

  Pero cuidado: las coordenadas del CSV están en píxeles ORIGINALES, y
  necesitamos convertirlas a coordenadas del PNG preprocesado. Para eso
  leemos las dimensiones de cada PNG y aplicamos la regla de tres con
  las dimensiones originales del DICOM (almacenadas en otro CSV o que
  podemos calcular del CSV original).

  Estrategia más simple: cargamos las dimensiones del PNG real, asumimos
  que el ratio es el mismo, normalizamos las cajas del CSV directamente
  por las dimensiones ORIGINALES (que están en el CSV: image_height,
  image_width). El resultado normalizado es el mismo en cualquier
  resolución porque YOLO usa coordenadas relativas.

Salidas:
  data/yolo_dataset/images/test/*.png   (2077 archivos copiados)
  data/yolo_dataset/labels/test/*.txt   (2077 archivos creados, algunos vacíos)
  outputs/test_dataset_summary.txt      (resumen estadístico)
=============================================================================
"""

import os
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
from tqdm import tqdm

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
SOURCE_PNG   = PROJECT_ROOT / "data" / "images_800" / "test"
DEST_IMG     = PROJECT_ROOT / "data" / "yolo_dataset" / "images" / "test"
DEST_LBL     = PROJECT_ROOT / "data" / "yolo_dataset" / "labels" / "test"

CSV_TEST     = Path(r"C:\Users\Fernando\VinDR-SpineXR\annotations\test.csv")

# Clases que conservamos (las mismas que en train/val)
# Nombre exacto en el CSV → class_id en YOLO
CLASS_MAPPING = {
    "Vertebral collapse": 0,
    "Osteophytes":        1,
}

# Crear carpetas destino
DEST_IMG.mkdir(parents=True, exist_ok=True)
DEST_LBL.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. COPIAR IMÁGENES
# =============================================================================
def copy_images():
    pngs = sorted(SOURCE_PNG.glob("*.png"))
    print(f"\nPaso 1/3: Copiando {len(pngs)} imágenes test al yolo_dataset...")
    copied = 0
    skipped = 0
    for png in tqdm(pngs, ncols=100):
        dst = DEST_IMG / png.name
        if dst.exists():
            skipped += 1
        else:
            shutil.copy2(png, dst)
            copied += 1
    print(f"  Copiadas:   {copied}")
    print(f"  Ya existían: {skipped}")
    return len(pngs)


# =============================================================================
# 2. CONVERTIR ANOTACIONES A FORMATO YOLO
# =============================================================================
def convert_annotations():
    print(f"\nPaso 2/3: Cargando CSV oficial de test...")
    df = pd.read_csv(CSV_TEST)
    print(f"  Filas en CSV:                {len(df):,}")
    print(f"  Imágenes únicas (image_id):  {df['image_id'].nunique():,}")
    print(f"  Columnas:                    {list(df.columns)}")

    # Mostrar conteo de clases
    print("\n  Distribución de clases en CSV de test:")
    class_counts = df["lesion_type"].value_counts() if "lesion_type" in df.columns else df.iloc[:, df.columns.get_loc("class_name") if "class_name" in df.columns else 1].value_counts()

    # Detectar el nombre de la columna de clases automáticamente
    if "lesion_type" in df.columns:
        class_col = "lesion_type"
    elif "class_name" in df.columns:
        class_col = "class_name"
    elif "label" in df.columns:
        class_col = "label"
    else:
        # Inspeccionar columnas
        print(f"  AVISO: no encuentro columna de clase. Columnas disponibles:")
        for c in df.columns:
            print(f"    {c}")
        raise ValueError("No se encuentra la columna de clase en el CSV.")

    print(f"  Columna de clase detectada: '{class_col}'")
    counts = df[class_col].value_counts()
    for cls_name, n in counts.items():
        marker = "→ CONSERVAR" if cls_name in CLASS_MAPPING else ""
        print(f"    {cls_name:30s}  {n:>6,}  {marker}")

    # Filtrar SOLO las 2 clases que usamos
    df_filt = df[df[class_col].isin(CLASS_MAPPING.keys())].copy()
    print(f"\n  Anotaciones filtradas (solo VC + Osteo): {len(df_filt):,}")

    # Asignar class_id YOLO
    df_filt["yolo_class"] = df_filt[class_col].map(CLASS_MAPPING)

    # Diagnóstico de columnas de coordenadas
    print(f"\n  Verificando columnas de coordenadas...")
    needed_cols = ["x_min", "y_min", "x_max", "y_max", "image_id"]
    coord_cols_found = all(c in df_filt.columns for c in needed_cols)
    if not coord_cols_found:
        print(f"  AVISO: faltan columnas estándar. Disponibles:")
        for c in df_filt.columns:
            print(f"    {c}")
        # Intentar nombres alternativos
        rename_map = {}
        for orig, alt in [("x_min", "xmin"), ("y_min", "ymin"),
                          ("x_max", "xmax"), ("y_max", "ymax")]:
            if alt in df_filt.columns and orig not in df_filt.columns:
                rename_map[alt] = orig
        if rename_map:
            df_filt = df_filt.rename(columns=rename_map)
            print(f"  Renombradas: {rename_map}")

    # Verificar dimensiones de imagen — necesitamos saber tamaño original
    # para normalizar
    has_dims = "image_height" in df_filt.columns and "image_width" in df_filt.columns
    if not has_dims:
        print(f"  AVISO: el CSV no tiene image_height/image_width.")
        print(f"  Disponibles: {list(df_filt.columns)}")
        raise ValueError("Faltan dimensiones de imagen en el CSV.")

    # Eliminar filas con coordenadas inválidas (puede haber "No finding"
    # mezcladas con bbox NaN, aunque ya filtramos por clase)
    df_filt = df_filt.dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    print(f"  Anotaciones tras eliminar NaN en coordenadas: {len(df_filt):,}")

    # Distribución por imagen
    print(f"\n  Imágenes con anotación de Vertebral collapse: "
          f"{df_filt[df_filt['yolo_class']==0]['image_id'].nunique()}")
    print(f"  Imágenes con anotación de Osteophytes:        "
          f"{df_filt[df_filt['yolo_class']==1]['image_id'].nunique()}")

    return df_filt


# =============================================================================
# 3. ESCRIBIR ARCHIVOS .txt
# =============================================================================
def write_yolo_labels(df_filt, n_images):
    print(f"\nPaso 3/3: Escribiendo archivos .txt en formato YOLO...")

    # Lista de TODAS las imágenes copiadas (para crear .txt vacío para las
    # imágenes sin anotaciones de las clases que conservamos)
    all_images = sorted(DEST_IMG.glob("*.png"))
    all_image_ids = [p.stem for p in all_images]

    # Agrupar anotaciones por image_id
    grouped = df_filt.groupby("image_id")

    n_with_annot = 0
    n_empty = 0
    n_with_vc = 0
    n_with_osteo = 0
    total_boxes = 0

    for image_id in tqdm(all_image_ids, desc="Generando .txt", ncols=100):
        lbl_path = DEST_LBL / f"{image_id}.txt"

        if image_id in grouped.groups:
            group = grouped.get_group(image_id)
            # Tomar dimensiones de la primera fila (todas iguales para misma imagen)
            img_w = float(group["image_width"].iloc[0])
            img_h = float(group["image_height"].iloc[0])

            lines = []
            has_vc = False
            has_osteo = False
            for _, row in group.iterrows():
                cls = int(row["yolo_class"])
                xmin = float(row["x_min"])
                ymin = float(row["y_min"])
                xmax = float(row["x_max"])
                ymax = float(row["y_max"])

                # Validar caja
                if xmax <= xmin or ymax <= ymin:
                    continue
                if xmin < 0 or ymin < 0 or xmax > img_w or ymax > img_h:
                    # Recortar a los bordes en lugar de descartar
                    xmin = max(0, xmin)
                    ymin = max(0, ymin)
                    xmax = min(img_w, xmax)
                    ymax = min(img_h, ymax)

                # Convertir a YOLO (cx, cy, w, h normalizados)
                cx = ((xmin + xmax) / 2) / img_w
                cy = ((ymin + ymax) / 2) / img_h
                bw = (xmax - xmin) / img_w
                bh = (ymax - ymin) / img_h

                # Sanity check
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    continue

                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                if cls == 0:
                    has_vc = True
                else:
                    has_osteo = True
                total_boxes += 1

            lbl_path.write_text("\n".join(lines), encoding="utf-8")
            if lines:
                n_with_annot += 1
                if has_vc:    n_with_vc += 1
                if has_osteo: n_with_osteo += 1
            else:
                n_empty += 1
        else:
            # Imagen normal sin anotaciones de las clases que conservamos
            lbl_path.write_text("", encoding="utf-8")
            n_empty += 1

    return {
        "n_images_total":   len(all_image_ids),
        "n_with_annot":     n_with_annot,
        "n_empty":          n_empty,
        "n_with_vc":        n_with_vc,
        "n_with_osteo":     n_with_osteo,
        "total_boxes":      total_boxes,
    }


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("PREPARAR SPLIT TEST OFICIAL EN FORMATO YOLO")
    print("=" * 70)

    if not SOURCE_PNG.exists():
        print(f"ERROR: no encuentro {SOURCE_PNG}")
        return
    if not CSV_TEST.exists():
        print(f"ERROR: no encuentro {CSV_TEST}")
        return

    n_imgs = copy_images()
    df_filt = convert_annotations()
    stats = write_yolo_labels(df_filt, n_imgs)

    # Resumen
    print("\n" + "=" * 70)
    print("RESUMEN")
    print("=" * 70)
    print(f"Imágenes totales:                  {stats['n_images_total']:,}")
    print(f"  Con anotaciones (VC u Osteo):    {stats['n_with_annot']:,}")
    print(f"    Con vertebral_collapse:        {stats['n_with_vc']:,}")
    print(f"    Con osteophytes:               {stats['n_with_osteo']:,}")
    print(f"  Sin anotaciones (.txt vacío):    {stats['n_empty']:,}")
    print(f"Cajas totales:                     {stats['total_boxes']:,}")
    print(f"\nPrevalencia de fractura en test:   "
          f"{100*stats['n_with_vc']/stats['n_images_total']:.2f}%")

    # Guardar resumen
    out_summary = PROJECT_ROOT / "outputs" / "test_dataset_summary.txt"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as f:
        f.write(f"Split TEST OFICIAL VinDr-SpineXR — preparación para evaluación\n")
        f.write(f"=" * 60 + "\n\n")
        f.write(f"Imágenes totales:                  {stats['n_images_total']:,}\n")
        f.write(f"  Con anotaciones (VC u Osteo):    {stats['n_with_annot']:,}\n")
        f.write(f"    Con vertebral_collapse:        {stats['n_with_vc']:,}\n")
        f.write(f"    Con osteophytes:               {stats['n_with_osteo']:,}\n")
        f.write(f"  Sin anotaciones (.txt vacío):    {stats['n_empty']:,}\n")
        f.write(f"Cajas totales:                     {stats['total_boxes']:,}\n")
        f.write(f"\nPrevalencia de fractura en test:   "
                f"{100*stats['n_with_vc']/stats['n_images_total']:.2f}%\n")
    print(f"\nResumen guardado en: {out_summary}")
    print(f"\nYa puedes lanzar el script de evaluación final.")


if __name__ == "__main__":
    main()
