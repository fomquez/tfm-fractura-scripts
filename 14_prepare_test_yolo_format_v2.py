"""
=============================================================================
TFM - Preparar split TEST oficial en formato YOLO (v2)
=============================================================================

Cambio respecto a v1:
  El CSV oficial de test no contiene image_height/image_width.
  Las cajas están en píxeles del DICOM original. Por tanto leemos las
  dimensiones directamente de cada DICOM con pydicom y construimos un
  diccionario {image_id: (height, width)} antes de procesar las anotaciones.

  Las imágenes PNG en data/images_800/ están reescaladas, pero como YOLO
  usa coordenadas NORMALIZADAS, basta con conocer las dimensiones del
  espacio de coordenadas en el que están dadas las cajas (= DICOM original).
  El reescalado preserva las proporciones, así que la normalización es
  válida tanto en DICOM como en PNG.
=============================================================================
"""

import os
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
from tqdm import tqdm
import pydicom

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
SOURCE_PNG   = PROJECT_ROOT / "data" / "images_800" / "test"
DEST_IMG     = PROJECT_ROOT / "data" / "yolo_dataset" / "images" / "test"
DEST_LBL     = PROJECT_ROOT / "data" / "yolo_dataset" / "labels" / "test"

CSV_TEST     = Path(r"C:\Users\Fernando\VinDR-SpineXR\annotations\test.csv")
DICOM_TEST   = Path(r"C:\Users\Fernando\VinDR-SpineXR\test_images")

CLASS_MAPPING = {
    "Vertebral collapse": 0,
    "Osteophytes":        1,
}

DEST_IMG.mkdir(parents=True, exist_ok=True)
DEST_LBL.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. COPIAR IMÁGENES (idempotente, ya copiadas)
# =============================================================================
def copy_images():
    pngs = sorted(SOURCE_PNG.glob("*.png"))
    print(f"\nPaso 1/4: Copiando {len(pngs)} imágenes test al yolo_dataset...")
    copied = 0
    skipped = 0
    for png in tqdm(pngs, ncols=100):
        dst = DEST_IMG / png.name
        if dst.exists():
            skipped += 1
        else:
            shutil.copy2(png, dst)
            copied += 1
    print(f"  Copiadas:    {copied}")
    print(f"  Ya existían: {skipped}")
    return len(pngs)


# =============================================================================
# 2. LEER DIMENSIONES DE LOS DICOM ORIGINALES
# =============================================================================
def build_dicom_dimensions_dict(image_ids):
    """
    Para cada image_id presente en el CSV, busca el DICOM correspondiente
    y devuelve un dict {image_id: (height, width)}.
    Los DICOM en VinDr están organizados en carpetas: study_id/image_id.dicom
    pero a veces están todos en plano. Cubrimos ambos casos.
    """
    print(f"\nPaso 2/4: Leyendo dimensiones de DICOM originales...")
    print(f"  Buscando en: {DICOM_TEST}")

    dims = {}

    # Estrategia 1: estructura plana (todos los .dicom en DICOM_TEST/)
    flat_dicoms = list(DICOM_TEST.glob("*.dicom")) + list(DICOM_TEST.glob("*.dcm"))

    # Estrategia 2: estructura jerárquica (study_id/image_id.dicom)
    nested_dicoms = list(DICOM_TEST.glob("**/*.dicom")) + list(DICOM_TEST.glob("**/*.dcm"))

    # Tomar la lista que tenga más archivos
    all_dicoms = nested_dicoms if len(nested_dicoms) >= len(flat_dicoms) else flat_dicoms
    print(f"  DICOMs encontrados:        {len(all_dicoms):,}")

    if len(all_dicoms) == 0:
        # Probar otra extensión
        all_dicoms = list(DICOM_TEST.glob("**/*"))
        all_dicoms = [p for p in all_dicoms if p.is_file()]
        print(f"  AVISO: ningún .dicom o .dcm. Encontrados otros archivos: {len(all_dicoms):,}")
        if len(all_dicoms) > 0:
            print(f"  Primer archivo (ejemplo):  {all_dicoms[0].name}")

    print(f"  Leyendo metadatos (Rows, Columns)...")
    failed = 0
    for dcm_path in tqdm(all_dicoms, ncols=100):
        image_id = dcm_path.stem  # nombre sin extensión
        try:
            # Leer solo el header DICOM, no los píxeles (mucho más rápido)
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            h = int(ds.Rows)
            w = int(ds.Columns)
            dims[image_id] = (h, w)
        except Exception as e:
            failed += 1
            if failed <= 3:
                print(f"  Fallo leyendo {dcm_path.name}: {e}")

    print(f"  Dimensiones obtenidas:     {len(dims):,}")
    if failed > 0:
        print(f"  Fallidos:                  {failed:,}")

    # Verificar cobertura de los image_ids del CSV
    missing = [iid for iid in image_ids if iid not in dims]
    if missing:
        print(f"  AVISO: {len(missing)} image_ids del CSV no tienen DICOM correspondiente.")
        print(f"    Ejemplos: {missing[:3]}")

    return dims


# =============================================================================
# 3. CONVERTIR ANOTACIONES A FORMATO YOLO
# =============================================================================
def convert_annotations(dims):
    print(f"\nPaso 3/4: Procesando anotaciones del CSV...")
    df = pd.read_csv(CSV_TEST)
    print(f"  Filas en CSV:                {len(df):,}")
    print(f"  Imágenes únicas (image_id):  {df['image_id'].nunique():,}")

    counts = df["lesion_type"].value_counts()
    print("\n  Distribución de clases:")
    for cls_name, n in counts.items():
        marker = "  → CONSERVAR" if cls_name in CLASS_MAPPING else ""
        print(f"    {cls_name:30s}  {n:>6,}{marker}")

    # Filtrar
    df_filt = df[df["lesion_type"].isin(CLASS_MAPPING.keys())].copy()
    df_filt["yolo_class"] = df_filt["lesion_type"].map(CLASS_MAPPING)
    print(f"\n  Anotaciones filtradas:       {len(df_filt):,}")

    # Eliminar filas con coordenadas NaN
    n_before = len(df_filt)
    df_filt = df_filt.dropna(subset=["xmin", "ymin", "xmax", "ymax"])
    if n_before > len(df_filt):
        print(f"  Eliminadas con NaN:          {n_before - len(df_filt)}")

    # Añadir dimensiones desde el dict
    df_filt["image_height"] = df_filt["image_id"].map(lambda iid: dims.get(iid, (None, None))[0])
    df_filt["image_width"]  = df_filt["image_id"].map(lambda iid: dims.get(iid, (None, None))[1])

    # Eliminar filas sin dimensiones (image_id que no tenía DICOM)
    n_before = len(df_filt)
    df_filt = df_filt.dropna(subset=["image_height", "image_width"])
    if n_before > len(df_filt):
        print(f"  Eliminadas sin dimensiones:  {n_before - len(df_filt)}")

    print(f"\n  Anotaciones finales:         {len(df_filt):,}")
    print(f"  Imágenes con vertebral_collapse: "
          f"{df_filt[df_filt['yolo_class']==0]['image_id'].nunique()}")
    print(f"  Imágenes con osteophytes:        "
          f"{df_filt[df_filt['yolo_class']==1]['image_id'].nunique()}")

    return df_filt


# =============================================================================
# 4. ESCRIBIR ARCHIVOS .txt
# =============================================================================
def write_yolo_labels(df_filt):
    print(f"\nPaso 4/4: Escribiendo archivos .txt en formato YOLO...")
    all_images = sorted(DEST_IMG.glob("*.png"))
    all_image_ids = [p.stem for p in all_images]

    grouped = df_filt.groupby("image_id")

    n_with_annot = 0
    n_empty = 0
    n_with_vc = 0
    n_with_osteo = 0
    total_boxes = 0
    boxes_skipped = 0

    for image_id in tqdm(all_image_ids, desc="Generando .txt", ncols=100):
        lbl_path = DEST_LBL / f"{image_id}.txt"

        if image_id in grouped.groups:
            group = grouped.get_group(image_id)
            img_w = float(group["image_width"].iloc[0])
            img_h = float(group["image_height"].iloc[0])

            lines = []
            has_vc = False
            has_osteo = False
            for _, row in group.iterrows():
                cls = int(row["yolo_class"])
                xmin = float(row["xmin"])
                ymin = float(row["ymin"])
                xmax = float(row["xmax"])
                ymax = float(row["ymax"])

                if xmax <= xmin or ymax <= ymin:
                    boxes_skipped += 1
                    continue
                xmin = max(0, xmin)
                ymin = max(0, ymin)
                xmax = min(img_w, xmax)
                ymax = min(img_h, ymax)

                cx = ((xmin + xmax) / 2) / img_w
                cy = ((ymin + ymax) / 2) / img_h
                bw = (xmax - xmin) / img_w
                bh = (ymax - ymin) / img_h

                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    boxes_skipped += 1
                    continue

                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                if cls == 0: has_vc = True
                else:        has_osteo = True
                total_boxes += 1

            lbl_path.write_text("\n".join(lines), encoding="utf-8")
            if lines:
                n_with_annot += 1
                if has_vc:    n_with_vc += 1
                if has_osteo: n_with_osteo += 1
            else:
                n_empty += 1
        else:
            lbl_path.write_text("", encoding="utf-8")
            n_empty += 1

    return {
        "n_images_total":   len(all_image_ids),
        "n_with_annot":     n_with_annot,
        "n_empty":          n_empty,
        "n_with_vc":        n_with_vc,
        "n_with_osteo":     n_with_osteo,
        "total_boxes":      total_boxes,
        "boxes_skipped":    boxes_skipped,
    }


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("PREPARAR SPLIT TEST OFICIAL EN FORMATO YOLO (v2)")
    print("=" * 70)

    if not SOURCE_PNG.exists():
        print(f"ERROR: no encuentro {SOURCE_PNG}")
        return
    if not CSV_TEST.exists():
        print(f"ERROR: no encuentro {CSV_TEST}")
        return
    if not DICOM_TEST.exists():
        print(f"ERROR: no encuentro {DICOM_TEST}")
        return

    # 1. Copiar
    copy_images()

    # 2. Leer image_ids del CSV y luego dimensiones DICOM
    df_csv = pd.read_csv(CSV_TEST)
    image_ids = sorted(df_csv["image_id"].unique())
    dims = build_dicom_dimensions_dict(image_ids)

    # 3. Filtrar anotaciones
    df_filt = convert_annotations(dims)

    # 4. Escribir .txt
    stats = write_yolo_labels(df_filt)

    print("\n" + "=" * 70)
    print("RESUMEN")
    print("=" * 70)
    print(f"Imágenes totales:                  {stats['n_images_total']:,}")
    print(f"  Con anotaciones (VC u Osteo):    {stats['n_with_annot']:,}")
    print(f"    Con vertebral_collapse:        {stats['n_with_vc']:,}")
    print(f"    Con osteophytes:               {stats['n_with_osteo']:,}")
    print(f"  Sin anotaciones (.txt vacío):    {stats['n_empty']:,}")
    print(f"Cajas totales:                     {stats['total_boxes']:,}")
    if stats['boxes_skipped'] > 0:
        print(f"Cajas inválidas descartadas:       {stats['boxes_skipped']}")
    print(f"\nPrevalencia de fractura en test:   "
          f"{100*stats['n_with_vc']/stats['n_images_total']:.2f}%")

    out_summary = PROJECT_ROOT / "outputs" / "test_dataset_summary.txt"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as f:
        f.write("Split TEST OFICIAL VinDr-SpineXR\n")
        f.write("=" * 60 + "\n\n")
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
