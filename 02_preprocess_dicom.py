"""
=============================================================================
TFM - Detección de fracturas vertebrales por fragilidad
Fase 1 (versión paralela): Preprocesado DICOM -> PNG
=============================================================================

Igual que la versión anterior pero usando multiprocessing.Pool para
descomprimir y procesar varias DICOM en paralelo. Aprovecha tus 8 núcleos
físicos (16 hilos lógicos) del i7-10700KF.

Velocidad esperada en tu equipo:
  - Versión single-thread: ~2 it/s -> ~90 min
  - Versión paralela (8 workers): ~15-20 it/s -> ~12-15 min

Es resumible: si paras y relanzas, salta las imágenes que ya existen.
Funciona en Windows (importante: el `if __name__ == '__main__'` es obligatorio
para que multiprocessing arranque bien en Windows).
=============================================================================
"""

import os
import sys
from pathlib import Path
import warnings
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import cv2
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning, module="pydicom")

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
DICOM_ROOT   = Path(r"C:\Users\Fernando\VinDR-SpineXR")

DATA_DIR     = PROJECT_ROOT / "data"
IMG_OUT_DIR  = DATA_DIR / "images_800"
TRAIN_OUT    = IMG_OUT_DIR / "train"
TEST_OUT     = IMG_OUT_DIR / "test"

TARGET_LONG_SIDE = 800

# Workers: usamos 8, que es el número de núcleos físicos del 10700KF.
# No subir a 16 (núcleos lógicos) porque pylibjpeg ya hace algo de paralelismo
# interno y saturarías. 8 es el sweet spot.
N_WORKERS = 8

# =============================================================================
# FUNCIONES DE PROCESADO (idénticas a la versión anterior)
# =============================================================================

def dicom_to_array(dicom_path: Path) -> np.ndarray:
    ds = pydicom.dcmread(str(dicom_path))
    arr = ds.pixel_array.astype(np.float32)

    try:
        arr = apply_voi_lut(arr, ds, prefer_lut=True)
    except Exception:
        pass

    photometric = str(ds.get("PhotometricInterpretation", "")).upper().strip()
    if photometric == "MONOCHROME1":
        arr = arr.max() - arr

    p1, p99 = np.percentile(arr, [1, 99])
    if p99 - p1 < 1e-6:
        return None
    arr = np.clip(arr, p1, p99)
    arr = (arr - p1) / (p99 - p1)
    arr = (arr * 255.0).astype(np.uint8)

    return arr


def resize_keeping_aspect(img: np.ndarray, target_long: int):
    h, w = img.shape[:2]
    if h >= w:
        scale = target_long / h
        new_h, new_w = target_long, int(round(w * scale))
    else:
        scale = target_long / w
        new_w, new_h = target_long, int(round(h * scale))
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img_resized, scale


def process_one(args):
    """
    Procesa una DICOM. Recibe (dicom_path, out_path) como tupla porque Pool.imap
    pasa un solo argumento por llamada.

    Devuelve un dict con metadatos (o con error si falla). NUNCA lanza excepción
    para no romper el Pool entero.
    """
    dicom_path, out_path = args

    # Si ya existe (re-ejecución), saltamos pero registramos metadatos básicos
    if out_path.exists():
        try:
            img = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return {
                    "image_id": dicom_path.stem,
                    "h_orig": None, "w_orig": None,
                    "h_new":  img.shape[0], "w_new": img.shape[1],
                    "scale":  None,
                    "skipped": True,
                    "error": None,
                }
        except Exception:
            pass  # si la PNG está corrupta, la reprocesamos

    try:
        arr = dicom_to_array(dicom_path)
        if arr is None:
            return {"image_id": dicom_path.stem, "error": "constant_image"}

        h_orig, w_orig = arr.shape
        arr_resized, scale = resize_keeping_aspect(arr, TARGET_LONG_SIDE)
        h_new, w_new = arr_resized.shape

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), arr_resized)

        return {
            "image_id": dicom_path.stem,
            "h_orig": h_orig, "w_orig": w_orig,
            "h_new": h_new,   "w_new": w_new,
            "scale": scale,
            "skipped": False,
            "error": None,
        }
    except Exception as e:
        return {
            "image_id": dicom_path.stem,
            "error": f"{type(e).__name__}: {e}",
        }


def process_split_parallel(dicom_dir: Path, out_dir: Path,
                           split_name: str, n_workers: int):
    dicom_files = sorted(dicom_dir.glob("*.dicom"))
    print(f"\n[{split_name.upper()}] {len(dicom_files):,} archivos en {dicom_dir}")
    print(f"  Workers: {n_workers}")

    # Preparamos los argumentos como tuplas (dicom_path, out_path)
    tasks = [(d, out_dir / f"{d.stem}.png") for d in dicom_files]

    metadata = []
    failed = []

    # Pool.imap_unordered es más rápido que imap porque no tiene que mantener
    # el orden de entrada. Para nuestros fines da igual el orden.
    with Pool(processes=n_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(process_one, tasks, chunksize=4),
            total=len(tasks),
            desc=f"Procesando {split_name}",
            ncols=100,
        ):
            if result.get("error"):
                failed.append(f"{result['image_id']} -> {result['error']}")
            else:
                metadata.append(result)

    return metadata, failed


def rescale_bboxes(bbox_csv: Path, meta_df: pd.DataFrame, out_path: Path):
    bb = pd.read_csv(bbox_csv)
    print(f"\nReescalando {len(bb)} bounding boxes ({bbox_csv.name})...")

    merged = bb.merge(
        meta_df[["image_id", "scale", "h_new", "w_new"]],
        on="image_id", how="left",
    )

    sin_meta = merged["scale"].isna().sum()
    if sin_meta > 0:
        print(f"  AVISO: {sin_meta} cajas sin metadatos.")
        merged = merged.dropna(subset=["scale"])

    for col in ["xmin", "ymin", "xmax", "ymax"]:
        merged[f"{col}_800"] = (merged[col] * merged["scale"]).round().astype(int)

    merged["box_w_800"] = merged["xmax_800"] - merged["xmin_800"]
    merged["box_h_800"] = merged["ymax_800"] - merged["ymin_800"]

    bad = (merged["box_w_800"] <= 0) | (merged["box_h_800"] <= 0)
    if bad.sum() > 0:
        print(f"  AVISO: {bad.sum()} cajas degeneradas (descartadas).")
        merged = merged[~bad]

    merged.to_csv(out_path, index=False)
    print(f"  Guardado: {out_path}  ({len(merged)} cajas)")
    print(f"  Tamaño medio tras escalar: "
          f"{merged['box_w_800'].mean():.0f} x {merged['box_h_800'].mean():.0f} px")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(f"CPUs disponibles: {cpu_count()}, usando {N_WORKERS} workers")

    TRAIN_OUT.mkdir(parents=True, exist_ok=True)
    TEST_OUT.mkdir(parents=True, exist_ok=True)

    # Train
    train_meta, train_failed = process_split_parallel(
        DICOM_ROOT / "train_images", TRAIN_OUT, "train", N_WORKERS
    )

    # Test
    test_meta, test_failed = process_split_parallel(
        DICOM_ROOT / "test_images", TEST_OUT, "test", N_WORKERS
    )

    all_meta = train_meta + test_meta
    meta_df = pd.DataFrame(all_meta)
    meta_df.to_csv(DATA_DIR / "image_meta_800.csv", index=False)
    print(f"\nMetadatos: {DATA_DIR / 'image_meta_800.csv'} ({len(meta_df)} filas)")

    all_failed = train_failed + test_failed
    if all_failed:
        with open(DATA_DIR / "problematic_files.csv", "w", encoding="utf-8") as f:
            for line in all_failed:
                f.write(line + "\n")
        print(f"\nAVISO: {len(all_failed)} archivos problemáticos.")

    # Reescalar cajas
    bbox_csv = DATA_DIR / "vc_bboxes.csv"
    if bbox_csv.exists():
        rescale_bboxes(bbox_csv, meta_df, DATA_DIR / "vc_bboxes_800.csv")
    else:
        print(f"\nAVISO: no encontré {bbox_csv}.")

    print("\n" + "=" * 70)
    print("FASE 1 COMPLETADA")
    print("=" * 70)
    print(f"Train: {len(train_meta):,} PNG en {TRAIN_OUT}")
    print(f"Test:  {len(test_meta):,} PNG en {TEST_OUT}")


# IMPORTANTE en Windows: esto es OBLIGATORIO con multiprocessing.
# Sin esto, el Pool entra en bucle infinito creando subprocesos.
if __name__ == "__main__":
    main()
