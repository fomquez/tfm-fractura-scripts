"""
=============================================================================
TFM - Entrenamiento YOLO11m para detección de fracturas vertebrales
=============================================================================
(versión 3: añadido el fix de OpenMP duplicado para Windows)

Qué hace:
  Entrena YOLO11m en el dataset de 2 clases con parámetros ajustados a
  RTX 3060 Ti, desbalance brutal, imagen médica.
=============================================================================
"""

# ¡IMPORTANTE! Estos dos imports DEBEN ir antes de torch/ultralytics.
# En Windows con conda, varias librerías traen su propia copia de OpenMP
# (libiomp5md.dll). Cuando coexisten, OMP aborta. Esta variable le dice al
# runtime que tolere la coexistencia. Es un workaround estándar, sin
# efectos prácticos negativos para nuestro uso.
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
import torch
from ultralytics import YOLO

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
DATASET_YAML = PROJECT_ROOT / "data" / "yolo_dataset" / "dataset.yaml"
WEIGHTS_INIT = PROJECT_ROOT / "models" / "yolo11m.pt"
OUT_DIR      = PROJECT_ROOT / "models"
RUN_NAME     = "yolo11m_run1"

EPOCHS    = 100
BATCH     = 8
IMGSZ     = 800
PATIENCE  = 20


def main():
    print("=" * 70)
    print("ENTRENAMIENTO YOLO11m - TFM Fracturas vertebrales")
    print("=" * 70)

    if not torch.cuda.is_available():
        print("ERROR: CUDA no disponible.")
        return
    print(f"GPU detectada: {torch.cuda.get_device_name(0)}")
    print(f"VRAM disponible: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"PyTorch: {torch.__version__}")

    if not WEIGHTS_INIT.exists():
        print(f"ERROR: no encuentro {WEIGHTS_INIT}")
        return
    if not DATASET_YAML.exists():
        print(f"ERROR: no encuentro {DATASET_YAML}")
        return

    print(f"Pesos iniciales: {WEIGHTS_INIT}")
    print(f"Dataset YAML:    {DATASET_YAML}")
    print()

    print("Cargando modelo YOLO11m con pesos preentrenados en COCO...")
    model = YOLO(str(WEIGHTS_INIT))

    print("\nLanzando entrenamiento. Esto va a tardar ~2-3 horas en tu RTX 3060 Ti.")
    print("Métricas: vigila mAP50(B) en la columna val. Es nuestra métrica primaria.\n")

    model.train(
        data=str(DATASET_YAML),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        patience=PATIENCE,
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        device=0,
        amp=True,
        workers=8,
        project=str(OUT_DIR),
        name=RUN_NAME,
        exist_ok=False,
        save=True,
        save_period=10,
        plots=True,
        # Augmentación para imagen médica
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
        degrees=10.0, translate=0.05, scale=0.2,
        shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.5,
        mosaic=0.5, mixup=0.0, copy_paste=0.0,
        cls=0.5, box=7.5, dfl=1.5,
        seed=42, verbose=True, val=True,
    )

    print("\n" + "=" * 70)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 70)
    out_run = OUT_DIR / RUN_NAME
    print(f"Resultados guardados en: {out_run}")
    print(f"  Pesos mejores: {out_run / 'weights' / 'best.pt'}")
    print(f"  Pesos último:  {out_run / 'weights' / 'last.pt'}")
    print(f"  Curvas:        {out_run / 'results.png'}")


if __name__ == "__main__":
    main()
