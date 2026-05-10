"""
=============================================================================
TFM - Conversión del dataset al formato YOLO
=============================================================================

Qué hace:
  Reorganiza los datos en el formato que ultralytics/YOLO espera:

    data/yolo_dataset/
      images/train/<image_id>.png
      images/val/<image_id>.png
      labels/train/<image_id>.txt    (una línea por bbox)
      labels/val/<image_id>.txt
      dataset.yaml                    (configuración para YOLO)

  Cada .txt tiene este formato (una línea por caja):
      class_id x_center y_center width height
  Con coordenadas normalizadas a [0, 1] sobre las dimensiones de cada imagen.

  Las imágenes que NO tienen ninguna caja (puro fondo) también se copian
  pero NO se les genera .txt. YOLO lo interpreta correctamente como
  "imagen sin objetos" y las usa como negativos durante el entrenamiento.
  Esto es CLAVE: las 4.000+ imágenes 'No finding' son negativos limpios
  que ayudan al modelo a no inventarse cajas.

Paralelización:
  Las copias de archivos se hacen con ThreadPoolExecutor (I/O bound).
  Esto debería completar el proceso en 1-3 minutos en NVMe.

Idempotente: si ya existe el destino, salta. Si quieres rehacerlo desde
cero, borra primero data/yolo_dataset/.
=============================================================================
"""

from pathlib import Path
import shutil
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
DATA_DIR     = PROJECT_ROOT / "data"

PNG_SOURCE   = DATA_DIR / "images_800" / "train"
YOLO_DIR     = DATA_DIR / "yolo_dataset"

BBOXES_CSV   = DATA_DIR / "bboxes_2cls_800.csv"
TRAIN_SPLIT  = DATA_DIR / "train_split_2cls.csv"
VAL_SPLIT    = DATA_DIR / "val_split_2cls.csv"

CLASS_NAMES  = ["vertebral_collapse", "osteophytes"]   # orden = class_id

# =============================================================================
# CONVERSIÓN DE COORDENADAS
# =============================================================================
def xyxy_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    """
    Convierte de esquinas (xmin, ymin, xmax, ymax) en píxeles
    a formato YOLO: (x_center, y_center, width, height) normalizado a [0, 1].
    """
    cx = (xmin + xmax) / 2.0 / img_w
    cy = (ymin + ymax) / 2.0 / img_h
    w  = (xmax - xmin) / img_w
    h  = (ymax - ymin) / img_h
    # Clamp por si acaso (no deberían salirse, pero curamos)
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w  = max(0.0, min(1.0, w))
    h  = max(0.0, min(1.0, h))
    return cx, cy, w, h


# =============================================================================
# COPIA Y GENERACIÓN DE LABELS POR IMAGEN
# =============================================================================
def process_one_image(args):
    """Copia una imagen y genera su .txt de labels (si tiene cajas)."""
    image_id, dst_img, dst_lbl, boxes_df = args

    src = PNG_SOURCE / f"{image_id}.png"
    if not src.exists():
        return f"FAIL_no_png: {image_id}"

    # Copiar imagen si no existe
    if not dst_img.exists():
        shutil.copy2(src, dst_img)

    # Generar .txt solo si la imagen tiene cajas
    img_boxes = boxes_df[boxes_df["image_id"] == image_id]
    if len(img_boxes) > 0:
        # Tomamos las dimensiones de la imagen del propio dataframe
        h_new = int(img_boxes.iloc[0]["h_new"])
        w_new = int(img_boxes.iloc[0]["w_new"])

        lines = []
        for _, row in img_boxes.iterrows():
            cx, cy, bw, bh = xyxy_to_yolo(
                row["xmin_800"], row["ymin_800"],
                row["xmax_800"], row["ymax_800"],
                w_new, h_new,
            )
            lines.append(f"{int(row['class_id'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        dst_lbl.write_text("\n".join(lines))

    return None


def process_split(split_name: str, split_df: pd.DataFrame, bboxes_df: pd.DataFrame):
    img_dir = YOLO_DIR / "images" / split_name
    lbl_dir = YOLO_DIR / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{split_name.upper()}] {len(split_df):,} imágenes")

    # Subset de bboxes para este split
    bb_split = bboxes_df[bboxes_df["image_id"].isin(split_df["image_id"])]
    print(f"  Cajas en este split: {len(bb_split):,}")
    print(f"    - Vertebral collapse: {(bb_split['class_id']==0).sum()}")
    print(f"    - Osteophytes:        {(bb_split['class_id']==1).sum()}")

    # Tareas: una por imagen
    tasks = []
    for img_id in split_df["image_id"]:
        tasks.append((
            img_id,
            img_dir / f"{img_id}.png",
            lbl_dir / f"{img_id}.txt",
            bb_split,
        ))

    # Ejecutar con multithread (I/O bound, no CPU)
    fails = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(process_one_image, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=f"Copiando {split_name}", ncols=100):
            res = fut.result()
            if res is not None:
                fails.append(res)

    if fails:
        print(f"  AVISO: {len(fails)} fallos.")
        for f in fails[:5]:
            print(f"    {f}")

    # Conteo final
    n_imgs = len(list(img_dir.glob("*.png")))
    n_lbls = len(list(lbl_dir.glob("*.txt")))
    print(f"  Imágenes copiadas:   {n_imgs:,}")
    print(f"  Archivos .txt:       {n_lbls:,}  (resto son negativos puros)")


# =============================================================================
# DATASET.YAML
# =============================================================================
def write_dataset_yaml():
    yaml_path = YOLO_DIR / "dataset.yaml"
    content = f"""# Dataset YOLO11 - TFM Fracturas vertebrales
# Generado automáticamente

path: {YOLO_DIR.as_posix()}    # ruta absoluta del dataset
train: images/train          # ruta relativa a 'path'
val:   images/val            # ruta relativa a 'path'

# Número y nombres de clases
nc: {len(CLASS_NAMES)}
names:
"""
    for i, name in enumerate(CLASS_NAMES):
        content += f"  {i}: {name}\n"

    yaml_path.write_text(content, encoding="utf-8")
    print(f"\nGuardado: {yaml_path}")
    print(f"\nContenido:\n{content}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    # Cargar datos
    print("Cargando datos...")
    train_df = pd.read_csv(TRAIN_SPLIT)
    val_df   = pd.read_csv(VAL_SPLIT)
    bboxes   = pd.read_csv(BBOXES_CSV)
    print(f"  Train: {len(train_df):,} imágenes")
    print(f"  Val:   {len(val_df):,} imágenes")
    print(f"  Cajas (multiclase): {len(bboxes):,}")

    # Procesar splits
    process_split("train", train_df, bboxes)
    process_split("val",   val_df,   bboxes)

    # Generar dataset.yaml
    write_dataset_yaml()

    print("\n" + "=" * 70)
    print("DATASET YOLO LISTO")
    print("=" * 70)
    print(f"Ubicación: {YOLO_DIR}")
    print(f"\nPróximo paso: entrenar YOLO11m.")


if __name__ == "__main__":
    main()
