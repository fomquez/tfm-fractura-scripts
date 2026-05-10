"""
=============================================================================
TFM - Análisis cualitativo de FALSOS NEGATIVOS de YOLO11m en test oficial
=============================================================================

Qué hace:
  1. Identifica las imágenes test donde YOLO11m falló (true_label=1, predicción
     por debajo del umbral de Youden 0.0035).
  2. Para cada FN, genera una figura con tres paneles:
       - Panel izquierdo: imagen original con bbox real superpuesta (verde).
       - Panel central: imagen con TODAS las predicciones de YOLO superpuestas,
         con su confianza (incluso las que están por debajo del umbral).
       - Panel derecho: información clínica para tu análisis (image_id,
         probabilidad asignada, número de cajas reales, dimensiones).
  3. Genera una tabla CSV con todos los FN para que tú anotes manualmente
     tu valoración clínica.

Salidas en outputs/false_negatives_analysis/:
  fn_summary.csv                CSV con info de los FN
  fn_annotation_template.csv    Template para que tú anotes características
  fn_image_<N>.png              Una figura por cada FN
  fn_montage.png                Composición de todos los FN en una sola figura
=============================================================================
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from tqdm import tqdm
from ultralytics import YOLO

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
WEIGHTS      = PROJECT_ROOT / "models" / "yolo11m_run1" / "weights" / "best.pt"
TEST_IMAGES  = PROJECT_ROOT / "data" / "yolo_dataset" / "images" / "test"
TEST_LABELS  = PROJECT_ROOT / "data" / "yolo_dataset" / "labels" / "test"
PRED_CSV     = PROJECT_ROOT / "outputs" / "test_final_vindr" / "yolo_test_predictions.csv"
OUT_DIR      = PROJECT_ROOT / "outputs" / "false_negatives_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

YOUDEN_THR = 0.0035
CLASS_VC   = 0


# =============================================================================
# 1. IDENTIFICAR LOS FALSOS NEGATIVOS
# =============================================================================
def identify_false_negatives():
    """
    Lee las predicciones de YOLO en test y los labels reales.
    Devuelve un DataFrame con las imágenes que son FN al umbral de Youden.
    """
    print("Identificando falsos negativos...")

    # Predicciones
    df_pred = pd.read_csv(PRED_CSV)

    # Labels reales: leer cada .txt
    rows = []
    for img_path in sorted(TEST_IMAGES.glob("*.png")):
        image_id = img_path.stem
        lbl_path = TEST_LABELS / f"{image_id}.txt"
        n_true_vc = 0
        true_boxes = []
        if lbl_path.exists():
            txt = lbl_path.read_text().strip()
            if txt:
                for line in txt.splitlines():
                    parts = line.split()
                    if len(parts) == 5 and int(parts[0]) == CLASS_VC:
                        n_true_vc += 1
                        true_boxes.append([float(p) for p in parts[1:]])
        rows.append({
            "image_id":   image_id,
            "n_true_vc":  n_true_vc,
            "true_boxes": true_boxes,
        })
    df_truth = pd.DataFrame(rows)

    # Merge
    merged = df_truth.merge(df_pred, on="image_id")

    # FN: tiene fractura real + predicción por debajo del umbral
    fn = merged[(merged["n_true_vc"] > 0) & (merged["pred_prob"] < YOUDEN_THR)].copy()
    print(f"  Fracturas reales en test:  {(merged['n_true_vc'] > 0).sum()}")
    print(f"  Falsos negativos:          {len(fn)}")

    return fn


# =============================================================================
# 2. INFERENCIA COMPLETA SOBRE LOS FN
# =============================================================================
def get_all_predictions(model, image_paths):
    """
    Para cada imagen, devuelve TODAS las predicciones (cualquier clase, cualquier
    confianza) para mostrarlas visualmente con superposición.
    """
    print(f"\nObteniendo predicciones detalladas para {len(image_paths)} FN...")
    results_all = {}
    for img_path in tqdm(image_paths, ncols=100):
        results = model.predict(
            source=str(img_path),
            conf=0.001, iou=0.5, imgsz=800,
            device=0, verbose=False, half=True,
        )
        r = results[0]
        cls   = r.boxes.cls.cpu().numpy() if len(r.boxes) > 0 else np.array([])
        conf  = r.boxes.conf.cpu().numpy() if len(r.boxes) > 0 else np.array([])
        boxes_xywhn = r.boxes.xywhn.cpu().numpy() if len(r.boxes) > 0 else np.array([])
        results_all[img_path.stem] = {
            "cls":   cls,
            "conf":  conf,
            "boxes": boxes_xywhn,    # formato YOLO normalizado
        }
    return results_all


# =============================================================================
# 3. VISUALIZACIÓN POR IMAGEN
# =============================================================================
def yolo_to_xyxy(box_yolo, w, h):
    """Convierte caja YOLO (cx, cy, bw, bh normalizados) a (xmin, ymin, xmax, ymax) en px."""
    cx, cy, bw, bh = box_yolo
    xmin = (cx - bw/2) * w
    ymin = (cy - bh/2) * h
    xmax = (cx + bw/2) * w
    ymax = (cy + bh/2) * h
    return xmin, ymin, xmax, ymax


def draw_fn_image(image_id, true_boxes, predictions, pred_prob_max, out_path):
    """
    Dibuja la imagen del FN con tres paneles:
      1) Imagen + caja real (verde) (lo que el modelo TENÍA que detectar)
      2) Imagen + todas las predicciones del modelo (en gradiente de color por confianza)
      3) Texto con metadatos
    """
    img_path = TEST_IMAGES / f"{image_id}.png"
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img.ndim == 3:
        img = img[:, :, 0]   # tomar primer canal sin convertir
    h, w = img.shape

    fig, axes = plt.subplots(1, 3, figsize=(18, 7),
                              gridspec_kw={"width_ratios": [1, 1, 0.8]})

    # Panel 1: imagen + caja real
    axes[0].imshow(img, cmap="gray")
    for box in true_boxes:
        xmin, ymin, xmax, ymax = yolo_to_xyxy(box, w, h)
        rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                                  linewidth=2.5, edgecolor="lime", facecolor="none")
        axes[0].add_patch(rect)
        axes[0].text(xmin, ymin - 8, "FRACTURA REAL",
                     color="lime", fontsize=11, fontweight="bold",
                     bbox=dict(facecolor="black", alpha=0.6, pad=2))
    axes[0].set_title("Anotación verdadera (ground truth)", fontsize=12)
    axes[0].axis("off")

    # Panel 2: imagen + predicciones del modelo
    axes[1].imshow(img, cmap="gray")
    n_preds_vc = 0
    if len(predictions["cls"]) > 0:
        # Filtrar solo predicciones de fractura
        mask_vc = predictions["cls"] == CLASS_VC
        for box, conf in zip(predictions["boxes"][mask_vc], predictions["conf"][mask_vc]):
            xmin, ymin, xmax, ymax = yolo_to_xyxy(box, w, h)
            # Color del rojo claro (alta confianza) al gris oscuro (baja confianza)
            color = plt.cm.Reds(min(0.3 + conf*2, 1.0))
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                                      linewidth=1.5, edgecolor=color, facecolor="none")
            axes[1].add_patch(rect)
            axes[1].text(xmin, ymin - 5, f"VC {conf:.3f}",
                         color=color, fontsize=8, fontweight="bold")
            n_preds_vc += 1

        # También mostrar predicciones de osteofitos en azul tenue, por contexto
        mask_osteo = predictions["cls"] == 1
        for box, conf in zip(predictions["boxes"][mask_osteo], predictions["conf"][mask_osteo]):
            if conf < 0.3:
                continue   # solo mostrar osteofitos de confianza alta para no saturar
            xmin, ymin, xmax, ymax = yolo_to_xyxy(box, w, h)
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                                      linewidth=0.8, edgecolor="cyan",
                                      facecolor="none", linestyle=":")
            axes[1].add_patch(rect)

    title_pred = f"Predicciones YOLO11m ({n_preds_vc} cajas de fractura)"
    if n_preds_vc == 0:
        title_pred += " ← NINGUNA detectada"
    axes[1].set_title(title_pred, fontsize=12)
    axes[1].axis("off")

    # Panel 3: información para análisis
    axes[2].axis("off")
    info_text = [
        f"image_id: {image_id}",
        f"",
        f"GROUND TRUTH",
        f"  Cajas de fractura reales: {len(true_boxes)}",
        f"  Dimensiones: {w} × {h} px",
        f"",
        f"PREDICCIÓN YOLO",
        f"  Probabilidad asignada: {pred_prob_max:.4f}",
        f"  Umbral Youden: {YOUDEN_THR}",
        f"  Resultado: FALSO NEGATIVO",
        f"  Total cajas predichas (todas): {len(predictions['cls'])}",
        f"  Cajas de fractura predichas: {n_preds_vc}",
        f"",
        f"INTERPRETACIÓN",
        f"Esta fractura no fue detectada con",
        f"confianza suficiente. Posibles causas:",
        f"  • Fractura sutil (Genant 1)",
        f"  • Localización inusual",
        f"  • Calidad de imagen comprometida",
        f"  • Coexistencia con otras lesiones",
        f"  • Variante anatómica",
        f"",
        f"ANÁLISIS CLÍNICO PENDIENTE",
        f"  Revisar el caso y completar la",
        f"  hoja de anotación.",
    ]
    axes[2].text(0.05, 0.98, "\n".join(info_text),
                 transform=axes[2].transAxes,
                 verticalalignment="top",
                 fontfamily="monospace", fontsize=10)

    fig.suptitle(f"Análisis de FALSO NEGATIVO — {image_id}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_montage(fn_data, out_path):
    """Una figura única con todos los FN en cuadrícula, para visión global."""
    n = len(fn_data)
    if n == 0:
        return
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7*cols, 7*rows))
    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes).flatten()

    for ax, item in zip(axes, fn_data):
        image_id   = item["image_id"]
        true_boxes = item["true_boxes"]
        pred_prob  = item["pred_prob"]
        img = cv2.imread(str(TEST_IMAGES / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        if img.ndim == 3:
            img = img[:, :, 0]
        h, w = img.shape
        ax.imshow(img, cmap="gray")
        for box in true_boxes:
            xmin, ymin, xmax, ymax = yolo_to_xyxy(box, w, h)
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                                      linewidth=2.5, edgecolor="lime", facecolor="none")
            ax.add_patch(rect)
        ax.set_title(f"{image_id}\nProb: {pred_prob:.4f}", fontsize=10)
        ax.axis("off")

    # Ocultar ejes vacíos sobrantes
    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"Falsos negativos de YOLO11m en test ({n} casos)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path}")


# =============================================================================
# 4. TEMPLATE DE ANOTACIÓN CLÍNICA
# =============================================================================
def write_annotation_template(fn_data, out_path):
    rows = []
    for item in fn_data:
        rows.append({
            "image_id":            item["image_id"],
            "n_fracturas_reales":  len(item["true_boxes"]),
            "prob_modelo":         round(item["pred_prob"], 4),
            "Genant_grado":        "",   # 0/1/2/3 — para Fernando
            "Localizacion":        "",   # T11/T12/L1/L2/L3/L4
            "Morfologia":          "",   # cuña / bicóncava / aplastamiento
            "Coexistencia_osteofitos": "",   # sí/no
            "Calidad_imagen":      "",   # buena / aceptable / pobre
            "Hipotesis_fallo":     "",   # texto libre
            "Notas_clinicas":      "",   # texto libre
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  Guardado: {out_path}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("ANÁLISIS DE FALSOS NEGATIVOS — YOLO11m en test oficial")
    print("=" * 70)

    # 1. Identificar FN
    fn_df = identify_false_negatives()
    if len(fn_df) == 0:
        print("\nNo hay falsos negativos. Tu modelo es perfecto. Felicidades.")
        return

    # 2. Predicciones detalladas
    model = YOLO(str(WEIGHTS))
    fn_image_paths = [TEST_IMAGES / f"{iid}.png" for iid in fn_df["image_id"]]
    predictions = get_all_predictions(model, fn_image_paths)

    # 3. Construir lista de datos para visualización
    print(f"\nGenerando figuras de cada FN...")
    fn_data = []
    for _, row in fn_df.iterrows():
        item = {
            "image_id":   row["image_id"],
            "true_boxes": row["true_boxes"],
            "pred_prob":  row["pred_prob"],
        }
        fn_data.append(item)

        out_path = OUT_DIR / f"fn_{row['image_id']}.png"
        draw_fn_image(
            image_id=row["image_id"],
            true_boxes=row["true_boxes"],
            predictions=predictions[row["image_id"]],
            pred_prob_max=row["pred_prob"],
            out_path=out_path,
        )
        print(f"  Guardado: {out_path}")

    # 4. Montage
    print(f"\nGenerando montage global...")
    draw_montage(fn_data, OUT_DIR / "fn_montage.png")

    # 5. Resumen CSV
    summary = []
    for item in fn_data:
        summary.append({
            "image_id":           item["image_id"],
            "n_fracturas_reales": len(item["true_boxes"]),
            "prob_modelo":        round(item["pred_prob"], 4),
            "umbral_youden":      YOUDEN_THR,
        })
    pd.DataFrame(summary).to_csv(OUT_DIR / "fn_summary.csv", index=False)
    print(f"\n  Guardado: {OUT_DIR / 'fn_summary.csv'}")

    # 6. Template de anotación clínica
    write_annotation_template(fn_data, OUT_DIR / "fn_annotation_template.csv")

    # =========================================================================
    # RESUMEN FINAL
    # =========================================================================
    print("\n" + "=" * 70)
    print("RESUMEN")
    print("=" * 70)
    print(f"Total FN identificados:   {len(fn_data)}")
    print(f"Archivos generados:")
    print(f"  - 1 figura por FN (con caja real + predicciones)")
    print(f"  - 1 montage con todos los FN")
    print(f"  - fn_summary.csv (resumen automático)")
    print(f"  - fn_annotation_template.csv (template para tu análisis clínico)")
    print(f"\nUbicación: {OUT_DIR}")
    print(f"\nPaso siguiente:")
    print(f"  1. Abre cada figura fn_<image_id>.png")
    print(f"  2. Inspecciona la fractura con tu ojo clínico")
    print(f"  3. Completa fn_annotation_template.csv con tu análisis")
    print(f"  4. Comparte el CSV completado para discutir hallazgos")


if __name__ == "__main__":
    main()
