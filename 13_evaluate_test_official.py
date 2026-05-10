"""
=============================================================================
TFM - Evaluación FINAL sobre conjunto test oficial de VinDr-SpineXR
=============================================================================

ATENCIÓN — PRINCIPIO METODOLÓGICO:
  Este script se ejecuta UNA SOLA VEZ. El conjunto test oficial (2.077 imágenes)
  ha permanecido completamente blindado durante todo el proyecto. Cualquier
  modificación posterior del modelo basada en estos resultados invalidaría
  el principio de generalización.

Qué hace:
  1. Aplica YOLO11m y Faster R-CNN sobre las 2.077 imágenes del test oficial.
  2. Calcula a NIVEL DE IMAGEN: AUROC, AP, sensibilidad, especificidad, PPV, NPV.
  3. Usa los umbrales de Youden APRENDIDOS EN VAL (no recalibrados):
        YOLO:         0.0035
        Faster R-CNN: 0.1231
     Esto es deliberado: queremos saber cómo rinde el modelo en producción
     con un umbral que ya fijamos previamente, no en condiciones idealizadas.
  4. Genera curvas ROC/PR superpuestas comparables con las de val.
  5. Genera tabla de comparación FINAL para el TFM.

Diferencia respecto al script de val:
  - El umbral de Youden NO se recalibra. Usamos el de val.
  - Reportamos también lo que SERÍA el umbral de Youden en test (información,
    no se usa para tomar decisiones), para ver cuánto se desvía.

Salidas en outputs/test_final_vindr/:
  yolo_test_predictions.csv
  frcnn_test_predictions.csv
  test_metrics_summary.json
  test_metrics_summary.txt
  test_roc_comparison.png
  test_pr_comparison.png
  test_results_table.csv
=============================================================================
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix
)
from tqdm import tqdm
import torch
import cv2
from ultralytics import YOLO
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.v2 import functional as TVF

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")

# Pesos
YOLO_WEIGHTS  = PROJECT_ROOT / "models" / "yolo11m_run1"      / "weights" / "best.pt"
FRCNN_WEIGHTS = PROJECT_ROOT / "models" / "faster_rcnn_run1"  / "best.pt"

# Imágenes y labels: utilizamos el conjunto TEST OFICIAL DE VinDr (no el val)
# Estas son las imágenes en data/yolo_dataset/images/test
TEST_IMAGES = PROJECT_ROOT / "data" / "yolo_dataset" / "images" / "test"
TEST_LABELS = PROJECT_ROOT / "data" / "yolo_dataset" / "labels" / "test"

OUT_DIR = PROJECT_ROOT / "outputs" / "test_final_vindr"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Umbrales aprendidos en VAL — NO se modifican aquí
YOLO_YOUDEN_THR  = 0.0035
FRCNN_YOUDEN_THR = 0.1231

# Class IDs
CLASS_VC_YOLO        = 0   # en archivo .txt YOLO
CLASS_VC_TORCHVISION = 1   # en torchvision (1 = vertebral_collapse, 2 = osteophytes)
NUM_CLASSES = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_BOOTSTRAP = 1000
SEED = 42

STYLES = {
    "YOLO11m":      {"color": "#2563eb", "linewidth": 2.5},
    "Faster R-CNN": {"color": "#dc2626", "linewidth": 2.5},
}


# =============================================================================
# UTILIDADES
# =============================================================================
def metrics_at_threshold(y_true, y_score, thr):
    y_pred = (y_score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1   = 2 * (ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0.0
    return {
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "sensitivity": sens, "specificity": spec,
        "PPV": ppv, "NPV": npv, "F1": f1,
        "Youden": sens + spec - 1,
    }


def bootstrap_ci(y_true, y_score, metric_fn, n=N_BOOTSTRAP, seed=SEED):
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    values = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n_samples:
            continue
        try:
            values.append(metric_fn(y_true[idx], y_score[idx]))
        except Exception:
            continue
    values = np.array(values)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), float(np.mean(values))


def get_true_labels(images):
    """Para cada imagen, busca su .txt y devuelve true_label binario."""
    rows = []
    for img_path in images:
        image_id = img_path.stem
        label_path = TEST_LABELS / f"{image_id}.txt"
        true_label = 0
        n_true_vc = 0
        if label_path.exists():
            txt = label_path.read_text().strip()
            if txt:
                classes = [int(line.split()[0]) for line in txt.splitlines() if line.strip()]
                n_true_vc = sum(1 for c in classes if c == CLASS_VC_YOLO)
                if n_true_vc > 0:
                    true_label = 1
        rows.append({
            "image_id":   image_id,
            "true_label": true_label,
            "n_true_vc":  n_true_vc,
        })
    return pd.DataFrame(rows)


# =============================================================================
# INFERENCIA YOLO11m
# =============================================================================
def run_yolo(images):
    print("\n" + "=" * 50)
    print("INFERENCIA — YOLO11m sobre test oficial")
    print("=" * 50)
    model = YOLO(str(YOLO_WEIGHTS))

    rows = []
    BATCH = 16
    for i in tqdm(range(0, len(images), BATCH), desc="YOLO inference", ncols=100):
        batch = [str(p) for p in images[i:i+BATCH]]
        results = model.predict(
            source=batch, conf=0.001, iou=0.5,
            imgsz=800, device=0, verbose=False, half=True,
        )
        for img_path, r in zip(batch, results):
            cls = r.boxes.cls.cpu().numpy() if len(r.boxes) > 0 else np.array([])
            conf = r.boxes.conf.cpu().numpy() if len(r.boxes) > 0 else np.array([])
            vc_confs = conf[cls == CLASS_VC_YOLO] if len(cls) > 0 else np.array([])
            pred_prob = float(vc_confs.max()) if len(vc_confs) > 0 else 0.0
            rows.append({
                "image_id":  Path(img_path).stem,
                "pred_prob": pred_prob,
            })
    return pd.DataFrame(rows)


# =============================================================================
# INFERENCIA Faster R-CNN
# =============================================================================
@torch.no_grad()
def run_faster_rcnn(images):
    print("\n" + "=" * 50)
    print("INFERENCIA — Faster R-CNN sobre test oficial")
    print("=" * 50)

    model = fasterrcnn_resnet50_fpn_v2(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    state_dict = torch.load(str(FRCNN_WEIGHTS), map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()

    rows = []
    BATCH = 4
    for i in tqdm(range(0, len(images), BATCH), desc="FRCNN inference", ncols=100):
        batch_paths = images[i:i+BATCH]
        imgs_tensor = []
        for p in batch_paths:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            t = TVF.to_image(img_rgb)
            t = TVF.to_dtype(t, torch.float32, scale=True)
            imgs_tensor.append(t.to(DEVICE))

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            preds = model(imgs_tensor)

        for img_path, pred in zip(batch_paths, preds):
            labels = pred["labels"].cpu().numpy()
            scores = pred["scores"].cpu().numpy()
            mask_vc = labels == CLASS_VC_TORCHVISION
            vc_scores = scores[mask_vc]
            pred_prob = float(vc_scores.max()) if len(vc_scores) > 0 else 0.0
            rows.append({
                "image_id":  img_path.stem,
                "pred_prob": pred_prob,
            })
    return pd.DataFrame(rows)


# =============================================================================
# FIGURAS
# =============================================================================
def plot_roc(merged, results, out_path):
    fig, ax = plt.subplots(figsize=(7, 7))
    y_true = merged["true_label"].values

    for name, score_col in [("YOLO11m", "yolo_prob"), ("Faster R-CNN", "frcnn_prob")]:
        y_score = merged[score_col].values
        fpr, tpr, _ = roc_curve(y_true, y_score)
        a = results[name]["auroc"]
        lo, hi = results[name]["auroc_ci"]
        ax.plot(fpr, tpr,
                color=STYLES[name]["color"], lw=STYLES[name]["linewidth"],
                label=f"{name}: AUROC = {a:.3f} (IC95 {lo:.3f}-{hi:.3f})")

    # Línea del baseline original VinDr (Nguyen 2021)
    ax.axhline(0, ls=":", color="green", alpha=0)  # placeholder
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Azar")
    ax.set_xlabel("1 - Especificidad (FPR)", fontsize=11)
    ax.set_ylabel("Sensibilidad (TPR)", fontsize=11)
    ax.set_title("Curvas ROC en TEST oficial VinDr-SpineXR (n=2.077)", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  Guardado: {out_path}")


def plot_pr(merged, results, out_path):
    fig, ax = plt.subplots(figsize=(7, 7))
    y_true = merged["true_label"].values
    prevalence = y_true.mean()

    for name, score_col in [("YOLO11m", "yolo_prob"), ("Faster R-CNN", "frcnn_prob")]:
        y_score = merged[score_col].values
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = results[name]["ap"]
        ax.plot(rec, prec,
                color=STYLES[name]["color"], lw=STYLES[name]["linewidth"],
                label=f"{name}: AP = {ap:.3f}")

    ax.axhline(prevalence, ls="--", color="gray", lw=1,
               label=f"Prevalencia ({100*prevalence:.1f}%)")
    ax.set_xlabel("Sensibilidad (Recall)", fontsize=11)
    ax.set_ylabel("Valor Predictivo Positivo (Precision)", fontsize=11)
    ax.set_title("Curvas Precision-Recall en TEST oficial VinDr-SpineXR (n=2.077)", fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  Guardado: {out_path}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("EVALUACIÓN FINAL EN TEST OFICIAL VinDr-SpineXR")
    print("Conjunto blindado, una sola evaluación, sin recalibración")
    print("=" * 70)

    # Lista de imágenes
    images = sorted(TEST_IMAGES.glob("*.png"))
    print(f"\nImágenes test:        {len(images)}")
    if len(images) == 0:
        print(f"\nERROR: no encuentro imágenes en {TEST_IMAGES}")
        return

    # Etiquetas reales
    df_truth = get_true_labels(images)
    n_pos = df_truth["true_label"].sum()
    n_neg = (df_truth["true_label"] == 0).sum()
    prev  = n_pos / len(df_truth)
    print(f"Positivas (true):     {n_pos}")
    print(f"Negativas (true):     {n_neg}")
    print(f"Prevalencia:          {100*prev:.2f}%")

    # Inferencia YOLO
    df_yolo = run_yolo(images)
    df_yolo.to_csv(OUT_DIR / "yolo_test_predictions.csv", index=False)
    print(f"  Guardado: {OUT_DIR / 'yolo_test_predictions.csv'}")

    # Inferencia Faster R-CNN
    df_frcnn = run_faster_rcnn(images)
    df_frcnn.to_csv(OUT_DIR / "frcnn_test_predictions.csv", index=False)
    print(f"  Guardado: {OUT_DIR / 'frcnn_test_predictions.csv'}")

    # Merge
    merged = df_truth.merge(
        df_yolo.rename(columns={"pred_prob": "yolo_prob"}),
        on="image_id"
    ).merge(
        df_frcnn.rename(columns={"pred_prob": "frcnn_prob"}),
        on="image_id"
    )

    y_true = merged["true_label"].values

    # Calcular métricas para ambos modelos
    print("\n" + "=" * 70)
    print("CÁLCULO DE MÉTRICAS")
    print("=" * 70)

    results = {}
    for name, score_col, thr_val in [
        ("YOLO11m",      "yolo_prob",  YOLO_YOUDEN_THR),
        ("Faster R-CNN", "frcnn_prob", FRCNN_YOUDEN_THR),
    ]:
        y_score = merged[score_col].values

        # Métricas globales
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auroc = auc(fpr, tpr)
        ap = average_precision_score(y_true, y_score)

        # IC95 AUROC por bootstrap
        ci_lo, ci_hi, _ = bootstrap_ci(
            y_true, y_score,
            lambda yt, ys: auc(*roc_curve(yt, ys)[:2])
        )

        # Métricas con umbral fijado en val (NO recalibrado)
        m_fixed = metrics_at_threshold(y_true, y_score, thr_val)

        # IC95 sens/esp con umbral fijo
        sens_lo, sens_hi, _ = bootstrap_ci(
            y_true, y_score,
            lambda yt, ys: metrics_at_threshold(yt, ys, thr_val)["sensitivity"]
        )
        spec_lo, spec_hi, _ = bootstrap_ci(
            y_true, y_score,
            lambda yt, ys: metrics_at_threshold(yt, ys, thr_val)["specificity"]
        )

        # Para información: cuál sería el Youden óptimo en test (NO se usa)
        thr_arr = roc_curve(y_true, y_score)[2]
        youden_test = tpr - fpr
        thr_test_opt = float(thr_arr[int(np.argmax(youden_test))])

        results[name] = {
            "auroc":    auroc,
            "auroc_ci": (ci_lo, ci_hi),
            "ap":       ap,
            "fixed_threshold": thr_val,
            "fixed_metrics":   m_fixed,
            "fixed_sens_ci":   (sens_lo, sens_hi),
            "fixed_spec_ci":   (spec_lo, spec_hi),
            "thr_test_optimal": thr_test_opt,
        }

        print(f"\n{name}:")
        print(f"  AUROC:                  {auroc:.3f} (IC95: {ci_lo:.3f}-{ci_hi:.3f})")
        print(f"  Average Precision:      {ap:.3f}")
        print(f"  Umbral fijo (de val):   {thr_val:.4f}")
        print(f"    Sensibilidad:         {m_fixed['sensitivity']:.3f} (IC95: {sens_lo:.3f}-{sens_hi:.3f})")
        print(f"    Especificidad:        {m_fixed['specificity']:.3f} (IC95: {spec_lo:.3f}-{spec_hi:.3f})")
        print(f"    PPV:                  {m_fixed['PPV']:.3f}")
        print(f"    NPV:                  {m_fixed['NPV']:.3f}")
        print(f"    F1:                   {m_fixed['F1']:.3f}")
        print(f"    TP/FP/FN/TN:          {m_fixed['TP']}/{m_fixed['FP']}/{m_fixed['FN']}/{m_fixed['TN']}")
        print(f"  Youden óptimo en test:  {thr_test_opt:.4f}  (info, no se usa)")

    # Figuras
    print("\n" + "=" * 70)
    print("GENERANDO FIGURAS")
    print("=" * 70)
    plot_roc(merged, results, OUT_DIR / "test_roc_comparison.png")
    plot_pr(merged, results, OUT_DIR / "test_pr_comparison.png")

    # Tabla CSV
    rows = []
    for name in ["YOLO11m", "Faster R-CNN"]:
        r = results[name]
        m = r["fixed_metrics"]
        rows.append({
            "Modelo": name,
            "AUROC": round(r["auroc"], 3),
            "AUROC_CI95_low":  round(r["auroc_ci"][0], 3),
            "AUROC_CI95_high": round(r["auroc_ci"][1], 3),
            "AP": round(r["ap"], 3),
            "Umbral_fijo_val": round(r["fixed_threshold"], 4),
            "Sensibilidad":  round(m["sensitivity"], 3),
            "Sens_CI95_low":  round(r["fixed_sens_ci"][0], 3),
            "Sens_CI95_high": round(r["fixed_sens_ci"][1], 3),
            "Especificidad":  round(m["specificity"], 3),
            "Spec_CI95_low":  round(r["fixed_spec_ci"][0], 3),
            "Spec_CI95_high": round(r["fixed_spec_ci"][1], 3),
            "PPV": round(m["PPV"], 3),
            "NPV": round(m["NPV"], 3),
            "F1":  round(m["F1"], 3),
            "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
            "Youden_opt_test_only_info": round(r["thr_test_optimal"], 4),
        })
    df_results = pd.DataFrame(rows)
    df_results.to_csv(OUT_DIR / "test_results_table.csv", index=False)
    print(f"  Guardado: {OUT_DIR / 'test_results_table.csv'}")

    # Resumen JSON
    summary = {
        "n_images_test":  int(len(merged)),
        "n_positive":     int(n_pos),
        "n_negative":     int(n_neg),
        "prevalence":     float(prev),
        "models": {
            name: {
                "auroc": float(results[name]["auroc"]),
                "auroc_ci95": [float(x) for x in results[name]["auroc_ci"]],
                "ap": float(results[name]["ap"]),
                "fixed_threshold": float(results[name]["fixed_threshold"]),
                "fixed_metrics": {k: (int(v) if isinstance(v, (int, np.integer))
                                       else float(v))
                                  for k, v in results[name]["fixed_metrics"].items()},
                "thr_test_optimal_info": float(results[name]["thr_test_optimal"]),
            }
            for name in results
        }
    }
    with open(OUT_DIR / "test_metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Guardado: {OUT_DIR / 'test_metrics_summary.json'}")

    # =========================================================================
    # RESUMEN LEGIBLE
    # =========================================================================
    txt = []
    txt.append("=" * 78)
    txt.append("RESULTADOS FINALES — TEST OFICIAL VinDr-SpineXR")
    txt.append("=" * 78)
    txt.append("")
    txt.append(f"Conjunto:                 {len(merged):,} imágenes")
    txt.append(f"  Positivas (con FV):     {n_pos}")
    txt.append(f"  Negativas:              {n_neg}")
    txt.append(f"  Prevalencia:            {100*prev:.2f}%")
    txt.append("")
    txt.append("Métodos:")
    txt.append("  - Umbrales de Youden APRENDIDOS EN VALIDACIÓN, sin recalibrar.")
    txt.append("  - Una sola evaluación, sin reentrenamiento.")
    txt.append("  - IC95 calculados por bootstrap percentil (n=1000 iteraciones).")
    txt.append("")
    txt.append("=" * 78)
    txt.append("TABLA DE RESULTADOS")
    txt.append("=" * 78)
    txt.append("")

    header = f"{'Métrica':<32}{'YOLO11m':>20}{'Faster R-CNN':>20}"
    txt.append(header)
    txt.append("-" * len(header))

    yr = results["YOLO11m"]; fr = results["Faster R-CNN"]
    ym = yr["fixed_metrics"]; fm = fr["fixed_metrics"]

    txt.append(f"{'AUROC':<32}"
               f"{yr['auroc']:>20.3f}"
               f"{fr['auroc']:>20.3f}")
    txt.append(f"{'AUROC IC95':<32}"
               + f"{yr['auroc_ci'][0]:.3f}-{yr['auroc_ci'][1]:.3f}".rjust(20)
               + f"{fr['auroc_ci'][0]:.3f}-{fr['auroc_ci'][1]:.3f}".rjust(20))
    txt.append(f"{'Average Precision':<32}"
               f"{yr['ap']:>20.3f}"
               f"{fr['ap']:>20.3f}")
    txt.append(f"{'Umbral fijo (de val)':<32}"
               f"{yr['fixed_threshold']:>20.4f}"
               f"{fr['fixed_threshold']:>20.4f}")
    txt.append(f"{'Sensibilidad (umbral fijo)':<32}"
               f"{ym['sensitivity']:>20.3f}"
               f"{fm['sensitivity']:>20.3f}")
    txt.append(f"{'Sens. IC95':<32}"
               + f"{yr['fixed_sens_ci'][0]:.3f}-{yr['fixed_sens_ci'][1]:.3f}".rjust(20)
               + f"{fr['fixed_sens_ci'][0]:.3f}-{fr['fixed_sens_ci'][1]:.3f}".rjust(20))
    txt.append(f"{'Especificidad (umbral fijo)':<32}"
               f"{ym['specificity']:>20.3f}"
               f"{fm['specificity']:>20.3f}")
    txt.append(f"{'Espec. IC95':<32}"
               + f"{yr['fixed_spec_ci'][0]:.3f}-{yr['fixed_spec_ci'][1]:.3f}".rjust(20)
               + f"{fr['fixed_spec_ci'][0]:.3f}-{fr['fixed_spec_ci'][1]:.3f}".rjust(20))
    txt.append(f"{'PPV':<32}"
               f"{ym['PPV']:>20.3f}"
               f"{fm['PPV']:>20.3f}")
    txt.append(f"{'NPV':<32}"
               f"{ym['NPV']:>20.3f}"
               f"{fm['NPV']:>20.3f}")
    txt.append(f"{'F1':<32}"
               f"{ym['F1']:>20.3f}"
               f"{fm['F1']:>20.3f}")
    txt.append(f"{'TP / FP / FN / TN':<32}"
               + f"{ym['TP']}/{ym['FP']}/{ym['FN']}/{ym['TN']}".rjust(20)
               + f"{fm['TP']}/{fm['FP']}/{fm['FN']}/{fm['TN']}".rjust(20))
    txt.append("")
    txt.append("=" * 78)
    txt.append("COMPARACIÓN CON BASELINE Y VAL")
    txt.append("=" * 78)
    txt.append("")
    txt.append("Baseline VinDr (Nguyen et al. 2021): AUROC nivel imagen = 0.886, mAP@0.5 = 0.336")
    txt.append("")
    txt.append(f"YOLO11m:")
    txt.append(f"  AUROC val:  0.962  →  AUROC test: {yr['auroc']:.3f}  "
               f"(diferencia: {yr['auroc'] - 0.962:+.3f})")
    txt.append(f"  AP val:     0.644  →  AP test:    {yr['ap']:.3f}  "
               f"(diferencia: {yr['ap'] - 0.644:+.3f})")
    txt.append(f"  Sens val:   0.935  →  Sens test:  {ym['sensitivity']:.3f}  "
               f"(diferencia: {ym['sensitivity'] - 0.935:+.3f})")
    txt.append("")
    txt.append(f"Faster R-CNN:")
    txt.append(f"  AUROC val:  0.804  →  AUROC test: {fr['auroc']:.3f}  "
               f"(diferencia: {fr['auroc'] - 0.804:+.3f})")
    txt.append(f"  AP val:     0.466  →  AP test:    {fr['ap']:.3f}  "
               f"(diferencia: {fr['ap'] - 0.466:+.3f})")
    txt.append(f"  Sens val:   0.645  →  Sens test:  {fm['sensitivity']:.3f}  "
               f"(diferencia: {fm['sensitivity'] - 0.645:+.3f})")
    txt.append("")
    txt.append("=" * 78)

    text_summary = "\n".join(txt)
    (OUT_DIR / "test_metrics_summary.txt").write_text(text_summary, encoding="utf-8")

    print("\n" + text_summary)
    print(f"\nTodos los archivos en: {OUT_DIR}")


if __name__ == "__main__":
    main()
