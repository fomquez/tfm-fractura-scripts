"""
=============================================================================
TFM - Análisis a nivel de imagen del modelo YOLO11m
=============================================================================

Por qué este análisis:
  Ultralytics reporta métricas a nivel de CAJA (mAP@IoU). Para tu cribado
  clínico, lo que importa es la métrica a nivel de IMAGEN: ¿el modelo
  detecta correctamente que esta radiografía tiene al menos una fractura?

  Una imagen es "POSITIVA" si tiene al menos una caja de fractura real.
  El modelo "PREDICE positivo" si genera al menos una caja de fractura
  con confianza por encima de un umbral.

  La probabilidad asignada por el modelo a cada imagen es el MÁXIMO
  de las confianzas de sus cajas predichas de fractura (lógica de "al
  menos una caja sospechosa => imagen sospechosa"). Si no predice
  ninguna caja de fractura, la probabilidad es 0.

Qué calcula:
  1. Probabilidad por imagen (max confianza de cajas de fractura predichas).
  2. Curva ROC a nivel de imagen + AUROC.
  3. Curva PR a nivel de imagen + AP.
  4. Sensibilidad y especificidad para umbrales: 0.05, 0.10, 0.15, 0.20,
     0.25 (default YOLO), 0.30, 0.40, 0.50.
  5. Umbral óptimo según el criterio de Youden (max [sens + esp - 1]).
  6. Intervalos de confianza al 95% por bootstrap (n=1000) para AUROC,
     sensibilidad y especificidad al umbral óptimo.
  7. Matriz de confusión a nivel de imagen.

Salidas:
  outputs/analysis_yolo11m/
    image_predictions.csv      Una fila por imagen con prob, true, image_id.
    metrics_summary.json       Todas las métricas en formato estructurado.
    metrics_summary.txt        Las mismas métricas, legibles para informe.
    roc_curve.png              Curva ROC con AUROC y IC95.
    pr_curve.png               Curva PR con AP.
    threshold_analysis.png     Sens/esp por umbral.
    confusion_matrix_image.png Matriz a nivel de imagen al umbral óptimo.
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
from ultralytics import YOLO

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
WEIGHTS      = PROJECT_ROOT / "models" / "yolo11m_run1" / "weights" / "best.pt"
VAL_IMAGES   = PROJECT_ROOT / "data" / "yolo_dataset" / "images" / "val"
VAL_LABELS   = PROJECT_ROOT / "data" / "yolo_dataset" / "labels" / "val"
OUT_DIR      = PROJECT_ROOT / "outputs" / "analysis_yolo11m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_VC     = 0   # class_id de vertebral_collapse en el dataset YOLO
N_BOOTSTRAP  = 1000
SEED         = 42
THRESHOLDS   = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

# =============================================================================
# 1. EXTRAER PROBABILIDADES POR IMAGEN
# =============================================================================
def extract_image_probs():
    """
    Para cada imagen de val:
      - true_label: 1 si tiene al menos una caja de class_id=0 en su .txt, 0 si no.
      - pred_prob:  máxima confianza entre las cajas de fractura predichas
                    (0 si no predice ninguna caja de fractura).
    """
    print("Cargando modelo...")
    model = YOLO(str(WEIGHTS))

    images = sorted(VAL_IMAGES.glob("*.png"))
    print(f"Procesando {len(images)} imágenes de val...")

    rows = []
    # Inferimos en batches para velocidad.
    # Usamos conf=0.001 muy bajo para capturar todas las predicciones posibles
    # y luego decidir umbrales nosotros mismos.
    BATCH = 16
    for i in tqdm(range(0, len(images), BATCH), desc="Inferencia", ncols=100):
        batch = [str(p) for p in images[i : i + BATCH]]
        results = model.predict(
            source=batch,
            conf=0.001,            # umbral mínimo, queremos TODAS las predicciones
            iou=0.5,               # NMS estándar
            imgsz=800,
            device=0,
            verbose=False,
            half=True,             # fp16 para ir más rápido
        )

        for img_path, r in zip(batch, results):
            image_id = Path(img_path).stem

            # Probabilidad: máximo de confianzas de cajas de FRACTURA
            cls = r.boxes.cls.cpu().numpy() if len(r.boxes) > 0 else np.array([])
            conf = r.boxes.conf.cpu().numpy() if len(r.boxes) > 0 else np.array([])
            vc_confs = conf[cls == CLASS_VC] if len(cls) > 0 else np.array([])
            pred_prob = float(vc_confs.max()) if len(vc_confs) > 0 else 0.0
            n_pred_vc_boxes = int((cls == CLASS_VC).sum())

            # Etiqueta real: ¿tiene esta imagen alguna caja de fractura en el .txt?
            label_path = VAL_LABELS / f"{image_id}.txt"
            true_label = 0
            n_true_vc_boxes = 0
            if label_path.exists():
                txt = label_path.read_text().strip()
                if txt:
                    classes_in_txt = [int(line.split()[0]) for line in txt.splitlines()]
                    n_true_vc_boxes = sum(1 for c in classes_in_txt if c == CLASS_VC)
                    if n_true_vc_boxes > 0:
                        true_label = 1

            rows.append({
                "image_id":         image_id,
                "true_label":       true_label,
                "pred_prob":        pred_prob,
                "n_true_vc_boxes":  n_true_vc_boxes,
                "n_pred_vc_boxes":  n_pred_vc_boxes,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "image_predictions.csv", index=False)
    print(f"\nGuardado: {OUT_DIR / 'image_predictions.csv'}")
    print(f"  Imágenes total:   {len(df)}")
    print(f"  Positivas (true): {df['true_label'].sum()}")
    print(f"  Negativas (true): {(df['true_label']==0).sum()}")
    return df


# =============================================================================
# 2. MÉTRICAS POR UMBRAL
# =============================================================================
def metrics_at_threshold(y_true, y_score, thr):
    y_pred = (y_score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    acc  = (tp + tn) / (tp + tn + fp + fn)
    f1   = 2 * (ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0.0
    youden = sens + spec - 1
    return {
        "threshold": thr,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "sensitivity": sens, "specificity": spec,
        "PPV": ppv, "NPV": npv,
        "accuracy": acc, "F1": f1, "Youden": youden,
    }


# =============================================================================
# 3. INTERVALOS DE CONFIANZA POR BOOTSTRAP
# =============================================================================
def bootstrap_ci(y_true, y_score, metric_fn, n=N_BOOTSTRAP, seed=SEED):
    """
    Bootstrap percentil para IC95 de cualquier métrica.
    metric_fn(y_true_sample, y_score_sample) -> float
    """
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    values = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        # Aseguramos que haya al menos un positivo y un negativo
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n_samples:
            continue
        try:
            values.append(metric_fn(y_true[idx], y_score[idx]))
        except Exception:
            continue
    values = np.array(values)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(values)), int(len(values))


# =============================================================================
# 4. CURVAS Y FIGURAS
# =============================================================================
def plot_roc(y_true, y_score, auroc, ci_low, ci_high, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, lw=2.5, label=f"AUROC = {auroc:.3f} (IC95 {ci_low:.3f}-{ci_high:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Azar (AUROC = 0.5)")
    ax.set_xlabel("1 - Especificidad (FPR)")
    ax.set_ylabel("Sensibilidad (TPR)")
    ax.set_title("Curva ROC a nivel de imagen — YOLO11m")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_pr(y_true, y_score, ap, out_path):
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(rec, prec, lw=2.5, label=f"AP = {ap:.3f}")
    baseline = y_true.mean()
    ax.axhline(baseline, ls="--", color="gray", lw=1,
               label=f"Prevalencia ({100*baseline:.1f}%)")
    ax.set_xlabel("Sensibilidad (Recall)")
    ax.set_ylabel("Valor Predictivo Positivo (Precision)")
    ax.set_title("Curva Precision-Recall a nivel de imagen — YOLO11m")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_threshold_analysis(y_true, y_score, thresholds, out_path):
    """Curvas de sens/esp/F1 a lo largo de un barrido fino de umbrales."""
    thr_fine = np.linspace(0.0, 1.0, 101)
    sens, spec, f1 = [], [], []
    for t in thr_fine:
        m = metrics_at_threshold(y_true, y_score, t)
        sens.append(m["sensitivity"])
        spec.append(m["specificity"])
        f1.append(m["F1"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thr_fine, sens, lw=2, label="Sensibilidad", color="C0")
    ax.plot(thr_fine, spec, lw=2, label="Especificidad", color="C1")
    ax.plot(thr_fine, f1,   lw=2, label="F1-score",     color="C2")

    # Marcar umbrales clave
    for t in thresholds:
        ax.axvline(t, ls=":", color="gray", alpha=0.4, lw=0.8)

    ax.set_xlabel("Umbral de confianza")
    ax.set_ylabel("Métrica")
    ax.set_title("Sensibilidad, especificidad y F1 vs umbral — nivel de imagen")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_image_confusion_matrix(y_true, y_score, thr, out_path):
    y_pred = (y_score >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Sin fractura\n(predicho)", "Con fractura\n(predicho)"])
    ax.set_yticklabels(["Sin fractura\n(real)", "Con fractura\n(real)"])
    ax.set_title(f"Matriz de confusión a nivel de imagen\n(umbral = {thr:.3f})")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max()/2 else "black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# =============================================================================
# 5. MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("ANÁLISIS A NIVEL DE IMAGEN — YOLO11m")
    print("=" * 70)

    # 1. Predicciones por imagen
    df = extract_image_probs()
    y_true  = df["true_label"].values
    y_score = df["pred_prob"].values

    # 2. AUROC + IC95
    print("\nCalculando AUROC e IC95 por bootstrap (esto tarda ~30s)...")
    auroc = roc_auc = auc(*roc_curve(y_true, y_score)[:2])
    auc_ci_lo, auc_ci_hi, auc_mean, n_valid = bootstrap_ci(
        y_true, y_score,
        lambda yt, ys: auc(*roc_curve(yt, ys)[:2]),
    )

    # 3. AP
    ap = average_precision_score(y_true, y_score)

    # 4. Métricas a varios umbrales
    rows = [metrics_at_threshold(y_true, y_score, t) for t in THRESHOLDS]
    df_thr = pd.DataFrame(rows)

    # 5. Umbral óptimo de Youden (con barrido fino)
    fpr, tpr, thr_arr = roc_curve(y_true, y_score)
    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    best_thr = float(thr_arr[best_idx])
    best_metrics = metrics_at_threshold(y_true, y_score, best_thr)

    # IC95 para sens y esp al umbral óptimo
    sens_lo, sens_hi, _, _ = bootstrap_ci(
        y_true, y_score,
        lambda yt, ys: metrics_at_threshold(yt, ys, best_thr)["sensitivity"],
    )
    spec_lo, spec_hi, _, _ = bootstrap_ci(
        y_true, y_score,
        lambda yt, ys: metrics_at_threshold(yt, ys, best_thr)["specificity"],
    )

    # 6. Figuras
    print("\nGenerando figuras...")
    plot_roc(y_true, y_score, auroc, auc_ci_lo, auc_ci_hi,
             OUT_DIR / "roc_curve.png")
    plot_pr(y_true, y_score, ap,
            OUT_DIR / "pr_curve.png")
    plot_threshold_analysis(y_true, y_score, THRESHOLDS,
                            OUT_DIR / "threshold_analysis.png")
    plot_image_confusion_matrix(y_true, y_score, best_thr,
                                OUT_DIR / "confusion_matrix_image.png")

    # 7. Resumen
    summary = {
        "n_images_total":     int(len(df)),
        "n_images_positive":  int(y_true.sum()),
        "n_images_negative":  int((y_true == 0).sum()),
        "prevalence":         float(y_true.mean()),
        "auroc":              {"value": float(auroc),
                                "ci95_low": auc_ci_lo,
                                "ci95_high": auc_ci_hi,
                                "n_bootstrap_valid": n_valid},
        "average_precision":  float(ap),
        "youden_optimal":     {
            "threshold": best_thr,
            "sensitivity": best_metrics["sensitivity"],
            "sensitivity_ci95": [sens_lo, sens_hi],
            "specificity": best_metrics["specificity"],
            "specificity_ci95": [spec_lo, spec_hi],
            "TP": best_metrics["TP"], "FP": best_metrics["FP"],
            "FN": best_metrics["FN"], "TN": best_metrics["TN"],
            "PPV": best_metrics["PPV"], "NPV": best_metrics["NPV"],
            "F1": best_metrics["F1"],
        },
        "metrics_by_threshold": rows,
    }
    with open(OUT_DIR / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    # 8. Texto legible
    txt = []
    txt.append("=" * 70)
    txt.append("ANÁLISIS YOLO11m A NIVEL DE IMAGEN — Resumen")
    txt.append("=" * 70)
    txt.append("")
    txt.append(f"Conjunto:")
    txt.append(f"  Imágenes total:    {summary['n_images_total']}")
    txt.append(f"  Positivas (true):  {summary['n_images_positive']}")
    txt.append(f"  Negativas (true):  {summary['n_images_negative']}")
    txt.append(f"  Prevalencia:       {100*summary['prevalence']:.2f}%")
    txt.append("")
    txt.append("Métricas globales:")
    txt.append(f"  AUROC:                {auroc:.3f}  (IC95: {auc_ci_lo:.3f} - {auc_ci_hi:.3f})")
    txt.append(f"  Average Precision:    {ap:.3f}")
    txt.append("")
    txt.append("Umbral óptimo (Youden):")
    txt.append(f"  Umbral:               {best_thr:.4f}")
    txt.append(f"  Sensibilidad:         {best_metrics['sensitivity']:.3f}  (IC95: {sens_lo:.3f} - {sens_hi:.3f})")
    txt.append(f"  Especificidad:        {best_metrics['specificity']:.3f}  (IC95: {spec_lo:.3f} - {spec_hi:.3f})")
    txt.append(f"  PPV:                  {best_metrics['PPV']:.3f}")
    txt.append(f"  NPV:                  {best_metrics['NPV']:.3f}")
    txt.append(f"  TP/FP/FN/TN:          {best_metrics['TP']}/{best_metrics['FP']}/{best_metrics['FN']}/{best_metrics['TN']}")
    txt.append("")
    txt.append("Métricas por umbral:")
    txt.append(f"{'Umbral':>8}{'Sens':>8}{'Espec':>8}{'PPV':>8}{'NPV':>8}{'F1':>8}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}")
    for m in rows:
        txt.append(
            f"{m['threshold']:>8.2f}"
            f"{m['sensitivity']:>8.3f}"
            f"{m['specificity']:>8.3f}"
            f"{m['PPV']:>8.3f}"
            f"{m['NPV']:>8.3f}"
            f"{m['F1']:>8.3f}"
            f"{m['TP']:>5}{m['FP']:>5}{m['FN']:>5}{m['TN']:>5}"
        )
    txt.append("")
    txt.append("=" * 70)
    text_summary = "\n".join(txt)
    (OUT_DIR / "metrics_summary.txt").write_text(text_summary, encoding="utf-8")

    # 9. Imprimir por consola
    print("\n" + text_summary)
    print(f"\nTodos los archivos en: {OUT_DIR}")


if __name__ == "__main__":
    main()
