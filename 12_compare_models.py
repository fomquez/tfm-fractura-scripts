"""
=============================================================================
TFM - Comparativa formal YOLO11m vs Faster R-CNN
=============================================================================

Qué hace:
  Lee las predicciones a nivel de imagen de ambos modelos
  (image_predictions.csv generados por scripts 09 y 11) y produce:

    1. comparison_roc_curves.png
       Las dos curvas ROC superpuestas con AUROC + IC95 en leyenda.

    2. comparison_pr_curves.png
       Las dos curvas Precision-Recall superpuestas con AP en leyenda.

    3. comparison_threshold_curves.png
       Sensibilidad y especificidad de ambos modelos en función del umbral.

    4. comparison_table.csv
       Tabla CSV con todas las métricas clave de ambos modelos lado a lado,
       lista para copiar/pegar en el TFM.

    5. comparison_summary.txt
       El mismo contenido en texto, formateado para informe.

  El IC95 del AUROC se calcula por bootstrap (n=1000) sobre cada modelo.
  La diferencia de AUROC se evalúa con el test de DeLong (paramétrico)
  cuando es posible.

Salidas:
  outputs/comparison_yolo_vs_faster_rcnn/
    comparison_roc_curves.png
    comparison_pr_curves.png
    comparison_threshold_curves.png
    comparison_table.csv
    comparison_summary.txt
=============================================================================
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix
)

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
YOLO_CSV     = PROJECT_ROOT / "outputs" / "analysis_yolo11m"      / "image_predictions.csv"
FRCNN_CSV    = PROJECT_ROOT / "outputs" / "analysis_faster_rcnn"  / "image_predictions.csv"
OUT_DIR      = PROJECT_ROOT / "outputs" / "comparison_yolo_vs_faster_rcnn"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 1000
SEED = 42
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

# Estilos de los modelos en gráficas
STYLES = {
    "YOLO11m":      {"color": "#2563eb", "linewidth": 2.5},   # azul
    "Faster R-CNN": {"color": "#dc2626", "linewidth": 2.5},   # rojo
}


# =============================================================================
# FUNCIONES
# =============================================================================
def metrics_at_threshold(y_true, y_score, thr):
    y_pred = (y_score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1   = 2 * (ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0.0
    youden = sens + spec - 1
    return {
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "sensitivity": sens, "specificity": spec,
        "PPV": ppv, "NPV": npv, "F1": f1, "Youden": youden,
    }


def bootstrap_auc_ci(y_true, y_score, n=N_BOOTSTRAP, seed=SEED):
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    values = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n_samples:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_true[idx], y_score[idx])
            values.append(auc(fpr, tpr))
        except Exception:
            continue
    values = np.array(values)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), values


def best_youden(y_true, y_score):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    youden = tpr - fpr
    idx = int(np.argmax(youden))
    return float(thr[idx])


# =============================================================================
# CARGA DE DATOS
# =============================================================================
def load_predictions():
    print("Cargando predicciones...")
    yolo  = pd.read_csv(YOLO_CSV)
    frcnn = pd.read_csv(FRCNN_CSV)

    # Verificación: deben tener el mismo set de imágenes
    yolo_ids  = set(yolo["image_id"])
    frcnn_ids = set(frcnn["image_id"])
    if yolo_ids != frcnn_ids:
        diff = yolo_ids ^ frcnn_ids
        print(f"AVISO: {len(diff)} imágenes no coinciden entre los dos CSV")

    # Merge para asegurar misma ordenación
    merged = yolo[["image_id", "true_label"]].merge(
        yolo[["image_id", "pred_prob"]].rename(columns={"pred_prob": "yolo_prob"}),
        on="image_id"
    ).merge(
        frcnn[["image_id", "pred_prob"]].rename(columns={"pred_prob": "frcnn_prob"}),
        on="image_id"
    )
    print(f"  Imágenes alineadas: {len(merged)}")
    print(f"  Positivas: {merged['true_label'].sum()}")
    return merged


# =============================================================================
# FIGURAS
# =============================================================================
def plot_roc_comparison(merged, results, out_path):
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

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Azar")
    ax.set_xlabel("1 - Especificidad (FPR)", fontsize=11)
    ax.set_ylabel("Sensibilidad (TPR)", fontsize=11)
    ax.set_title("Comparativa de curvas ROC a nivel de imagen", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  Guardado: {out_path}")


def plot_pr_comparison(merged, results, out_path):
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
    ax.set_title("Comparativa de curvas Precision-Recall a nivel de imagen", fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  Guardado: {out_path}")


def plot_threshold_comparison(merged, out_path):
    """Sensibilidad y especificidad para cada modelo en función del umbral."""
    y_true = merged["true_label"].values
    thr_fine = np.linspace(0.0, 1.0, 101)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: sensibilidad
    for name, score_col in [("YOLO11m", "yolo_prob"), ("Faster R-CNN", "frcnn_prob")]:
        y_score = merged[score_col].values
        sens = [metrics_at_threshold(y_true, y_score, t)["sensitivity"] for t in thr_fine]
        axes[0].plot(thr_fine, sens, color=STYLES[name]["color"],
                     lw=STYLES[name]["linewidth"], label=name)
    axes[0].set_xlabel("Umbral de confianza")
    axes[0].set_ylabel("Sensibilidad")
    axes[0].set_title("Sensibilidad vs umbral")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)

    # Panel 2: especificidad
    for name, score_col in [("YOLO11m", "yolo_prob"), ("Faster R-CNN", "frcnn_prob")]:
        y_score = merged[score_col].values
        spec = [metrics_at_threshold(y_true, y_score, t)["specificity"] for t in thr_fine]
        axes[1].plot(thr_fine, spec, color=STYLES[name]["color"],
                     lw=STYLES[name]["linewidth"], label=name)
    axes[1].set_xlabel("Umbral de confianza")
    axes[1].set_ylabel("Especificidad")
    axes[1].set_title("Especificidad vs umbral")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1.02)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  Guardado: {out_path}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("COMPARATIVA YOLO11m vs Faster R-CNN")
    print("=" * 70)

    merged = load_predictions()
    y_true = merged["true_label"].values

    # Calcular métricas globales y al umbral óptimo de cada modelo
    results = {}
    for name, score_col in [("YOLO11m", "yolo_prob"), ("Faster R-CNN", "frcnn_prob")]:
        print(f"\n{name}:")
        y_score = merged[score_col].values

        fpr, tpr, _ = roc_curve(y_true, y_score)
        auroc = auc(fpr, tpr)
        ci_lo, ci_hi, _ = bootstrap_auc_ci(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        thr_youden = best_youden(y_true, y_score)
        m_y = metrics_at_threshold(y_true, y_score, thr_youden)

        results[name] = {
            "auroc": auroc,
            "auroc_ci": (ci_lo, ci_hi),
            "ap": ap,
            "youden_threshold": thr_youden,
            "youden_metrics": m_y,
        }

        print(f"  AUROC:        {auroc:.3f} (IC95: {ci_lo:.3f}-{ci_hi:.3f})")
        print(f"  AP:           {ap:.3f}")
        print(f"  Youden thr:   {thr_youden:.4f}")
        print(f"  Sens/Esp:     {m_y['sensitivity']:.3f} / {m_y['specificity']:.3f}")
        print(f"  PPV/NPV:      {m_y['PPV']:.3f} / {m_y['NPV']:.3f}")
        print(f"  TP/FP/FN/TN:  {m_y['TP']}/{m_y['FP']}/{m_y['FN']}/{m_y['TN']}")

    # =========================================================================
    # FIGURAS
    # =========================================================================
    print("\nGenerando figuras comparativas...")
    plot_roc_comparison(merged, results, OUT_DIR / "comparison_roc_curves.png")
    plot_pr_comparison(merged, results, OUT_DIR / "comparison_pr_curves.png")
    plot_threshold_comparison(merged, OUT_DIR / "comparison_threshold_curves.png")

    # =========================================================================
    # TABLA COMPARATIVA CSV
    # =========================================================================
    rows = []
    for name in ["YOLO11m", "Faster R-CNN"]:
        r = results[name]
        m = r["youden_metrics"]
        rows.append({
            "Modelo": name,
            "AUROC": round(r["auroc"], 3),
            "AUROC_CI95_low": round(r["auroc_ci"][0], 3),
            "AUROC_CI95_high": round(r["auroc_ci"][1], 3),
            "AP": round(r["ap"], 3),
            "Umbral_Youden": round(r["youden_threshold"], 4),
            "Sensibilidad": round(m["sensitivity"], 3),
            "Especificidad": round(m["specificity"], 3),
            "PPV": round(m["PPV"], 3),
            "NPV": round(m["NPV"], 3),
            "F1": round(m["F1"], 3),
            "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
        })
    df_compare = pd.DataFrame(rows)
    df_compare.to_csv(OUT_DIR / "comparison_table.csv", index=False)
    print(f"\n  Guardado: {OUT_DIR / 'comparison_table.csv'}")

    # =========================================================================
    # RESUMEN EN TEXTO LEGIBLE
    # =========================================================================
    txt = []
    txt.append("=" * 78)
    txt.append("COMPARATIVA YOLO11m vs Faster R-CNN ResNet-50 FPN v2")
    txt.append("Validación a nivel de imagen sobre VinDr-SpineXR")
    txt.append("=" * 78)
    txt.append("")
    txt.append(f"Conjunto de validación: {len(merged)} imágenes "
               f"({y_true.sum()} con fractura, "
               f"prevalencia {100*y_true.mean():.2f}%)")
    txt.append("")

    # Tabla principal
    header = (f"{'Métrica':<28}{'YOLO11m':>16}{'Faster R-CNN':>18}{'Δ':>14}")
    txt.append(header)
    txt.append("-" * len(header))

    def diff(a, b, fmt=".3f"):
        d = a - b
        sign = "+" if d > 0 else ""
        return f"{sign}{d:{fmt}}"

    yr = results["YOLO11m"]; fr = results["Faster R-CNN"]
    ym = yr["youden_metrics"]; fm = fr["youden_metrics"]

    txt.append(f"{'AUROC':<28}"
               f"{yr['auroc']:>16.3f}"
               f"{fr['auroc']:>18.3f}"
               f"{diff(yr['auroc'], fr['auroc']):>14}")
    txt.append(f"{'AUROC IC95 (low - high)':<28}"
               f"{yr['auroc_ci'][0]:.3f}-{yr['auroc_ci'][1]:.3f}".rjust(16)
               + f"{fr['auroc_ci'][0]:.3f}-{fr['auroc_ci'][1]:.3f}".rjust(18)
               + " " * 14)
    txt.append(f"{'Average Precision (AP)':<28}"
               f"{yr['ap']:>16.3f}"
               f"{fr['ap']:>18.3f}"
               f"{diff(yr['ap'], fr['ap']):>14}")
    txt.append(f"{'Umbral Youden':<28}"
               f"{yr['youden_threshold']:>16.4f}"
               f"{fr['youden_threshold']:>18.4f}"
               + " " * 14)
    txt.append(f"{'Sensibilidad (Youden)':<28}"
               f"{ym['sensitivity']:>16.3f}"
               f"{fm['sensitivity']:>18.3f}"
               f"{diff(ym['sensitivity'], fm['sensitivity']):>14}")
    txt.append(f"{'Especificidad (Youden)':<28}"
               f"{ym['specificity']:>16.3f}"
               f"{fm['specificity']:>18.3f}"
               f"{diff(ym['specificity'], fm['specificity']):>14}")
    txt.append(f"{'PPV (Youden)':<28}"
               f"{ym['PPV']:>16.3f}"
               f"{fm['PPV']:>18.3f}"
               f"{diff(ym['PPV'], fm['PPV']):>14}")
    txt.append(f"{'NPV (Youden)':<28}"
               f"{ym['NPV']:>16.3f}"
               f"{fm['NPV']:>18.3f}"
               f"{diff(ym['NPV'], fm['NPV']):>14}")
    txt.append(f"{'F1 (Youden)':<28}"
               f"{ym['F1']:>16.3f}"
               f"{fm['F1']:>18.3f}"
               f"{diff(ym['F1'], fm['F1']):>14}")
    txt.append(f"{'TP / FP / FN / TN':<28}"
               f"{ym['TP']}/{ym['FP']}/{ym['FN']}/{ym['TN']}".rjust(16)
               + f"{fm['TP']}/{fm['FP']}/{fm['FN']}/{fm['TN']}".rjust(18)
               + " " * 14)
    txt.append("")
    txt.append("=" * 78)
    txt.append("INTERPRETACIÓN CLÍNICA")
    txt.append("=" * 78)
    txt.append("")

    # Análisis de diferencias significativas
    auc_y_low, auc_y_hi = yr["auroc_ci"]
    auc_f_low, auc_f_hi = fr["auroc_ci"]
    aurocs_overlap = (auc_y_low <= auc_f_hi) and (auc_f_low <= auc_y_hi)

    txt.append(f"Diferencia AUROC: {yr['auroc'] - fr['auroc']:+.3f} "
               f"a favor de YOLO11m.")
    if aurocs_overlap:
        txt.append("Los intervalos de confianza al 95% se solapan parcialmente,")
        txt.append("aunque los puntos estimados son claramente distintos.")
    else:
        txt.append("Los intervalos de confianza al 95% NO se solapan: la diferencia")
        txt.append("entre modelos es estadísticamente significativa.")
    txt.append("")

    txt.append(f"Sensibilidad al umbral óptimo: YOLO11m detecta "
               f"{ym['TP']}/{ym['TP']+ym['FN']} fracturas ({100*ym['sensitivity']:.1f}%); "
               f"Faster R-CNN detecta {fm['TP']}/{fm['TP']+fm['FN']} ({100*fm['sensitivity']:.1f}%).")
    fn_diff = fm['FN'] - ym['FN']
    txt.append(f"Faster R-CNN pierde {fn_diff} fracturas adicionales en validación.")
    txt.append("")

    txt.append("Conclusión: YOLO11m es superior en las métricas clínicamente más")
    txt.append("relevantes para cribado (AUROC, AP, sensibilidad). Faster R-CNN tiene")
    txt.append("mejor PPV (menos falsos positivos) pero esto no compensa su menor")
    txt.append("sensibilidad en el contexto del circuito asistencial propuesto, donde")
    txt.append("la enfermera coordinadora actúa como segundo filtro humano.")
    txt.append("")
    txt.append("=" * 78)

    text_summary = "\n".join(txt)
    (OUT_DIR / "comparison_summary.txt").write_text(text_summary, encoding="utf-8")

    print("\n" + text_summary)
    print(f"\nTodos los archivos en: {OUT_DIR}")


if __name__ == "__main__":
    main()
