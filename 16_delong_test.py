"""
=============================================================================
TFM - Test de DeLong para comparar AUROCs sobre test oficial VinDr-SpineXR
=============================================================================

Implementa el método de DeLong et al. (1988) para comparar formalmente las
áreas bajo curvas ROC pareadas (mismo conjunto de test, dos modelos).

Referencia:
  DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two
  or more correlated receiver operating characteristic curves: a
  nonparametric approach. Biometrics. 1988;44(3):837-845.

Salida:
  - AUROC YOLO11m, AUROC Faster R-CNN
  - Diferencia entre AUROCs
  - Z-statistic, p-valor
  - Interpretación: rechazo o no rechazo de H0 (AUROCs iguales)

Archivos requeridos:
  outputs/test_final_vindr/yolo_test_predictions.csv
  outputs/test_final_vindr/frcnn_test_predictions.csv
  data/yolo_dataset/labels/test/*.txt
=============================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
TEST_LABELS  = PROJECT_ROOT / "data" / "yolo_dataset" / "labels" / "test"
PRED_YOLO    = PROJECT_ROOT / "outputs" / "test_final_vindr" / "yolo_test_predictions.csv"
PRED_FRCNN   = PROJECT_ROOT / "outputs" / "test_final_vindr" / "frcnn_test_predictions.csv"

CLASS_VC = 0


# =============================================================================
# IMPLEMENTACIÓN DEL TEST DE DELONG
# =============================================================================
def compute_midrank(x):
    """Calcula los mid-ranks de un vector (parte interna de DeLong)."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def fastDeLong(predictions_sorted_transposed, label_1_count):
    """
    Implementación rápida de DeLong (Sun & Xu 2014, IEEE Signal Processing Letters).
    
    Args:
        predictions_sorted_transposed: matriz (k, n) con k=número de modelos,
                                       n=número de muestras totales.
                                       Filas ordenadas: positivos primero.
        label_1_count: número de muestras positivas (label=1)
    
    Returns:
        aucs: vector de AUROCs
        delongcov: matriz de covarianza de los AUROCs
    """
    m = label_1_count                      # positivos
    n = predictions_sorted_transposed.shape[1] - m  # negativos
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)

    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true, y_pred1, y_pred2):
    """
    Test de DeLong para comparar dos AUROCs sobre el mismo conjunto de datos.
    
    Args:
        y_true: vector de etiquetas verdaderas (0/1)
        y_pred1: vector de probabilidades del modelo 1
        y_pred2: vector de probabilidades del modelo 2
    
    Returns:
        diccionario con auc1, auc2, diff, var, z, p_value
    """
    order = (-y_true).argsort(kind="stable")
    label_1_count = int(y_true.sum())
    
    predictions_sorted = np.array([y_pred1[order], y_pred2[order]])
    aucs, delongcov = fastDeLong(predictions_sorted, label_1_count)
    
    auc1, auc2 = aucs[0], aucs[1]
    diff = auc1 - auc2
    var_diff = delongcov[0, 0] + delongcov[1, 1] - 2 * delongcov[0, 1]
    
    if var_diff <= 0:
        return {
            "auc1": auc1, "auc2": auc2, "diff": diff,
            "var_diff": var_diff, "z": float("nan"), "p_value": float("nan"),
            "warning": "varianza ≤ 0; AUROCs muy similares o tamaño pequeño"
        }
    
    z = diff / np.sqrt(var_diff)
    # Test bilateral
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    
    return {
        "auc1": auc1,
        "auc2": auc2,
        "diff": diff,
        "var_diff": var_diff,
        "z": z,
        "p_value": p_value,
    }


# =============================================================================
# CARGA DE DATOS
# =============================================================================
def load_data():
    """Carga predicciones y ground truth alineados por image_id."""
    print("Cargando ground truth desde labels...")
    truth = {}
    for lbl_path in sorted(TEST_LABELS.glob("*.txt")):
        image_id = lbl_path.stem
        has_vc = 0
        txt = lbl_path.read_text().strip()
        if txt:
            for line in txt.splitlines():
                parts = line.split()
                if len(parts) == 5 and int(parts[0]) == CLASS_VC:
                    has_vc = 1
                    break
        truth[image_id] = has_vc
    
    df_yolo  = pd.read_csv(PRED_YOLO)
    df_frcnn = pd.read_csv(PRED_FRCNN)
    
    df_yolo["true_label"]  = df_yolo["image_id"].map(truth)
    df_frcnn["true_label"] = df_frcnn["image_id"].map(truth)
    
    merged = df_yolo[["image_id", "pred_prob", "true_label"]].rename(
        columns={"pred_prob": "yolo_prob"}
    ).merge(
        df_frcnn[["image_id", "pred_prob"]].rename(columns={"pred_prob": "frcnn_prob"}),
        on="image_id"
    )
    
    print(f"  Imágenes alineadas:        {len(merged):,}")
    print(f"  Positivas (true_label=1):  {int(merged['true_label'].sum())}")
    print(f"  Negativas (true_label=0):  {int((1 - merged['true_label']).sum())}")
    
    return merged


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("TEST DE DELONG — YOLO11m vs Faster R-CNN sobre test oficial")
    print("=" * 70)
    
    df = load_data()
    
    y_true  = df["true_label"].values.astype(int)
    y_yolo  = df["yolo_prob"].values
    y_frcnn = df["frcnn_prob"].values
    
    print("\nEjecutando test de DeLong...")
    result = delong_test(y_true, y_yolo, y_frcnn)
    
    print("\n" + "=" * 70)
    print("RESULTADOS")
    print("=" * 70)
    print(f"AUROC YOLO11m:        {result['auc1']:.4f}")
    print(f"AUROC Faster R-CNN:   {result['auc2']:.4f}")
    print(f"Diferencia (AUC1-AUC2): {result['diff']:.4f}")
    print(f"Varianza de la diferencia: {result['var_diff']:.6f}")
    print(f"Z-statistic:          {result['z']:.4f}")
    print(f"p-valor (bilateral):  {result['p_value']:.6f}")
    
    print("\n" + "=" * 70)
    print("INTERPRETACIÓN")
    print("=" * 70)
    if result["p_value"] < 0.001:
        sig = "p < 0,001 (altamente significativo)"
    elif result["p_value"] < 0.01:
        sig = f"p = {result['p_value']:.4f} (muy significativo)"
    elif result["p_value"] < 0.05:
        sig = f"p = {result['p_value']:.4f} (significativo)"
    else:
        sig = f"p = {result['p_value']:.4f} (no significativo)"
    
    print(f"Significancia estadística: {sig}")
    
    if result["p_value"] < 0.05:
        print(
            f"\nSe rechaza la hipótesis nula de igualdad de AUROCs (α=0,05).\n"
            f"La diferencia entre el AUROC de YOLO11m ({result['auc1']:.3f}) y\n"
            f"el AUROC de Faster R-CNN ({result['auc2']:.3f}) es estadísticamente\n"
            f"significativa, confirmando la superioridad robusta de YOLO11m\n"
            f"sobre Faster R-CNN para esta tarea."
        )
    else:
        print(
            f"\nNo se rechaza la hipótesis nula de igualdad de AUROCs (α=0,05)."
        )
    
    # Guardar resultado en CSV
    out_dir = PROJECT_ROOT / "outputs" / "test_final_vindr"
    out_csv = out_dir / "delong_test_result.csv"
    pd.DataFrame([result]).to_csv(out_csv, index=False)
    print(f"\nResultado guardado en: {out_csv}")


if __name__ == "__main__":
    main()
