"""
=============================================================================
TFM - Detección de fracturas vertebrales por fragilidad
Fase 2: Sanity check visual
=============================================================================

Qué hace:
  Genera dos galerías PNG con imágenes preprocesadas y sus cajas de
  Vertebral collapse superpuestas:

    1. galeria_positivas.png
       16 imágenes positivas (con fractura), elegidas aleatoriamente.
       Cajas en ROJO sobre la imagen.

    2. galeria_multifractura.png
       Las 12 imágenes con MÁS cajas de fractura (los casos más
       espectaculares clínicamente, típicos de osteoporosis severa).

  Y un tercero:

    3. galeria_negativas.png
       12 imágenes negativas (sin fractura) para verificar que el
       preprocesado funciona también en imágenes "normales" y no
       solo en las patológicas.

Por qué hacemos esto:
  Verificar VISUALMENTE que:
    a) El preprocesado produce radiografías reconocibles (hueso blanco,
       no negativos).
    b) Las bounding boxes están bien reescaladas (caen sobre cuerpos
       vertebrales, no desplazadas).
    c) Las cajas tienen forma y tamaño coherentes con un colapso vertebral.

Salidas:
  C:\\Users\\Fernando\\TFM_FracturasVertebrales\\outputs\\sanity\\
    galeria_positivas.png
    galeria_multifractura.png
    galeria_negativas.png
=============================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
DATA_DIR     = PROJECT_ROOT / "data"
IMG_DIR      = DATA_DIR / "images_800" / "train"
OUT_DIR      = PROJECT_ROOT / "outputs" / "sanity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BBOXES_CSV   = DATA_DIR / "vc_bboxes_800.csv"
LABELS_CSV   = DATA_DIR / "image_labels.csv"

RANDOM_SEED  = 42

# =============================================================================
# FUNCIONES
# =============================================================================

def draw_image_with_boxes(ax, image_id, img_dir, bboxes_df, title_extra=""):
    """
    Dibuja en el eje 'ax' la imagen y todas sus bboxes superpuestas en rojo.
    """
    img_path = img_dir / f"{image_id}.png"
    if not img_path.exists():
        ax.text(0.5, 0.5, f"NO ENCONTRADA\n{image_id[:20]}...",
                ha="center", va="center", transform=ax.transAxes,
                color="red", fontsize=10)
        ax.axis("off")
        return

    # Leer imagen en escala de grises
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    ax.imshow(img, cmap="gray")

    # Bboxes de ESTA imagen
    img_boxes = bboxes_df[bboxes_df["image_id"] == image_id]
    n_boxes = len(img_boxes)

    for _, row in img_boxes.iterrows():
        rect = patches.Rectangle(
            (row["xmin_800"], row["ymin_800"]),
            row["box_w_800"], row["box_h_800"],
            linewidth=2, edgecolor="red", facecolor="none",
        )
        ax.add_patch(rect)

    title = f"{image_id[:12]}...  ({n_boxes} caja{'s' if n_boxes != 1 else ''})"
    if title_extra:
        title += f"  {title_extra}"
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def make_gallery(image_ids, bboxes_df, img_dir, out_path,
                 cols=4, super_title=""):
    """
    Construye una cuadrícula de imágenes y la guarda como PNG.
    """
    n = len(image_ids)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 5))
    axes = np.atleast_2d(axes).flatten()

    for ax, img_id in zip(axes, image_ids):
        draw_image_with_boxes(ax, img_id, img_dir, bboxes_df)

    # Apagar ejes sobrantes (si n no es múltiplo de cols)
    for ax in axes[len(image_ids):]:
        ax.axis("off")

    if super_title:
        fig.suptitle(super_title, fontsize=14, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("Cargando datos...")
    bboxes = pd.read_csv(BBOXES_CSV)
    labels = pd.read_csv(LABELS_CSV)

    print(f"  Bboxes en vc_bboxes_800.csv: {len(bboxes)}")
    print(f"  Imágenes con fractura (únicas): {bboxes['image_id'].nunique()}")
    print(f"  Imágenes totales en labels:     {len(labels)}")

    rng = np.random.default_rng(RANDOM_SEED)

    # -----------------------------------------------------------------------
    # 1. GALERÍA POSITIVAS: 16 imágenes con fractura, aleatorias
    # -----------------------------------------------------------------------
    print("\n[1/3] Galería POSITIVAS (16 aleatorias con fractura)")
    img_pos = bboxes["image_id"].unique()
    sel_pos = rng.choice(img_pos, size=min(16, len(img_pos)), replace=False)
    make_gallery(
        sel_pos.tolist(), bboxes, IMG_DIR,
        OUT_DIR / "galeria_positivas.png",
        cols=4,
        super_title="Sanity check - 16 imágenes POSITIVAS (cajas en rojo)",
    )

    # -----------------------------------------------------------------------
    # 2. GALERÍA MULTIFRACTURA: las 12 imágenes con más cajas
    # -----------------------------------------------------------------------
    print("\n[2/3] Galería MULTIFRACTURA (12 con más cajas)")
    counts = bboxes.groupby("image_id").size().sort_values(ascending=False)
    sel_multi = counts.head(12).index.tolist()
    print(f"  Top imagen tiene {counts.iloc[0]} cajas; "
          f"última seleccionada tiene {counts.iloc[11]} cajas")
    make_gallery(
        sel_multi, bboxes, IMG_DIR,
        OUT_DIR / "galeria_multifractura.png",
        cols=4,
        super_title="Sanity check - 12 imágenes con MÁS fracturas (cascada osteoporótica)",
    )

    # -----------------------------------------------------------------------
    # 3. GALERÍA NEGATIVAS: 12 imágenes sin fractura
    # -----------------------------------------------------------------------
    print("\n[3/3] Galería NEGATIVAS (12 aleatorias sin fractura)")
    img_neg = labels.loc[labels["has_vc"] == 0, "image_id"].values
    sel_neg = rng.choice(img_neg, size=12, replace=False)
    # Pasamos un dataframe de bboxes vacío para que no dibuje nada
    bboxes_vacio = bboxes.iloc[0:0]
    make_gallery(
        sel_neg.tolist(), bboxes_vacio, IMG_DIR,
        OUT_DIR / "galeria_negativas.png",
        cols=4,
        super_title="Sanity check - 12 imágenes NEGATIVAS (sin fractura)",
    )

    print("\n" + "=" * 70)
    print("SANITY CHECK GENERADO")
    print("=" * 70)
    print(f"Abre las 3 imágenes en:")
    print(f"  {OUT_DIR}")
    print()
    print("Qué revisar a ojo:")
    print("  1. ¿Las radiografías parecen normales? Hueso blanco, fondo oscuro.")
    print("  2. ¿Las cajas rojas caen sobre cuerpos vertebrales?")
    print("  3. ¿Las cajas tienen tamaño y forma coherentes con un colapso?")
    print("  4. ¿Hay imágenes raras (recortes, marcadores extraños)?")


if __name__ == "__main__":
    main()
