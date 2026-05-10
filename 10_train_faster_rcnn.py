"""
=============================================================================
TFM - Entrenamiento Faster R-CNN ResNet-50 FPN
=============================================================================

Por qué Faster R-CNN:
  - Es el detector two-stage clásico de referencia.
  - Comparativa rica con YOLO11m (one-stage moderno).
  - Disponible en torchvision sin instalar nada nuevo.

Diferencias respecto al script de YOLO:
  - Aquí escribimos a mano: dataset PyTorch, dataloader, bucle de entrenamiento,
    bucle de validación, cálculo de métricas. ultralytics nos abstraía todo eso.
  - Faster R-CNN espera bboxes en formato (xmin, ymin, xmax, ymax) en píxeles,
    no en formato YOLO normalizado. Hacemos la conversión.
  - Las cajas se pasan en torch tensors junto con un tensor de labels.
  - Para validación calculamos COCO-style mAP usando torchmetrics.

Configuración:
  - Modelo:           Faster R-CNN ResNet-50 FPN (preentrenado COCO)
  - Resolución:       800 (lado largo)
  - Épocas:           50 con early stopping en patience=15
  - Batch size:       4 (Faster R-CNN consume más memoria que YOLO)
  - Optimizador:      SGD con momentum, igual que el paper original (He 2017)
  - LR scheduler:     StepLR (reduce LR cada 10 épocas a un tercio)
  - Mixed precision:  fp16 para encajar en 8 GB de VRAM

Salidas:
  models/faster_rcnn_run1/
      best.pt              <- pesos del mejor checkpoint (mAP val más alto)
      last.pt              <- último checkpoint
      training_log.csv     <- métricas por época
      training_curves.png  <- curvas equivalentes a results.png de YOLO
      args.yaml            <- todos los hiperparámetros usados

Velocidad esperada:
  En tu RTX 3060 Ti, ~7-9 minutos por época. 50 épocas = ~6-7 horas.
  Con early stopping (patience=15) probablemente parará en 30-40 épocas.
=============================================================================
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import time
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.v2 import functional as TVF
from torchmetrics.detection import MeanAveragePrecision
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_ROOT = Path(r"C:\Users\Fernando\TFM_FracturasVertebrales")
DATA_DIR     = PROJECT_ROOT / "data"
IMG_DIR      = DATA_DIR / "yolo_dataset" / "images"   # reusamos las imágenes
LBL_DIR      = DATA_DIR / "yolo_dataset" / "labels"   # y las labels en formato YOLO
OUT_DIR      = PROJECT_ROOT / "models" / "faster_rcnn_run1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Hiperparámetros
EPOCHS    = 50
BATCH     = 4         # Faster R-CNN come mucha VRAM, no subir sin probar
IMGSZ     = 800
LR        = 0.005     # SGD lr inicial (paper original He 2017)
MOMENTUM  = 0.9
WD        = 0.0005
PATIENCE  = 15
NUM_CLASSES = 3       # background + vertebral_collapse + osteophytes
                      # ¡background SÍ cuenta como clase 0 en torchvision!

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# =============================================================================
# DATASET
# =============================================================================
class VinDrYoloDataset(Dataset):
    """
    Lee imágenes y labels en formato YOLO (txt con class cx cy w h normalizados),
    los convierte al formato que torchvision espera:
      target = {
        "boxes":  Tensor[N, 4]  (xmin, ymin, xmax, ymax) en píxeles
        "labels": Tensor[N]     (class_id 1-indexed: 1=VC, 2=osteo)
      }
    Importante: torchvision reserva class_id=0 para background. Las clases
    de detección empiezan en 1. Por eso sumamos +1 al class_id de YOLO.
    """
    def __init__(self, split: str, augment: bool = False):
        self.img_dir = IMG_DIR / split
        self.lbl_dir = LBL_DIR / split
        self.images  = sorted(self.img_dir.glob("*.png"))
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape

        # Convertir a 3 canales (Faster R-CNN espera RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Augmentation muy ligera (mismo espíritu que YOLO):
        # solo flip horizontal con prob 0.5 en train.
        do_flip = self.augment and (np.random.rand() < 0.5)
        if do_flip:
            img_rgb = cv2.flip(img_rgb, 1)  # flip horizontal

        # Cargar labels
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
        boxes, labels = [], []
        if lbl_path.exists():
            txt = lbl_path.read_text().strip()
            if txt:
                for line in txt.splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    cls, cx, cy, bw, bh = parts
                    cls = int(cls)
                    cx, cy, bw, bh = map(float, [cx, cy, bw, bh])
                    # Convertir YOLO (cx, cy, w, h normalizados) a (xmin, ymin, xmax, ymax) en px
                    xmin = (cx - bw / 2) * w
                    ymin = (cy - bh / 2) * h
                    xmax = (cx + bw / 2) * w
                    ymax = (cy + bh / 2) * h
                    # Aplicar flip si se hizo
                    if do_flip:
                        xmin, xmax = w - xmax, w - xmin
                    # Validar caja no degenerada
                    if xmax > xmin and ymax > ymin:
                        boxes.append([xmin, ymin, xmax, ymax])
                        labels.append(cls + 1)  # +1 porque 0=background en torchvision

        # Tensors
        if len(boxes) == 0:
            # Imagen sin objetos (fondo puro): tensores vacíos pero VÁLIDOS
            boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,),   dtype=torch.int64)
        else:
            boxes_t  = torch.as_tensor(boxes,  dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)

        # Imagen como tensor [C, H, W] en rango [0, 1]
        img_tensor = TVF.to_image(img_rgb)
        img_tensor = TVF.to_dtype(img_tensor, torch.float32, scale=True)

        target = {
            "boxes":    boxes_t,
            "labels":   labels_t,
            "image_id": torch.tensor([idx]),
            "area":     (boxes_t[:, 3] - boxes_t[:, 1]) * (boxes_t[:, 2] - boxes_t[:, 0]) if len(boxes) else torch.zeros(0),
            "iscrowd":  torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return img_tensor, target


def collate_fn(batch):
    """Faster R-CNN espera lista de imágenes y lista de targets, no tensors apilados."""
    return tuple(zip(*batch))


# =============================================================================
# MODELO
# =============================================================================
def build_model(num_classes: int):
    """Faster R-CNN ResNet-50 FPN v2 preentrenado en COCO, cabezal adaptado a 3 clases."""
    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


# =============================================================================
# LOOPS DE TRAIN Y VAL
# =============================================================================
def train_one_epoch(model, loader, optimizer, scaler, device, epoch_idx):
    model.train()
    total_loss = 0.0
    n_batches = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch_idx} [train]", ncols=110)
    for images, targets in pbar:
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.float16):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_batches  += 1
        pbar.set_postfix({"loss": f"{loss.item():.3f}"})

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)

    for images, targets in tqdm(loader, desc="Val", ncols=110):
        images = [img.to(device) for img in images]
        with autocast(device_type="cuda", dtype=torch.float16):
            preds = model(images)
        # Llevamos preds y targets a CPU
        preds_cpu   = [{k: v.cpu() for k, v in p.items()} for p in preds]
        targets_cpu = [{k: v.cpu() for k, v in t.items()} for t in targets]
        metric.update(preds_cpu, targets_cpu)

    res = metric.compute()
    # res tiene varias claves útiles: map, map_50, map_75, map_per_class
    return res


# =============================================================================
# UTILIDADES DE LOG
# =============================================================================
def save_log_row(log_path: Path, row: dict, header_written: list):
    new_file = not log_path.exists() or not header_written[0]
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            writer.writeheader()
            header_written[0] = True
        writer.writerow(row)


def plot_training_curves(log_path: Path, out_path: Path):
    df = pd.read_csv(log_path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(df["epoch"], df["train_loss"], "b-o", label="train_loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Train loss"); axes[0].grid(alpha=0.3); axes[0].legend()

    axes[1].plot(df["epoch"], df["val_map_50"],   "g-o", label="mAP@0.5")
    axes[1].plot(df["epoch"], df["val_map"],      "r-o", label="mAP@[.5:.95]")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("mAP")
    axes[1].set_title("Validation mAP"); axes[1].grid(alpha=0.3); axes[1].legend()

    if "val_map_vc" in df.columns:
        axes[2].plot(df["epoch"], df["val_map_vc"],    "b-o", label="VC")
        axes[2].plot(df["epoch"], df["val_map_osteo"], "orange", marker="o", label="Osteo")
        axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("mAP@[.5:.95] por clase")
        axes[2].set_title("mAP por clase"); axes[2].grid(alpha=0.3); axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("ENTRENAMIENTO Faster R-CNN ResNet-50 FPN v2")
    print("=" * 70)
    print(f"GPU:      {torch.cuda.get_device_name(0)}")
    print(f"VRAM:     {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"PyTorch:  {torch.__version__}")
    print(f"Epochs:   {EPOCHS}, Batch: {BATCH}, LR: {LR}")
    print(f"Output:   {OUT_DIR}")
    print()

    # Datasets y dataloaders
    train_ds = VinDrYoloDataset("train", augment=True)
    val_ds   = VinDrYoloDataset("val",   augment=False)
    print(f"Train:    {len(train_ds):,} imágenes")
    print(f"Val:      {len(val_ds):,} imágenes")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH, shuffle=True,
        num_workers=4, collate_fn=collate_fn,
        pin_memory=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH, shuffle=False,
        num_workers=4, collate_fn=collate_fn,
        pin_memory=True, persistent_workers=True,
    )

    # Modelo
    print("\nConstruyendo modelo...")
    model = build_model(NUM_CLASSES).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parámetros entrenables: {n_params/1e6:.1f}M")

    # Optimizador y scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR, momentum=MOMENTUM, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.333)
    scaler = GradScaler("cuda")

    # Guardar args para reproducibilidad
    args = {
        "epochs": EPOCHS, "batch": BATCH, "imgsz": IMGSZ,
        "lr": LR, "momentum": MOMENTUM, "weight_decay": WD,
        "patience": PATIENCE, "num_classes": NUM_CLASSES,
        "model": "fasterrcnn_resnet50_fpn_v2",
        "seed": SEED,
    }
    (OUT_DIR / "args.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in args.items()),
        encoding="utf-8"
    )

    # Bucle de entrenamiento
    log_path = OUT_DIR / "training_log.csv"
    if log_path.exists():
        log_path.unlink()
    header_written = [False]

    best_map_50 = -1.0
    epochs_no_improve = 0
    t_start = time.time()

    print("\nLanzando entrenamiento...\n")
    for epoch in range(1, EPOCHS + 1):
        t_ep = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, DEVICE, epoch)
        val_metrics = validate(model, val_loader, DEVICE)
        scheduler.step()

        # Extraer métricas relevantes
        map_overall = float(val_metrics.get("map", torch.tensor(-1)))
        map_50      = float(val_metrics.get("map_50", torch.tensor(-1)))
        map_75      = float(val_metrics.get("map_75", torch.tensor(-1)))

        # mAP por clase (puede no estar disponible si no hay instancias)
        map_per_class = val_metrics.get("map_per_class", None)
        if map_per_class is not None and len(map_per_class) >= 2:
            # En el orden de torchvision: posición 0 = clase 1 (VC), posición 1 = clase 2 (osteo)
            map_vc    = float(map_per_class[0])
            map_osteo = float(map_per_class[1])
        else:
            map_vc, map_osteo = -1.0, -1.0

        elapsed = time.time() - t_ep
        print(
            f"[Epoch {epoch:>3}/{EPOCHS}]  "
            f"train_loss={train_loss:.3f}  "
            f"mAP={map_overall:.3f}  mAP50={map_50:.3f}  "
            f"mAP_VC={map_vc:.3f}  mAP_osteo={map_osteo:.3f}  "
            f"({elapsed/60:.1f} min)"
        )

        # Log
        save_log_row(log_path, {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_map": map_overall,
            "val_map_50": map_50,
            "val_map_75": map_75,
            "val_map_vc": map_vc,
            "val_map_osteo": map_osteo,
            "elapsed_min": elapsed / 60,
            "lr": optimizer.param_groups[0]["lr"],
        }, header_written)

        # Checkpoints
        torch.save(model.state_dict(), OUT_DIR / "last.pt")
        if map_50 > best_map_50:
            best_map_50 = map_50
            epochs_no_improve = 0
            torch.save(model.state_dict(), OUT_DIR / "best.pt")
            print(f"  -> Nuevo best mAP@0.5 = {map_50:.4f}, guardado en best.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\nEarly stopping en epoch {epoch}: "
                      f"sin mejora durante {PATIENCE} épocas. "
                      f"Best mAP@0.5 = {best_map_50:.4f}")
                break

    total_min = (time.time() - t_start) / 60
    print(f"\nEntrenamiento terminado en {total_min:.1f} minutos.")

    # Curvas finales
    plot_training_curves(log_path, OUT_DIR / "training_curves.png")
    print(f"\nResumen guardado en: {OUT_DIR}")
    print(f"  best.pt              -> mejor checkpoint (mAP50 = {best_map_50:.4f})")
    print(f"  last.pt              -> último checkpoint")
    print(f"  training_log.csv     -> log por época")
    print(f"  training_curves.png  -> curvas")
    print(f"  args.yaml            -> hiperparámetros")


if __name__ == "__main__":
    main()
