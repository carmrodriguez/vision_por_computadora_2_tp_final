"""Evaluación con umbral de confianza fijo, barrido de umbrales y recall por tamaño.

Funciones tomadas del notebook 03 (RT-DETR) para evaluar los dos modelos con el
mismo código. Reciben un modelo de Ultralytics (YOLO o RTDETR) y la carpeta del
dataset en formato YOLO ({train,valid,test}/{images,labels}).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
BUCKETS = [("pequeño (< 1 % de la imagen)", 0.0, 0.01),
           ("mediano (1 a 5 %)", 0.01, 0.05),
           ("grande (≥ 5 %)", 0.05, 1.01)]
RECALL_OBJETIVO = 0.90
UMBRALES = np.round(np.arange(0.05, 0.96, 0.01), 2)


# --------------------------------------------------------------------------
# Lectura del dataset
# --------------------------------------------------------------------------
def leer_cajas_yolo(ruta_txt):
    """Cajas de una etiqueta YOLO: array (n, 4) con (x_centro, y_centro, ancho, alto) normalizados."""
    if not os.path.exists(ruta_txt):
        return np.zeros((0, 4))
    filas = [l.split() for l in open(ruta_txt).read().strip().splitlines() if l.strip()]
    return np.array([[float(v) for v in f[1:5]] for f in filas]).reshape(-1, 4)


def imagenes_de(split_dir):
    return sorted(p for p in (Path(split_dir) / "images").iterdir() if p.suffix.lower() in IMG_EXT)


def etiqueta_de(img_path):
    return Path(img_path).parent.parent / "labels" / (Path(img_path).stem + ".txt")


def carpeta_split(base, nombre):
    """Carpeta del conjunto dentro del dataset ('valid' o 'val' para validación)."""
    base = Path(base)
    for cand in ([nombre, "val"] if nombre == "valid" else [nombre]):
        if (base / cand / "images").exists():
            return base / cand
    raise FileNotFoundError(f"No se encontró la carpeta del conjunto {nombre} en {base}")


def tabla_datos(base):
    """Imágenes, cajas, imágenes sin humo y área mediana de las cajas por conjunto."""
    filas = []
    for split in ["train", "valid", "test"]:
        imgs = imagenes_de(carpeta_split(base, split))
        cajas = [leer_cajas_yolo(etiqueta_de(p)) for p in imgs]
        n_cajas = sum(len(c) for c in cajas)
        areas = np.concatenate([c[:, 2] * c[:, 3] for c in cajas]) if n_cajas else np.array([])
        filas.append({"conjunto": split, "imágenes": len(imgs), "cajas de humo": n_cajas,
                      "imágenes sin humo": sum(len(c) == 0 for c in cajas),
                      "área mediana de la caja (% de la imagen)": round(100 * float(np.median(areas)), 2) if n_cajas else np.nan})
    return pd.DataFrame(filas).set_index("conjunto")


# --------------------------------------------------------------------------
# Emparejamiento de predicciones con cajas reales
# --------------------------------------------------------------------------
def xywhn_a_xyxy(c):
    """(x_centro, y_centro, ancho, alto) normalizados -> (x1, y1, x2, y2) normalizados."""
    c = np.asarray(c, dtype=float).reshape(-1, 4)
    return np.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2, c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], axis=1)


def iou_matriz(a, b):
    """IoU entre cada caja de `a` (n,4) y cada caja de `b` (m,4), en formato xyxy."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def emparejar(pred_xyxy, pred_conf, gt_xyxy, iou_min=0.5):
    """Empareja predicciones con cajas reales (una sola clase). Devuelve (tp_por_prediccion, gt_detectada)."""
    pred_xyxy = np.asarray(pred_xyxy, dtype=float).reshape(-1, 4); gt_xyxy = np.asarray(gt_xyxy, dtype=float).reshape(-1, 4)
    tp = np.zeros(len(pred_xyxy), dtype=bool); gt_det = np.zeros(len(gt_xyxy), dtype=bool)
    if len(pred_xyxy) == 0 or len(gt_xyxy) == 0:
        return tp, gt_det
    iou = iou_matriz(pred_xyxy, gt_xyxy)
    for i in np.argsort(-np.asarray(pred_conf)):
        libres = np.where(~gt_det)[0]
        if len(libres) == 0:
            break
        j = libres[np.argmax(iou[i, libres])]
        if iou[i, j] >= iou_min:
            tp[i] = True; gt_det[j] = True
    return tp, gt_det


def prf1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# --------------------------------------------------------------------------
# Evaluación con umbral fijo y elección del umbral
# --------------------------------------------------------------------------
def evaluar_umbral_fijo(modelo, base, split, conf, imgsz, iou, iou_min=0.5):
    """TP, FP, FN, precisión, recall, F1, latencia (batch 1) y recall por tamaño con un umbral de confianza fijo.

    iou: umbral de IoU de la NMS (eval.iou en config.yaml). Se pasa siempre explícito porque, si se omite,
    Ultralytics usa su valor por defecto para predict (0,5 en la versión 8.4), distinto del de val (0,7).
    iou_min: IoU mínimo entre predicción y caja real para contar un acierto.
    """
    imgs = imagenes_de(carpeta_split(base, split))
    TP = FP = FN = 0
    gt_tam, gt_ok, tiempos = [], [], []
    imgs_fp = []                                   # imágenes sin humo en las que el modelo detecta humo
    for k, p in enumerate(imgs):
        r = modelo.predict(source=str(p), conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
        pred = r.boxes.xyxyn.cpu().numpy(); confs = r.boxes.conf.cpu().numpy()
        gt = leer_cajas_yolo(etiqueta_de(p)); gt_xyxy = xywhn_a_xyxy(gt)
        tp, gt_det = emparejar(pred, confs, gt_xyxy, iou_min)
        TP += int(tp.sum()); FP += int((~tp).sum()); FN += int((~gt_det).sum())
        gt_tam += list(gt[:, 2] * gt[:, 3]); gt_ok += list(gt_det)
        if len(gt) == 0 and len(pred) > 0:
            imgs_fp.append(p.name)
        if k >= 3:                                  # se descartan las primeras 3 por calentamiento de la GPU
            tiempos.append(r.speed["preprocess"] + r.speed["inference"] + r.speed["postprocess"])
    p_, r_, f1_ = prf1(TP, FP, FN)
    gt_tam, gt_ok = np.array(gt_tam), np.array(gt_ok, dtype=bool)
    rec_tam = {}
    for nombre, lo, hi in BUCKETS:
        m = (gt_tam >= lo) & (gt_tam < hi)
        rec_tam[nombre] = (round(float(gt_ok[m].mean()), 3) if m.sum() else np.nan, int(m.sum()))
    return dict(split=split, TP=TP, FP=FP, FN=FN, precision=p_, recall=r_, f1=f1_,
                latencia_ms=float(np.mean(tiempos)) if tiempos else np.nan, recall_por_tamano=rec_tam, imgs_fp=imgs_fp)


def barrido_umbral(modelo, base, split, imgsz, iou, umbrales=UMBRALES, iou_min=0.5):
    """TP, FP, FN, precisión, recall y F1 para cada umbral (una sola pasada con el umbral mínimo).

    iou: umbral de IoU de la NMS (eval.iou en config.yaml), igual que en evaluar_umbral_fijo.
    """
    imgs = imagenes_de(carpeta_split(base, split))
    preds = []
    for p in imgs:
        r = modelo.predict(source=str(p), conf=float(umbrales.min()), iou=iou, imgsz=imgsz, verbose=False)[0]
        gt = xywhn_a_xyxy(leer_cajas_yolo(etiqueta_de(p)))
        preds.append((r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy(), gt))
    filas = []
    for u in umbrales:
        TP = FP = FN = 0
        for pred, confs, gt in preds:
            m = confs >= u
            tp, gt_det = emparejar(pred[m], confs[m], gt, iou_min)
            TP += int(tp.sum()); FP += int((~tp).sum()); FN += int((~gt_det).sum())
        p_, r_, f1_ = prf1(TP, FP, FN)
        filas.append(dict(umbral=float(u), TP=TP, FP=FP, FN=FN, precision=p_, recall=r_, f1=f1_))
    return pd.DataFrame(filas)


def elegir_umbral(barrido, recall_objetivo=RECALL_OBJETIVO):
    """Umbral más alto con recall >= objetivo; si ninguno lo alcanza, el que maximiza el F1."""
    ok = barrido[barrido["recall"] >= recall_objetivo]
    if len(ok):
        return float(ok["umbral"].max()), f"más alto con recall ≥ {recall_objetivo:.2f}"
    return float(barrido.loc[barrido["f1"].idxmax(), "umbral"]), "máximo F1 (ningún umbral alcanza el recall objetivo)"


def tabla_metricas(ev, conf):
    """Tabla de TP, FP, FN, precisión, recall y F1 por conjunto a partir de evaluar_umbral_fijo."""
    return pd.DataFrame({s: {"TP": e["TP"], "FP": e["FP"], "FN": e["FN"], f"precisión (conf ≥ {conf:.2f})": round(e["precision"], 3),
                             "recall": round(e["recall"], 3), "F1": round(e["f1"], 3),
                             "latencia por imagen (ms, batch 1)": round(e["latencia_ms"], 1)} for s, e in ev.items()}).T


def tabla_recall_tamano(ev):
    """Recall por tamaño de humo por conjunto (entre paréntesis, cantidad de cajas reales)."""
    return pd.DataFrame({s: {n: f"{v[0]} (n={v[1]})" for n, v in e["recall_por_tamano"].items()} for s, e in ev.items()}).T
