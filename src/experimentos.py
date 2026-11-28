"""Funciones para los experimentos de YOLO (notebook 02a).
Reciben un modelo de Ultralytics, así que también sirven para RT-DETR."""
import numpy as np
import pandas as pd


def metricas_val(model, data_yaml, imgsz):
    """mAP50, mAP50-95, precisión, recall y F1 en validación.
    No se pasa conf: el mAP recorre todos los umbrales de confianza."""
    r = model.val(data=data_yaml, imgsz=imgsz, split="val", plots=False, verbose=False)
    p, rec = r.box.mp, r.box.mr
    f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
    return {"mAP50": r.box.map50, "mAP50-95": r.box.map, "P": p, "R": rec, "F1": f1}


def latencia(model, imagenes, imgsz, warmup=10):
    """Milisegundos por imagen con batch 1 (preproceso + inferencia + postproceso).
    Las primeras `warmup` imágenes no se cuentan (la GPU todavía está arrancando)."""
    tiempos = []
    for i, img in enumerate(imagenes):
        r = model.predict(img, imgsz=imgsz, verbose=False)[0]
        if i >= warmup:
            tiempos.append(sum(r.speed.values()))
    ms = float(np.mean(tiempos))
    return {"latencia_ms": ms, "FPS": 1000 / ms}


def parametros(model):
    """Cantidad de parámetros del modelo, en millones."""
    return sum(p.numel() for p in model.model.parameters()) / 1e6


def chequeo_loss(results_csv, ventana=5, tolerancia=0.01):
    """Control de la curva de error: compara el promedio de las últimas `ventana`
    épocas con el de las `ventana` anteriores, para el loss de train y el de validación."""
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    cambio = {}
    for parte in ("train", "val"):
        total = df[[c for c in df.columns if c.startswith(f"{parte}/") and c.endswith("_loss")]].sum(axis=1)
        ultimas, anteriores = total.iloc[-ventana:].mean(), total.iloc[-2 * ventana:-ventana].mean()
        cambio[parte] = (ultimas - anteriores) / anteriores
    if cambio["val"] < -tolerancia:
        diagnostico = "seguía bajando: probar más épocas o más patience"
    elif cambio["val"] > tolerancia and cambio["train"] < 0:
        diagnostico = "sobreajuste: quedarse con best.pt"
    else:
        diagnostico = "convergió"
    return {"cambio_loss_train": cambio["train"], "cambio_loss_val": cambio["val"],
            "diagnostico": diagnostico}
