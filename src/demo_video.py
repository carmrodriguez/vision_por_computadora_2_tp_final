"""Demo: detección de humo sobre un video (o una secuencia de imágenes), con los
dos modelos lado a lado.

Cada modelo usa su propio umbral de confianza (ajustes_por_modelo.<modelo>.conf
en config.yaml) y se muestra en pantalla su latencia por cuadro (ms y FPS,
promedio móvil de los últimos cuadros).

Uso (ejemplos):
    python -m src.demo_video --video incendio.mp4 --out demo.mp4
    python -m src.demo_video --imagenes datasets/wildfire_smoke_camara/test/images --fps 2 --out demo.mp4
    python -m src.demo_video --modelos yolov8 --video incendio.mp4 --out demo_yolov8.mp4
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.datos import descargar_pesos
from src.utils import load_config

NOMBRES = {"yolov8": "YOLOv8", "rtdetr": "RT-DETR"}
COLOR_BGR = {"yolov8": (224, 125, 37), "rtdetr": (48, 114, 244)}   # mismos colores que las figuras del notebook 04
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def cargar_modelo(cfg, modelo):
    """Modelo de Ultralytics con los pesos de la Release y su umbral propio."""
    from ultralytics import RTDETR, YOLO
    pesos = descargar_pesos(cfg, modelo)
    clase = YOLO if modelo == "yolov8" else RTDETR
    ajuste = (cfg.get("ajustes_por_modelo") or {}).get(modelo) or {}
    conf = ajuste.get("conf", cfg["eval"]["conf"])
    return clase(pesos), float(conf)


def cuadros(video=None, imagenes=None, max_cuadros=None):
    """Recorre los cuadros de un video o de una carpeta de imágenes (en orden alfabético)."""
    n = 0
    if video:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"No se pudo abrir el video {video}")
        while max_cuadros is None or n < max_cuadros:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
            n += 1
        cap.release()
    else:
        for p in sorted(p for p in Path(imagenes).iterdir() if p.suffix.lower() in IMG_EXT):
            if max_cuadros is not None and n >= max_cuadros:
                break
            yield cv2.imread(str(p))
            n += 1


def anotar(frame, resultado, modelo, conf, ms):
    """Dibuja las cajas con su confianza y una franja con el modelo, el umbral y la velocidad."""
    img = frame.copy()
    color = COLOR_BGR[modelo]
    for (x1, y1, x2, y2), c in zip(resultado.boxes.xyxy.cpu().numpy(), resultado.boxes.conf.cpu().numpy()):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(img, f"humo {c:.2f}", (int(x1), max(int(y1) - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    texto = f"{NOMBRES[modelo]}  |  umbral {conf:.2f}  |  {ms:.0f} ms ({1000 / ms:.0f} FPS)" if ms else NOMBRES[modelo]
    cv2.putText(img, texto, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def generar_demo(cfg, out, modelos=("rtdetr", "yolov8"), video=None, imagenes=None, fps=None,
                 max_cuadros=None, ventana=10):
    """Genera el video de la demo con los modelos lado a lado. Devuelve la ruta del video."""
    if not video and not imagenes:
        raise ValueError("Indicar --video o --imagenes")
    cargados = {m: cargar_modelo(cfg, m) for m in modelos}
    imgsz = cfg["train"]["imgsz"]
    if fps is None:
        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) if video else 2
        fps = fps or 25
    tiempos = {m: deque(maxlen=ventana) for m in modelos}
    escritor, n = None, 0
    for frame in cuadros(video, imagenes, max_cuadros):
        paneles = []
        for m, (modelo, conf) in cargados.items():
            r = modelo.predict(frame, conf=conf, iou=cfg["eval"]["iou"], imgsz=imgsz, verbose=False)[0]
            tiempos[m].append(sum(r.speed.values()))
            paneles.append(anotar(frame, r, m, conf, float(np.mean(tiempos[m]))))
        alto = min(p.shape[0] for p in paneles)
        paneles = [cv2.resize(p, (int(p.shape[1] * alto / p.shape[0]), alto)) for p in paneles]
        lienzo = cv2.hconcat(paneles)
        if escritor is None:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            escritor = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (lienzo.shape[1], lienzo.shape[0]))
            primer_alto = lienzo.shape[:2]
        if lienzo.shape[:2] != primer_alto:     # imágenes de distinto tamaño: se ajustan al primer cuadro
            lienzo = cv2.resize(lienzo, (primer_alto[1], primer_alto[0]))
        escritor.write(lienzo)
        n += 1
    if escritor is None:
        raise ValueError("No se encontró ningún cuadro para procesar")
    escritor.release()
    print(f"Demo guardada en {out} ({n} cuadros, {fps:.1f} FPS)")
    return str(out)


def main():
    parser = argparse.ArgumentParser(description="Detección de humo sobre video, con los modelos lado a lado")
    fuente = parser.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--video", help="Video de entrada (.mp4)")
    fuente.add_argument("--imagenes", help="Carpeta de imágenes, se usan en orden alfabético como cuadros")
    parser.add_argument("--modelos", nargs="+", default=["rtdetr", "yolov8"], choices=list(NOMBRES))
    parser.add_argument("--out", default="demo.mp4", help="Video de salida con las detecciones")
    parser.add_argument("--fps", type=float, default=None, help="FPS del video de salida (por defecto, el del video o 2 para imágenes)")
    parser.add_argument("--max-cuadros", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    t0 = time.time()
    generar_demo(load_config(args.config), args.out, args.modelos, args.video, args.imagenes, args.fps, args.max_cuadros)
    print(f"Tiempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
