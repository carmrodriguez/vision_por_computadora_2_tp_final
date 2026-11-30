"""Demo: detección de humo con los dos modelos lado a lado.

Dos formas de uso:

* `generar_demo`: un video (o una carpeta de imágenes) procesado cuadro por
  cuadro con los modelos lado a lado. También desde la terminal:

      python -m src.demo_video --video incendio.mp4 --out demo.mp4
      python -m src.demo_video --imagenes datasets/wildfire_smoke_camara/test/images --fps 2 --out demo.mp4

* `generar_demo_guion`: el video de presentación de ~2 minutos, armado con una
  lista de escenas (placas de texto, imágenes con los modelos lado a lado y una
  tabla de resultados). Se usa desde el notebook 04, sección 12.

Cada modelo usa su propio umbral de confianza (ajustes_por_modelo.<modelo>.conf
en config.yaml) y se muestra su latencia por cuadro (ms y FPS, promedio móvil).
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.datos import descargar_pesos
from src.utils import load_config

NOMBRES = {"yolov8": "YOLOv8", "rtdetr": "RT-DETR"}
COLOR_BGR = {"yolov8": (224, 125, 37), "rtdetr": (48, 114, 244)}   # mismos colores que las figuras del notebook 04
VERDE_BGR = (60, 200, 60)                                          # caja real
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PANEL = (640, 480)                                                 # ancho y alto de cada panel en el guion


# --------------------------------------------------------------------------
# Texto (PIL, para poder escribir tildes y eñes)
# --------------------------------------------------------------------------
def _fuente(tam, negrita=False):
    try:
        from matplotlib import font_manager
        ruta = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                                 weight="bold" if negrita else "normal"))
        return ImageFont.truetype(ruta, tam)
    except Exception:
        return ImageFont.load_default()


def escribir(img, lineas, xy, tam=22, color=(255, 255, 255), negrita=False, interlineado=1.35):
    """Escribe una o varias líneas sobre una imagen BGR (devuelve una imagen nueva)."""
    lineas = [lineas] if isinstance(lineas, str) else lineas
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = _fuente(tam, negrita)
    x, y = xy
    for l in lineas:
        d.text((x, y), l, font=f, fill=color[::-1] if len(color) == 3 else color)
        y += int(tam * interlineado)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
# Modelos y paneles
# --------------------------------------------------------------------------
def cargar_modelo(cfg, modelo):
    """Modelo de Ultralytics con los pesos de la Release y su umbral propio."""
    from ultralytics import RTDETR, YOLO
    pesos = descargar_pesos(cfg, modelo)
    clase = YOLO if modelo == "yolov8" else RTDETR
    ajuste = (cfg.get("ajustes_por_modelo") or {}).get(modelo) or {}
    conf = ajuste.get("conf", cfg["eval"]["conf"])
    return clase(pesos), float(conf)


def anotar(frame, resultado, modelo, conf, ms, gt_xywhn=None):
    """Cajas predichas (color del modelo, con su confianza), cajas reales opcionales (verde)
    y una franja superior con el modelo, el umbral y la velocidad."""
    img = frame.copy()
    h, w = img.shape[:2]
    if gt_xywhn is not None:
        for x, y, bw, bh in np.asarray(gt_xywhn, dtype=float).reshape(-1, 4):
            cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                          (int((x + bw / 2) * w), int((y + bh / 2) * h)), VERDE_BGR, 2)
    color = COLOR_BGR[modelo]
    for (x1, y1, x2, y2), c in zip(resultado.boxes.xyxy.cpu().numpy(), resultado.boxes.conf.cpu().numpy()):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(img, f"humo {c:.2f}", (int(x1), max(int(y1) - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.rectangle(img, (0, 0), (w, 30), (0, 0, 0), -1)
    texto = f"{NOMBRES[modelo]}  |  umbral {conf:.2f}  |  {ms:.0f} ms ({1000 / ms:.0f} FPS)" if ms else NOMBRES[modelo]
    cv2.putText(img, texto, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def lado_a_lado(frame, cargados, cfg, tiempos, gt_xywhn=None, tam_panel=None):
    """Predice con cada modelo y une los paneles anotados en una sola imagen."""
    if tam_panel:     # se lleva la imagen al tamaño del panel antes de anotar, para que textos y cajas tengan el mismo tamaño
        h, w = frame.shape[:2]
        k = min(tam_panel[0] / w, tam_panel[1] / h)
        frame = cv2.resize(frame, (max(1, int(w * k)), max(1, int(h * k))))
    paneles = []
    for m, (modelo, conf) in cargados.items():
        r = modelo.predict(frame, conf=conf, iou=cfg["eval"]["iou"], imgsz=cfg["train"]["imgsz"], verbose=False)[0]
        tiempos[m].append(sum(r.speed.values()))
        paneles.append(anotar(frame, r, m, conf, float(np.mean(tiempos[m])), gt_xywhn))
    if tam_panel:
        paneles = [_encajar(p, tam_panel) for p in paneles]
    else:
        alto = min(p.shape[0] for p in paneles)
        paneles = [cv2.resize(p, (int(p.shape[1] * alto / p.shape[0]), alto)) for p in paneles]
    return cv2.hconcat(paneles)


def _encajar(img, tam, fondo=(0, 0, 0)):
    """Escala la imagen para que entre en tam=(ancho, alto) sin deformarla y rellena con bandas."""
    W, H = tam
    h, w = img.shape[:2]
    k = min(W / w, H / h)
    chica = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))))
    lienzo = np.full((H, W, 3), fondo, dtype=np.uint8)
    y0, x0 = (H - chica.shape[0]) // 2, (W - chica.shape[1]) // 2
    lienzo[y0:y0 + chica.shape[0], x0:x0 + chica.shape[1]] = chica
    return lienzo


# --------------------------------------------------------------------------
# Demo 1: video o carpeta de imágenes, cuadro por cuadro
# --------------------------------------------------------------------------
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


def generar_demo(cfg, out, modelos=("rtdetr", "yolov8"), video=None, imagenes=None, fps=None,
                 max_cuadros=None, ventana=10):
    """Genera un video con los modelos lado a lado. Devuelve la ruta del video."""
    if not video and not imagenes:
        raise ValueError("Indicar --video o --imagenes")
    cargados = {m: cargar_modelo(cfg, m) for m in modelos}
    if fps is None:
        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) if video else 2
        fps = fps or 25
    tiempos = {m: deque(maxlen=ventana) for m in modelos}
    escritor, n = None, 0
    for frame in cuadros(video, imagenes, max_cuadros):
        lienzo = lado_a_lado(frame, cargados, cfg, tiempos)
        if escritor is None:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            primer_alto = lienzo.shape[:2]
            escritor = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (lienzo.shape[1], lienzo.shape[0]))
        if lienzo.shape[:2] != primer_alto:     # imágenes de distinto tamaño: se ajustan al primer cuadro
            lienzo = cv2.resize(lienzo, (primer_alto[1], primer_alto[0]))
        escritor.write(lienzo)
        n += 1
    if escritor is None:
        raise ValueError("No se encontró ningún cuadro para procesar")
    escritor.release()
    print(f"Demo guardada en {out} ({n} cuadros, {fps:.1f} FPS)")
    return str(out)


# --------------------------------------------------------------------------
# Demo 2: video de presentación armado por escenas
# --------------------------------------------------------------------------
def _placa(tam, titulo, lineas=(), pie=None):
    W, H = tam
    img = np.full((H, W, 3), (28, 28, 28), dtype=np.uint8)
    img = escribir(img, titulo, (60, 70), tam=40, negrita=True)
    img = escribir(img, list(lineas), (60, 150), tam=26, color=(225, 225, 225))
    if pie:
        img = escribir(img, pie, (60, H - 60), tam=20, color=(170, 170, 170))
    return img


def _con_titulo(lienzo, titulo, subtitulo=None, alto_barra=70):
    barra = np.full((alto_barra, lienzo.shape[1], 3), (28, 28, 28), dtype=np.uint8)
    barra = escribir(barra, titulo, (16, 8), tam=24, negrita=True)
    if subtitulo:
        barra = escribir(barra, subtitulo, (16, 40), tam=18, color=(200, 200, 200))
    return cv2.vconcat([barra, lienzo])


def _tabla(tam, titulo, encabezado, filas, pie=None):
    W, H = tam
    img = np.full((H, W, 3), (28, 28, 28), dtype=np.uint8)
    img = escribir(img, titulo, (60, 50), tam=36, negrita=True)
    anchos = [max(len(str(x)) for x in col) for col in zip(encabezado, *filas)]
    fmt = lambda fila: "   ".join(str(v).ljust(a) for v, a in zip(fila, anchos))
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
    try:
        from matplotlib import font_manager
        mono = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), 22)
    except Exception:
        mono = ImageFont.load_default()
    y = 130
    d.text((60, y), fmt(encabezado), font=mono, fill=(255, 255, 255)); y += 40
    for f in filas:
        d.text((60, y), fmt(f), font=mono, fill=(220, 220, 220)); y += 34
    img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    if pie:
        img = escribir(img, pie, (60, H - 80), tam=18, color=(170, 170, 170))
    return img


def generar_demo_guion(cfg, out, escenas, cargados, fps=10, ventana=10):
    """Arma el video de presentación a partir de una lista de escenas. Cada escena es un dict:

    * {"tipo": "placa", "titulo": str, "lineas": [str], "segundos": float}
    * {"tipo": "imagenes", "titulo": str, "subtitulo": str, "imagenes": [(ruta, gt_xywhn o None)],
       "segundos_por_imagen": float}
    * {"tipo": "tabla", "titulo": str, "encabezado": [str], "filas": [[...]], "pie": str, "segundos": float}

    `cargados` es {modelo: (modelo_ultralytics, umbral)}. Devuelve la ruta del video.
    """
    tam = (PANEL[0] * len(cargados), PANEL[1] + 70)
    tiempos = {m: deque(maxlen=ventana) for m in cargados}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    escritor = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, tam)
    total = 0.0

    def poner(img, segundos):
        nonlocal total
        img = cv2.resize(img, tam) if img.shape[1::-1] != tam else img
        for _ in range(max(1, round(segundos * fps))):
            escritor.write(img)
        total += segundos

    for e in escenas:
        if e["tipo"] == "placa":
            poner(_placa(tam, e["titulo"], e.get("lineas", ()), e.get("pie")), e["segundos"])
        elif e["tipo"] == "tabla":
            poner(_tabla(tam, e["titulo"], e["encabezado"], e["filas"], e.get("pie")), e["segundos"])
        elif e["tipo"] == "imagenes":
            for ruta, gt in e["imagenes"]:
                frame = cv2.imread(str(ruta))
                lienzo = lado_a_lado(frame, cargados, cfg, tiempos, gt_xywhn=gt, tam_panel=PANEL)
                poner(_con_titulo(lienzo, e["titulo"], e.get("subtitulo")), e["segundos_por_imagen"])
        else:
            raise ValueError(f"Tipo de escena desconocido: {e['tipo']}")
    escritor.release()
    print(f"Demo guardada en {out} ({total:.0f} s, {len(escenas)} escenas)")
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
