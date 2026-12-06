"""Demo: detección de humo con los dos modelos lado a lado.

Dos formas de uso:

* `generar_demo`: un video (o una carpeta de imágenes) procesado cuadro por
  cuadro con los modelos lado a lado. También desde la terminal:

      python -m src.demo_video --video incendio.mp4 --out demo.mp4
      python -m src.demo_video --imagenes datasets/wildfire_smoke_camara/test/images --fps 2 --out demo.mp4

* `generar_demo_guion`: el video de presentación de ~2 minutos, armado con una
  lista de escenas (placas de texto, imágenes con los modelos lado a lado y una
  tabla de resultados). Se usa desde el notebook 04, sección 13.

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
            escritor = _Escritor(out, fps, (lienzo.shape[1], lienzo.shape[0]))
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
# Demo 2: video de presentación armado por escenas (1920x1080, H.264)
# --------------------------------------------------------------------------
W, H = 1920, 1080
MARGEN = 80
PALETA = {
    "fondo_arriba": (22, 27, 36), "fondo_abajo": (9, 11, 15),
    "tarjeta": (23, 28, 36), "linea": (48, 56, 68),
    "texto": (242, 244, 247), "suave": (154, 164, 178),
    "yolov8": (37, 125, 224), "rtdetr": (244, 114, 48), "real": (52, 199, 89),
}
URL_INTER = "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz,wght%5D.ttf"
_FUENTES = {}


def _ruta_inter():
    """Inter (Google Fonts, licencia OFL): se descarga una vez a ~/.cache; si no hay red, se usa DejaVu Sans."""
    destino = Path.home() / ".cache" / "tp_vpc2" / "Inter.ttf"
    if not destino.exists():
        try:
            import urllib.request
            destino.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL_INTER, destino)
        except Exception:
            return None
    return destino


def fuente(tam, peso=400):
    """Fuente Inter del tamaño y peso pedidos (400 normal, 600 semibold, 700 bold, 800 extrabold)."""
    clave = (tam, peso)
    if clave not in _FUENTES:
        ruta = _ruta_inter()
        try:
            f = ImageFont.truetype(str(ruta), tam)
            ejes = f.get_variation_axes()
            f.set_variation_by_axes([peso if e["name"] == b"Weight" else min(max(tam, e["minimum"]), e["maximum"])
                                     for e in ejes])
        except Exception:
            f = _fuente(tam, negrita=peso >= 600)
        _FUENTES[clave] = f
    return _FUENTES[clave]


def _fondo():
    """Degradé vertical oscuro con un leve brillo arriba a la izquierda."""
    y = np.linspace(0, 1, H)[:, None, None]
    a, b = np.array(PALETA["fondo_arriba"]), np.array(PALETA["fondo_abajo"])
    img = (a * (1 - y) + b * y) * np.ones((1, W, 1))
    yy, xx = np.mgrid[0:H, 0:W]
    brillo = np.exp(-(((xx - 300) / 900) ** 2 + ((yy - 100) / 600) ** 2))[..., None]
    img = img + brillo * np.array([14, 18, 30])
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))   # RGB: así ImageDraw "RGBA" mezcla las transparencias


def _pastilla(d, xy, texto, f, color_fondo, color_texto=(255, 255, 255), pad=(14, 7), radio=None):
    """Etiqueta redondeada. Devuelve el ancho total."""
    x, y = xy
    l, t, r, b = d.textbbox((0, 0), texto, font=f)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    d.rounded_rectangle((x, y, x + w, y + h), radius=radio if radio is not None else h // 2, fill=color_fondo)
    d.text((x + pad[0] - l, y + pad[1] - t), texto, font=f, fill=color_texto)
    return w


def _encabezado(lienzo, capitulo, titulo, subtitulo=None):
    d = ImageDraw.Draw(lienzo, "RGBA")
    _pastilla(d, (MARGEN, 56), capitulo.upper(), fuente(20, 700), (255, 255, 255, 28), PALETA["suave"])
    d.text((MARGEN, 104), titulo, font=fuente(52, 800), fill=PALETA["texto"])
    if subtitulo:
        d.text((MARGEN, 172), subtitulo, font=fuente(26, 400), fill=PALETA["suave"])


def _panel(frame_bgr, resultado, modelo, conf, ms, gt_xywhn, tam):
    """Imagen con las detecciones dibujadas con estilo. Devuelve (panel RGB, máscara de bordes redondeados)."""
    pw, ph = tam
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    k = min(pw / img.width, ph / img.height)
    img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
    panel = Image.new("RGB", (pw, ph), (0, 0, 0))
    ox, oy = (pw - img.width) // 2, (ph - img.height) // 2
    panel.paste(img, (ox, oy))
    d = ImageDraw.Draw(panel, "RGBA")
    color = PALETA[modelo]
    if gt_xywhn is not None:
        for x, y, bw, bh in np.asarray(gt_xywhn, dtype=float).reshape(-1, 4):
            caja = (ox + (x - bw / 2) * img.width, oy + (y - bh / 2) * img.height,
                    ox + (x + bw / 2) * img.width, oy + (y + bh / 2) * img.height)
            d.rounded_rectangle(caja, radius=6, outline=PALETA["real"] + (255,), width=3)
    xyxyn = resultado.boxes.xyxyn.cpu().numpy() if hasattr(resultado.boxes, "xyxyn") else None
    if xyxyn is None:
        xyxyn = resultado.boxes.xyxy.cpu().numpy() / np.array([frame_bgr.shape[1], frame_bgr.shape[0]] * 2)
    for (x1, y1, x2, y2), c in zip(xyxyn, resultado.boxes.conf.cpu().numpy()):
        caja = (ox + x1 * img.width, oy + y1 * img.height, ox + x2 * img.width, oy + y2 * img.height)
        d.rounded_rectangle(caja, radius=6, fill=color + (40,), outline=color + (255,), width=4)
        f = fuente(20, 700)
        etiqueta = f"humo {c:.0%}"
        l, t, r, b = d.textbbox((0, 0), etiqueta, font=f)
        ty = caja[1] - (b - t) - 18 if caja[1] - (b - t) - 18 > 0 else caja[3] + 6
        _pastilla(d, (caja[0], ty), etiqueta, f, color + (235,), pad=(10, 5), radio=6)
    # Franja inferior semitransparente con el modelo y la velocidad
    d.rectangle((0, ph - 64, pw, ph), fill=(10, 12, 16, 190))
    d.ellipse((22, ph - 42, 42, ph - 22), fill=color + (255,))
    d.text((54, ph - 49), NOMBRES[modelo], font=fuente(28, 700), fill=PALETA["texto"])
    detalle = f"umbral {conf:.2f}" + (f"   ·   {ms:.0f} ms   ·   {1000 / ms:.0f} FPS" if ms else "")
    f = fuente(22, 500)
    l, t, r, b = d.textbbox((0, 0), detalle, font=f)
    d.text((pw - 24 - (r - l), ph - 45), detalle, font=f, fill=PALETA["suave"])
    mascara = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mascara).rounded_rectangle((0, 0, pw - 1, ph - 1), radius=22, fill=255)
    return panel, mascara


def _leyenda(d, y, modelos, real=True):
    x = MARGEN
    f = fuente(22, 500)
    items = [("Humo real", PALETA["real"])] * real + [(f"Detección {NOMBRES[m]}", PALETA[m]) for m in modelos]
    for texto, color in items:
        d.rounded_rectangle((x, y + 4, x + 26, y + 24), radius=5, outline=color + (255,), width=3)
        d.text((x + 38, y), texto, font=f, fill=PALETA["suave"])
        x += 38 + d.textlength(texto, font=f) + 48


def _cuadro_imagenes(fondo, capitulo, titulo, subtitulo, frame, cargados, cfg, tiempos, gt):
    lienzo = fondo.copy()
    _encabezado(lienzo, capitulo, titulo, subtitulo)
    n = len(cargados)
    gap = 40
    pw = (W - 2 * MARGEN - gap * (n - 1)) // n
    ph = min(int(pw * 0.75), 700)
    y0 = 240
    for i, (m, (modelo, conf)) in enumerate(cargados.items()):
        r = modelo.predict(frame, conf=conf, iou=cfg["eval"]["iou"], imgsz=cfg["train"]["imgsz"], verbose=False)[0]
        tiempos[m].append(sum(r.speed.values()))
        p, mascara = _panel(frame, r, m, conf, float(np.mean(tiempos[m])), gt, (pw, ph))
        lienzo.paste(p, (MARGEN + i * (pw + gap), y0), mascara)
    _leyenda(ImageDraw.Draw(lienzo, "RGBA"), y0 + ph + 30, list(cargados))
    return lienzo


def _cuadro_placa(fondo, capitulo, titulo, lineas, pie, modelos):
    lienzo = fondo.copy()
    d = ImageDraw.Draw(lienzo, "RGBA")
    _pastilla(d, (MARGEN, 200), capitulo.upper(), fuente(22, 700), (255, 255, 255, 28), PALETA["suave"])
    d.text((MARGEN, 256), titulo, font=fuente(72, 800), fill=PALETA["texto"])
    # Línea de acento con los colores de los modelos
    x = MARGEN
    for m in modelos:
        d.rounded_rectangle((x, 360, x + 120, 368), radius=4, fill=PALETA[m] + (255,))
        x += 132
    y = 420
    for l in lineas:
        vineta = l.lstrip().startswith("·")
        texto = l.strip().lstrip("·").strip()
        color = next((PALETA[m] for m in modelos if texto.startswith(NOMBRES[m])), PALETA["suave"])
        sangria = 40 if vineta else 0
        if vineta:
            d.ellipse((MARGEN + 8, y + 13, MARGEN + 22, y + 27), fill=color + (255,))
        d.text((MARGEN + sangria, y), texto, font=fuente(32, 600 if vineta else 400),
               fill=PALETA["texto"] if vineta else PALETA["suave"])
        y += 56
    if pie:
        d.text((MARGEN, H - 110), pie, font=fuente(22, 500), fill=PALETA["suave"])
    return lienzo


def _cuadro_tabla(fondo, capitulo, titulo, encabezado, filas, pie, modelos):
    """Tabla en una tarjeta; en cada dataset se resalta el mejor valor de cada métrica."""
    lienzo = fondo.copy()
    _encabezado(lienzo, capitulo, titulo, None)
    d = ImageDraw.Draw(lienzo, "RGBA")
    x0, y0, x1 = MARGEN, 220, W - MARGEN
    alto_fila = 84
    d.rounded_rectangle((x0, y0, x1, y0 + alto_fila * (len(filas) + 1) + 20), radius=24, fill=PALETA["tarjeta"] + (255,))
    anchos = [0.20, 0.20] + [0.60 / (len(encabezado) - 2)] * (len(encabezado) - 2)
    xs = [x0 + 40 + sum(anchos[:i]) * (x1 - x0 - 80) for i in range(len(encabezado))]
    for xi, h in zip(xs, encabezado):
        d.text((xi, y0 + 32), h.upper(), font=fuente(20, 700), fill=PALETA["suave"])
    # mejor valor por dataset y columna (mayor es mejor salvo la latencia)
    mejores = {}
    for j in range(2, len(encabezado)):
        for ds in {f[1] for f in filas}:
            vals = [(float(str(f[j]).split()[0]), i) for i, f in enumerate(filas) if f[1] == ds]
            if len(vals) > 1:
                mejor = min(vals) if "latencia" in encabezado[j].lower() else max(vals)
                if sum(v == mejor[0] for v, _ in vals) == 1:      # en caso de empate no se resalta
                    mejores[(mejor[1], j)] = True
    nombre_a_modelo = {NOMBRES[m]: m for m in modelos}
    for i, f in enumerate(filas):
        y = y0 + alto_fila * (i + 1) + 10
        d.line((x0 + 30, y - 4, x1 - 30, y - 4), fill=PALETA["linea"], width=1)
        for j, (xi, v) in enumerate(zip(xs, f)):
            if j == 0:
                color = PALETA.get(nombre_a_modelo.get(v, ""), PALETA["texto"])
                d.ellipse((xi, y + 24, xi + 18, y + 42), fill=color + (255,))
                d.text((xi + 32, y + 18), str(v), font=fuente(30, 700), fill=PALETA["texto"])
            elif mejores.get((i, j)):
                _pastilla(d, (xi - 12, y + 12), str(v), fuente(30, 800), (255, 255, 255, 26), PALETA["texto"], pad=(12, 6), radio=10)
            else:
                d.text((xi, y + 18), str(v), font=fuente(30, 500 if j > 1 else 400), fill=PALETA["texto"] if j > 1 else PALETA["suave"])
    if pie:
        d.text((MARGEN, H - 110), pie, font=fuente(22, 500), fill=PALETA["suave"])
    return lienzo


def duracion_video(ruta):
    """Duración en segundos de un video (cantidad de cuadros / FPS)."""
    cap = cv2.VideoCapture(str(ruta))
    n, fps_v = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not n or not fps_v:
        raise ValueError(f"No se pudo leer el video {ruta}")
    return n / fps_v


def _pegar_video(lienzo, cuadro_bgr, caja):
    """Pega un cuadro de video centrado en caja=(x0, y0, x1, y1), sin deformarlo y con bordes redondeados."""
    x0, y0, x1, y1 = caja
    img = Image.fromarray(cv2.cvtColor(cuadro_bgr, cv2.COLOR_BGR2RGB))
    k = min((x1 - x0) / img.width, (y1 - y0) / img.height)
    img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
    mascara = Image.new("L", img.size, 0)
    ImageDraw.Draw(mascara).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius=22, fill=255)
    lienzo.paste(img, (x0 + (x1 - x0 - img.width) // 2, y0 + (y1 - y0 - img.height) // 2), mascara)


def _a_bgr(lienzo):
    return cv2.cvtColor(np.asarray(lienzo), cv2.COLOR_RGB2BGR)


class _Escritor:
    """Escribe cuadros BGR en un mp4. Con ffmpeg los manda directo a H.264 de alta calidad (sin pasar
    por un mp4v intermedio, que suaviza textos y números); sin ffmpeg usa el mp4v de OpenCV."""

    def __init__(self, out, fps, tam, crf=16):
        import shutil, subprocess
        self.out, self.proc, self.cv = str(out), None, None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{tam[0]}x{tam[1]}", "-r", str(fps), "-i", "-",
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                 "-tune", "stillimage", "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.out],
                stdin=subprocess.PIPE)
            self.formato = "H.264"
        else:
            self.cv = cv2.VideoWriter(self.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, tam)
            self.formato = "mp4v (no se encontró ffmpeg para pasarlo a H.264)"

    def write(self, img):
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
        else:
            self.cv.write(img)

    def release(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg no pudo escribir {self.out}")
        else:
            self.cv.release()


def generar_demo_guion(cfg, out, escenas, cargados, fps=24, ventana=10, fundido=0.4):
    """Arma el video de presentación (1920x1080) a partir de una lista de escenas. Cada escena es un dict:

    * {"tipo": "placa", "titulo": str, "lineas": [str], "pie": str, "segundos": float}
      (las líneas que empiezan con "·" se muestran como viñetas; si empiezan con el nombre de un
      modelo, la viñeta toma su color)
    * {"tipo": "imagenes", "titulo": str, "subtitulo": str, "imagenes": [(ruta, gt_xywhn o None)],
       "segundos_por_imagen": float}
    * {"tipo": "tabla", "titulo": str, "encabezado": [str], "filas": [[...]], "pie": str, "segundos": float}
    * {"tipo": "video", "titulo": str, "subtitulo": str, "ruta": str}: inserta completo un video ya generado
      (por ejemplo, el de `generar_demo`) con su velocidad original

    Opcional en cada escena: "capitulo" (la etiqueta chica sobre el título). Entre cuadros hay un fundido
    de `fundido` segundos y abajo una barra de progreso. `cargados` es {modelo: (modelo_ultralytics, umbral)}.
    Devuelve la ruta del video.
    """
    fondo = _fondo()
    modelos = list(cargados)
    tiempos = {m: deque(maxlen=ventana) for m in cargados}
    capitulos_def = {"placa": "Introducción", "tabla": "Resumen", "imagenes": "Escena", "video": "Demo"}

    # Duración total, para la barra de progreso
    def dur(e):
        if e["tipo"] == "video":
            return duracion_video(e["ruta"])
        return e["segundos"] if e["tipo"] != "imagenes" else e["segundos_por_imagen"] * len(e["imagenes"])
    total = sum(dur(e) for e in escenas)
    n_total = int(round(total * fps))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    escritor = _Escritor(out, fps, (W, H))
    estado = {"n": 0, "previo": None}
    n_fundido = max(1, int(round(fundido * fps)))

    def barra(img, n):
        img = img.copy()
        img[H - 6:, :] = (img[H - 6:, :] * 0.4).astype(np.uint8)
        x = int(W * n / max(1, n_total))
        img[H - 6:, :x] = PALETA["texto"][::-1]
        return img

    def poner(lienzo, segundos, fundir=True):
        img = _a_bgr(lienzo)
        n = max(1, int(round(segundos * fps)))
        for i in range(n):
            if fundir and estado["previo"] is not None and i < n_fundido:
                a = (i + 1) / (n_fundido + 1)
                cuadro = cv2.addWeighted(img, a, estado["previo"], 1 - a, 0)
            else:
                cuadro = img
            escritor.write(barra(cuadro, estado["n"]))
            estado["n"] += 1
        estado["previo"] = img

    for k, e in enumerate(escenas, start=1):
        cap = f'{k:02d} · {e.get("capitulo", capitulos_def[e["tipo"]])}'
        if e["tipo"] == "placa":
            poner(_cuadro_placa(fondo, cap, e["titulo"], e.get("lineas", ()), e.get("pie"), modelos), e["segundos"])
        elif e["tipo"] == "tabla":
            poner(_cuadro_tabla(fondo, cap, e["titulo"], e["encabezado"], e["filas"], e.get("pie"), modelos), e["segundos"])
        elif e["tipo"] == "imagenes":
            for ruta, gt in e["imagenes"]:
                frame = cv2.imread(str(ruta))
                poner(_cuadro_imagenes(fondo, cap, e["titulo"], e.get("subtitulo"), frame, cargados, cfg, tiempos, gt),
                      e["segundos_por_imagen"])
        elif e["tipo"] == "video":
            base = fondo.copy()
            _encabezado(base, cap, e["titulo"], e.get("subtitulo"))
            _leyenda(ImageDraw.Draw(base, "RGBA"), H - 80, modelos, real=False)
            capv = cv2.VideoCapture(str(e["ruta"]))
            fps_v = capv.get(cv2.CAP_PROP_FPS) or fps
            primero, t_fuente = True, 0.0
            while True:
                ok, cuadro = capv.read()
                if not ok:
                    break
                lienzo = base.copy()
                _pegar_video(lienzo, cuadro, (MARGEN, 240, W - MARGEN, H - 110))
                # se respeta la duración original: cada cuadro dura 1/fps_v, redondeado al fps de salida
                t_fuente += 1 / fps_v
                seg = (round(t_fuente * fps) - round((t_fuente - 1 / fps_v) * fps)) / fps
                if seg > 0:
                    poner(lienzo, seg, fundir=primero)
                    primero = False
            capv.release()
            if primero:
                raise ValueError(f"No se pudo leer el video {e['ruta']}")
        else:
            raise ValueError(f"Tipo de escena desconocido: {e['tipo']}")
    escritor.release()
    print(f"Demo guardada en {out} ({estado['n'] / fps:.0f} s, {len(escenas)} escenas, 1920x1080, {escritor.formato})")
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
