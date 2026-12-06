"""Captura de rostros para armar el dataset, desde la webcam, un video grabado o una carpeta de fotos.

Guarda los rostros ya recortados por el mismo detector que usa la aplicación,
de modo que el modelo se entrena con el mismo tipo de recorte que verá en vivo.

Ejemplos (desde la raíz del proyecto):
    python scripts/capturar_rostros.py --nombre jeremy
    python scripts/capturar_rostros.py --nombre alexis --video data/videos/alexis.mp4
    python scripts/capturar_rostros.py --desconocido --nombre invitado1 --cantidad 60
    python scripts/capturar_rostros.py --desconocido --nombre sintetico --imagenes data/no_registrados --cantidad 400

Con la webcam: ESPACIO inicia o pausa la captura, Q termina. Con --espera 5 inicia sola a los 5 segundos.
"""
import argparse
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))  # permite importar los módulos de src/

import config  # noqa: E402
from detector import DetectorRostros  # noqa: E402

EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png"}
ANCHO_MINIMO = 80  # se descartan rostros muy lejanos (menos de 80 px de ancho)
LADO_MAXIMO = 320  # los recortes más grandes se reducen: el modelo trabaja a 224 px


def abrir_camara(indice):
    # Misma configuración de cámara que la aplicación principal (640x480).
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camara = cv2.VideoCapture(indice, backend)
    if not camara.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {indice}. Revise CAMERA_INDEX en el archivo .env.")
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camara


def rostro_valido(detecciones):
    """Devuelve el recorte si hay exactamente un rostro y es suficientemente grande; si no, None."""
    # Solo se acepta un único rostro: así ninguna otra persona que aparezca
    # en la imagen queda etiquetada con este nombre.
    if len(detecciones) != 1:
        return None
    rostro, (_, _, ancho, _) = detecciones[0]
    return limitar_tamano(rostro) if ancho >= ANCHO_MINIMO else None


def limitar_tamano(rostro):
    """Reduce los recortes muy grandes (videos en alta resolución grabados de cerca)."""
    # Un video 1080p tomado de cerca da recortes de hasta 1080 px; guardarlos así
    # ocupa mucha memoria y disco sin aportar nada, porque el modelo los lleva a 224 px.
    lado = max(rostro.shape[:2])
    if lado <= LADO_MAXIMO:
        return rostro
    escala = LADO_MAXIMO / lado
    return cv2.resize(rostro, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)


def guardar_rostro(rostro, carpeta, nombre, sesion, numero):
    # El nombre lleva la sesión y un número creciente: el orden alfabético coincide con el
    # orden de captura, y el notebook lo usa para separar entrenamiento, validación y prueba.
    ruta = carpeta / f"{nombre}_{sesion}_{numero:04d}.jpg"
    # imencode + tofile soporta rutas con tildes en Windows (imwrite no).
    cv2.imencode(".jpg", rostro)[1].tofile(str(ruta))


def capturar_de_camara(carpeta, nombre, cantidad, intervalo, detector, espera=0.0):
    """Captura en vivo: guarda un rostro cada `intervalo` segundos mientras la captura está activa."""
    sesion = datetime.now().strftime("%Y%m%d_%H%M%S")
    camara = abrir_camara(config.CAMERA_INDEX)
    guardados, capturando, ultima_captura = 0, False, 0.0
    # Con --espera la captura arranca sola tras una cuenta regresiva, sin tocar el teclado.
    inicio_automatico = time.time() + espera if espera > 0 else None
    ventana = "Captura de rostros (Q para salir)"
    cv2.namedWindow(ventana)
    cv2.setWindowProperty(ventana, cv2.WND_PROP_TOPMOST, 1)  # la ventana queda al frente
    print("ESPACIO inicia o pausa la captura. Q termina.")
    try:
        while guardados < cantidad:
            ok, frame = camara.read()
            if not ok:
                print("No se recibió imagen de la cámara.")
                break
            frame = cv2.flip(frame, 1)  # efecto espejo, igual que la aplicación
            detecciones = detector.detectar(frame)

            rostro = rostro_valido(detecciones)
            ahora = time.time()
            if inicio_automatico and ahora >= inicio_automatico:
                capturando, inicio_automatico = True, None
            if capturando and rostro is not None and ahora - ultima_captura >= intervalo:
                guardar_rostro(rostro, carpeta, nombre, sesion, guardados)
                guardados += 1
                ultima_captura = ahora

            for _, (x, y, w, h) in detecciones:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            if capturando:
                estado = "CAPTURANDO"
            elif inicio_automatico:
                estado = f"EMPIEZA EN {int(inicio_automatico - ahora) + 1} s"
            else:
                estado = "EN PAUSA (ESPACIO)"
            cv2.putText(frame, f"{estado}  {guardados}/{cantidad}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
            cv2.imshow(ventana, frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            if tecla == ord(" "):
                capturando, inicio_automatico = not capturando, None
    finally:
        camara.release()
        cv2.destroyAllWindows()
    return guardados


def extraer_de_video(ruta_video, carpeta, nombre, cantidad, detector):
    """Guarda hasta `cantidad` rostros repartidos a lo largo de todo un video grabado."""
    video = cv2.VideoCapture(str(ruta_video))
    if not video.isOpened():
        raise RuntimeError(f"No se pudo abrir el video {ruta_video}.")
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    # Se analiza un frame de cada `paso`: el triple de los necesarios, porque
    # no todos tendrán un rostro válido.
    paso = max(1, total // (cantidad * 3))
    validos, indice = [], 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        indice += 1
        if indice % paso == 0:
            rostro = rostro_valido(detector.detectar(frame))
            if rostro is not None:
                validos.append(rostro)
    video.release()
    if not validos:
        return 0

    # De los rostros válidos se eligen `cantidad` equidistantes, para cubrir
    # todo el video y no solo su comienzo.
    posiciones = np.linspace(0, len(validos) - 1, min(cantidad, len(validos)), dtype=int)
    # El nombre del video identifica la sesión; repetir la extracción sobrescribe en lugar de duplicar.
    sesion = re.sub(r"[^A-Za-z0-9]+", "-", ruta_video.stem).strip("-")
    for numero, posicion in enumerate(posiciones):
        guardar_rostro(validos[posicion], carpeta, nombre, sesion, numero)
    return len(posiciones)


def extraer_de_imagenes(carpeta_origen, carpeta, nombre, cantidad, detector):
    """Guarda el rostro de cada fotografía de una carpeta (se asume una persona distinta por imagen)."""
    rutas = sorted(p for p in carpeta_origen.iterdir() if p.suffix.lower() in EXTENSIONES_IMAGEN)
    sesion = re.sub(r"[^A-Za-z0-9]+", "-", carpeta_origen.name).strip("-")
    guardados = 0
    for ruta in rutas:
        if guardados >= cantidad:
            break
        # imdecode + fromfile soporta rutas con tildes en Windows (imread no).
        imagen = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)
        if imagen is None:
            continue  # el archivo no es una imagen válida
        # Misma regla que en los videos: un único rostro y de tamaño suficiente.
        rostro = rostro_valido(detector.detectar(imagen))
        if rostro is not None:
            guardar_rostro(rostro, carpeta, nombre, sesion, guardados)
            guardados += 1
    return guardados


def leer_argumentos():
    parser = argparse.ArgumentParser(description="Captura rostros desde la webcam, un video o una carpeta de fotos.")
    parser.add_argument("--nombre", required=True,
                        help="Nombre de la persona, sin espacios ni tildes (será el nombre de la clase).")
    parser.add_argument("--cantidad", type=int, default=200, help="Número de rostros a guardar.")
    parser.add_argument("--intervalo", type=float, default=0.2,
                        help="Solo webcam: segundos entre capturas, para no guardar frames casi idénticos.")
    parser.add_argument("--espera", type=float, default=0.0,
                        help="Solo webcam: segundos de cuenta regresiva tras los que la captura inicia sola (0 = con ESPACIO).")
    parser.add_argument("--video", help="Ruta de un video grabado; si se indica, no se usa la webcam.")
    parser.add_argument("--imagenes", help="Carpeta con fotografías, una persona por imagen; si se indica, no se usa la webcam.")
    parser.add_argument("--desconocido", action="store_true",
                        help="Guarda en data/desconocidos en lugar de crear una clase.")
    return parser.parse_args()


def main():
    args = leer_argumentos()
    nombre = args.nombre.strip().lower()

    if args.desconocido:
        carpeta = RAIZ / "data" / "desconocidos"
    else:
        carpeta = RAIZ / "data" / "conocidos" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    print(f"Destino: {carpeta}")

    detector = DetectorRostros()
    try:
        if args.video:
            guardados = extraer_de_video(Path(args.video), carpeta, nombre, args.cantidad, detector)
        elif args.imagenes:
            guardados = extraer_de_imagenes(Path(args.imagenes), carpeta, nombre, args.cantidad, detector)
        else:
            guardados = capturar_de_camara(carpeta, nombre, args.cantidad, args.intervalo, detector, args.espera)
    finally:
        detector.cerrar()

    print(f"Se guardaron {guardados} rostros en {carpeta}")


if __name__ == "__main__":
    main()
