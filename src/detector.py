"""Detección de rostros con MediaPipe Face Detection (modelo BlazeFace).

Recibe un frame de OpenCV y devuelve, por cada rostro, el recorte y sus
coordenadas. Lo usan tanto la captura del dataset como la aplicación en vivo,
para que el modelo se entrene con el mismo tipo de recorte que verá después.
"""
import urllib.request

import cv2
import mediapipe as mp

import config

# Modelo oficial de MediaPipe para rostros a corta distancia (hasta unos 2 m),
# que es el caso de una webcam. Pesa 230 KB. La API actual de MediaPipe (Tasks)
# no lo incluye en el paquete: se descarga una sola vez y queda en models/.
URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
              "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
RUTA_MODELO_DETECTOR = config.RAIZ / "models" / "blaze_face_short_range.tflite"


def _obtener_modelo():
    """Devuelve los bytes del modelo de detección; lo descarga si todavía no existe."""
    if not RUTA_MODELO_DETECTOR.exists():
        print("Descargando el modelo de detección de rostros (solo la primera vez)...")
        try:
            with urllib.request.urlopen(URL_MODELO, timeout=30) as respuesta:
                datos = respuesta.read()
        except OSError as error:
            raise RuntimeError(
                "No se pudo descargar el modelo de detección. Descárguelo manualmente desde "
                f"{URL_MODELO} y guárdelo como {RUTA_MODELO_DETECTOR}."
            ) from error
        # Se escribe solo cuando la descarga terminó completa, para no dejar un archivo a medias.
        RUTA_MODELO_DETECTOR.parent.mkdir(parents=True, exist_ok=True)
        RUTA_MODELO_DETECTOR.write_bytes(datos)
    return RUTA_MODELO_DETECTOR.read_bytes()


class DetectorRostros:
    def __init__(self, confianza_minima=0.5, margen=0.0):
        # Margen: fracción que se agrega a cada lado de la caja. Se usa la caja
        # de MediaPipe tal cual (de las cejas al mentón): con un margen del 20 %
        # entraban el cabello, la gorra y la ropa, y el modelo aprendía a
        # reconocer esos elementos en lugar del rostro.
        self.margen = margen
        opciones = mp.tasks.vision.FaceDetectorOptions(
            # El modelo se entrega como bytes: evita fallos con rutas que tienen tildes en Windows.
            base_options=mp.tasks.BaseOptions(model_asset_buffer=_obtener_modelo()),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,  # cada frame se analiza de forma independiente
            min_detection_confidence=confianza_minima,
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(opciones)

    def detectar(self, frame_bgr):
        """Devuelve una lista de pares (rostro_recortado_bgr, (x, y, ancho, alto))."""
        alto, ancho = frame_bgr.shape[:2]
        # MediaPipe trabaja en RGB y OpenCV entrega BGR
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        resultado = self._detector.detect(imagen)

        rostros = []
        for deteccion in resultado.detections:
            caja = deteccion.bounding_box  # en píxeles: origin_x, origin_y, width, height
            dx, dy = int(caja.width * self.margen), int(caja.height * self.margen)
            # La caja ampliada se limita a los bordes del frame
            x1, y1 = max(caja.origin_x - dx, 0), max(caja.origin_y - dy, 0)
            x2 = min(caja.origin_x + caja.width + dx, ancho)
            y2 = min(caja.origin_y + caja.height + dy, alto)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue  # recorte demasiado pequeño para ser útil
            rostros.append((frame_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2 - x1, y2 - y1)))
        return rostros

    def cerrar(self):
        """Libera los recursos nativos de MediaPipe."""
        self._detector.close()
