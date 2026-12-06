"""Aplicación principal: reconocimiento de personas en video en vivo.

Flujo por cada frame:
    captura -> detección -> reconocimiento -> suavizado -> visualización

Uso (desde la raíz del proyecto):
    python src/app.py
Tecla Q para salir.
"""
import os
import time
from collections import deque

import cv2
import numpy as np

import config
from detector import DetectorRostros
from reconocedor import ETIQUETA_DESCONOCIDO, ReconocedorRostros

TITULO_VENTANA = "Reconocimiento de personas (Q para salir)"
VENTANA_SUAVIZADO = 3  # número de frames que se promedian por rostro
VERDE, ROJO, BLANCO = (0, 200, 0), (0, 0, 220), (255, 255, 255)  # colores en BGR


class MedidorFPS:
    """FPS promedio de los últimos frames (más estable que 1/dt instantáneo)."""

    def __init__(self, ventana=30):
        self.marcas = deque(maxlen=ventana)

    def actualizar(self):
        self.marcas.append(time.perf_counter())
        if len(self.marcas) < 2:
            return 0.0
        return (len(self.marcas) - 1) / (self.marcas[-1] - self.marcas[0])


class SuavizadorConfianza:
    """Promedia la evidencia de cada rostro (probabilidades y similitudes) en los últimos 3 frames.

    Un frame aislado con mala luz o movimiento puede bajar la confianza y hacer
    que la etiqueta parpadee entre el nombre y "Desconocido". Al promediar tres
    frames la decisión se estabiliza con un retraso imperceptible.

    Para saber qué rostro del frame actual es el mismo del frame anterior se
    asocia cada detección con el rostro previo cuyo centro esté más cerca.
    """

    def __init__(self, ventana=VENTANA_SUAVIZADO, max_frames_ausente=5):
        self.ventana = ventana
        self.max_frames_ausente = max_frames_ausente
        self.pistas = {}  # id -> {"centro", "historial", "ausente"}
        self._siguiente_id = 0

    def _buscar_pista(self, centro, ancho, usadas):
        """Devuelve el id del rostro previo más cercano, o None si es uno nuevo."""
        mejor_id, mejor_distancia = None, float(ancho)  # no se acepta un salto mayor al ancho del rostro
        for id_pista, pista in self.pistas.items():
            if id_pista in usadas:
                continue
            distancia = np.hypot(centro[0] - pista["centro"][0], centro[1] - pista["centro"][1])
            if distancia < mejor_distancia:
                mejor_id, mejor_distancia = id_pista, distancia
        return mejor_id

    def actualizar(self, cajas, probabilidades):
        """Recibe cajas y probabilidades del frame; devuelve las probabilidades promediadas."""
        suavizadas, usadas = [], set()
        for (x, y, w, h), probs in zip(cajas, probabilidades):
            centro = (x + w / 2, y + h / 2)
            id_pista = self._buscar_pista(centro, w, usadas)
            if id_pista is None:  # rostro nuevo: empieza su propio historial
                id_pista = self._siguiente_id
                self._siguiente_id += 1
                self.pistas[id_pista] = {"historial": deque(maxlen=self.ventana)}
            pista = self.pistas[id_pista]
            pista["centro"] = centro
            pista["ausente"] = 0
            pista["historial"].append(probs)
            usadas.add(id_pista)
            suavizadas.append(np.mean(pista["historial"], axis=0))

        # Los rostros que dejaron de verse se descartan tras unos frames.
        for id_pista in list(self.pistas):
            if id_pista not in usadas:
                self.pistas[id_pista]["ausente"] += 1
                if self.pistas[id_pista]["ausente"] > self.max_frames_ausente:
                    del self.pistas[id_pista]
        return suavizadas


def dibujar_etiqueta(frame, caja, nombre, confianza):
    """Dibuja el recuadro y el texto: verde si es conocido, rojo si no."""
    x, y, w, h = caja
    color = ROJO if nombre == ETIQUETA_DESCONOCIDO else VERDE
    # Las clases se llaman como sus carpetas (carlos_ortega); en pantalla se muestra "Carlos Ortega"
    texto = f"{nombre.replace('_', ' ').title()} {confianza:.2f}"
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (ancho_texto, alto_texto), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_texto = max(y, alto_texto + 10)  # evita que el texto se salga por arriba
    cv2.rectangle(frame, (x, y_texto - alto_texto - 10), (x + ancho_texto + 8, y_texto), color, -1)
    cv2.putText(frame, texto, (x + 4, y_texto - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLANCO, 2)


def procesar_frame(frame, detector, reconocedor, suavizador):
    """Detecta y reconoce los rostros de un frame y dibuja el resultado sobre él."""
    detecciones = detector.detectar(frame)  # [(rostro_recortado, (x, y, w, h)), ...]
    rostros = [rostro for rostro, _ in detecciones]
    cajas = [caja for _, caja in detecciones]

    evidencias = reconocedor.analizar(rostros)  # una sola pasada por el modelo
    suavizadas = suavizador.actualizar(cajas, evidencias)

    resultados = []
    for caja, evidencia in zip(cajas, suavizadas):
        nombre, confianza = reconocedor.decidir(evidencia)  # las dos verificaciones se aplican al promedio
        dibujar_etiqueta(frame, caja, nombre, confianza)
        resultados.append((nombre, confianza, caja))
    return resultados


def abrir_camara(indice):
    # En Windows el backend DirectShow abre la webcam mucho más rápido.
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camara = cv2.VideoCapture(indice, backend)
    if not camara.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {indice}. Revise CAMERA_INDEX en el archivo .env.")
    # 640x480 es suficiente para reconocer rostros y mantiene altos los FPS.
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camara


def main():
    detector = DetectorRostros()
    reconocedor = ReconocedorRostros(config.MODEL_PATH, config.UMBRAL_CONF)
    suavizador = SuavizadorConfianza()
    medidor = MedidorFPS()
    camara = abrir_camara(config.CAMERA_INDEX)

    print(f"Clases: {reconocedor.clases} | umbral de confianza: {reconocedor.umbral:.3f} | "
          f"umbral de similitud: {reconocedor.umbral_similitud:.3f} | tecla Q para salir")
    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                print("No se recibió imagen de la cámara.")
                break
            frame = cv2.flip(frame, 1)  # efecto espejo, más natural para el usuario

            procesar_frame(frame, detector, reconocedor, suavizador)

            fps = medidor.actualizar()
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, VERDE, 2)
            cv2.imshow(TITULO_VENTANA, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Se liberan los recursos aunque ocurra un error dentro del bucle.
        camara.release()
        cv2.destroyAllWindows()
        detector.cerrar()


if __name__ == "__main__":
    main()
