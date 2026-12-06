"""Reconocimiento: clasifica rostros recortados con el modelo afinado.

Carga el archivo .pt exportado por el notebook, aplica a cada rostro las mismas
transformaciones usadas en validación (escala de grises, resize a 224x224 y
normalización) y decide la identidad con dos verificaciones:

1. Confianza: la probabilidad más alta debe alcanzar el umbral calibrado.
2. Similitud: el embedding del rostro (los 1024 valores que entran a la última capa)
   debe parecerse al prototipo de la persona elegida, que es el promedio de los
   embeddings de sus imágenes de entrenamiento.

Si falla cualquiera de las dos, la respuesta es "Desconocido".
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

ETIQUETA_DESCONOCIDO = "Desconocido"

# Con un modelo tan pequeño y un rostro por frame, coordinar todos los núcleos
# cuesta más que el propio cálculo. En las pruebas, 2 hilos dieron unos 5 ms por
# inferencia frente a 7-13 ms con los 8 hilos por defecto, y dejan CPU libre
# para la cámara y la ventana.
HILOS_INFERENCIA = 2


def construir_modelo(arquitectura, num_clases):
    """Reconstruye la arquitectura del entrenamiento, sin pesos.

    Debe coincidir exactamente con el notebook: MobileNetV3-Small con la
    última capa lineal reemplazada por una de `num_clases` salidas.
    """
    if arquitectura != "mobilenet_v3_small":
        raise ValueError(f"Arquitectura no soportada: {arquitectura}")
    modelo = models.mobilenet_v3_small(weights=None)
    entradas = modelo.classifier[3].in_features
    modelo.classifier[3] = nn.Linear(entradas, num_clases)
    return modelo


class ReconocedorRostros:
    def __init__(self, ruta_modelo, umbral=None):
        ruta_modelo = Path(ruta_modelo)
        if not ruta_modelo.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {ruta_modelo}. "
                "Ejecute primero notebooks/entrenamiento.ipynb para generarlo, o descárguelo "
                "de la carpeta de Drive indicada en el README y cópielo en models/."
            )

        # weights_only=True: solo se aceptan tensores y tipos básicos, de modo
        # que un .pt manipulado no puede ejecutar código al cargarse.
        paquete = torch.load(ruta_modelo, map_location="cpu", weights_only=True)

        self.clases = list(paquete["clases"])
        tam = int(paquete["tam_entrada"])
        # El umbral del .env tiene prioridad; si no se definió, se usa el calibrado.
        self.umbral_calibrado = float(paquete["umbral"])
        self.umbral = float(umbral) if umbral is not None else self.umbral_calibrado

        # Segunda verificación. Un modelo exportado sin prototipos se decide solo con la confianza.
        prototipos = paquete.get("prototipos")
        self.prototipos = prototipos.float() if prototipos is not None else None  # (n_clases, 1024), de norma 1
        self.umbral_similitud = float(paquete.get("umbral_similitud", 0.0))

        self.modelo = construir_modelo(paquete["arquitectura"], len(self.clases))
        self.modelo.load_state_dict(paquete["state_dict"])
        self.modelo.eval()  # desactiva dropout y fija las estadísticas de BatchNorm
        torch.set_num_threads(HILOS_INFERENCIA)

        # Mismas transformaciones que en validación; cualquier diferencia entre
        # entrenamiento e inferencia degrada la precisión.
        pasos = [
            transforms.Resize((tam, tam)),
            transforms.ToTensor(),
            transforms.Normalize(paquete["media"], paquete["std"]),
        ]
        if paquete.get("escala_grises", False):
            # El modelo se entrenó sin color: tres canales iguales con la imagen en grises
            pasos.insert(0, transforms.Grayscale(num_output_channels=3))
        self.transformar = transforms.Compose(pasos)

    def _preprocesar(self, rostro_bgr):
        """Convierte un recorte de OpenCV (BGR) en un tensor normalizado."""
        rgb = cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2RGB)
        return self.transformar(Image.fromarray(rgb))

    @torch.inference_mode()  # sin gradientes: menos memoria y más velocidad
    def analizar(self, rostros_bgr):
        """Devuelve una fila por rostro: las probabilidades softmax de cada clase y,
        a continuación, la similitud de su embedding con el prototipo de cada clase."""
        columnas = len(self.clases) * (1 if self.prototipos is None else 2)
        if len(rostros_bgr) == 0:
            return np.empty((0, columnas), dtype=np.float32)
        # Todos los rostros del frame se procesan en un único lote.
        lote = torch.stack([self._preprocesar(r) for r in rostros_bgr])
        # Mismo recorrido que modelo(lote), detenido antes de la última capa para leer el embedding
        caracteristicas = torch.flatten(self.modelo.avgpool(self.modelo.features(lote)), 1)
        embedding = self.modelo.classifier[:3](caracteristicas)
        probabilidades = torch.softmax(self.modelo.classifier[3](embedding), dim=1)
        if self.prototipos is None:
            return probabilidades.numpy()
        similitudes = nn.functional.normalize(embedding, dim=1) @ self.prototipos.T  # similitud coseno
        return torch.cat([probabilidades, similitudes], dim=1).numpy()

    def probabilidades(self, rostros_bgr):
        """Devuelve una matriz (n_rostros, n_clases) con las probabilidades softmax."""
        return self.analizar(rostros_bgr)[:, :len(self.clases)]

    def decidir(self, evidencia):
        """Aplica las dos verificaciones a una fila de `analizar`: (nombre, confianza).

        También acepta un vector con solo las probabilidades; en ese caso se aplica
        únicamente el umbral de confianza.
        """
        n = len(self.clases)
        indice = int(np.argmax(evidencia[:n]))
        confianza = float(evidencia[indice])
        if confianza < self.umbral:
            return ETIQUETA_DESCONOCIDO, confianza
        if len(evidencia) > n and evidencia[n + indice] < self.umbral_similitud:
            # El modelo eligió a esta persona, pero el rostro no se parece a sus imágenes de entrenamiento
            return ETIQUETA_DESCONOCIDO, confianza
        return self.clases[indice], confianza

    def reconocer(self, rostro_bgr):
        """Atajo para un solo rostro, sin suavizado temporal."""
        return self.decidir(self.analizar([rostro_bgr])[0])
