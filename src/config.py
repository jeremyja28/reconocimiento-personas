"""Configuración central del sistema.

Lee las variables del archivo .env, las valida y las expone como constantes.
Ningún otro módulo consulta el entorno directamente: todos importan desde aquí,
de modo que un valor mal escrito se detecta al arrancar y no a mitad del video.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del proyecto (la carpeta que contiene src/). Con ella las rutas
# relativas funcionan sin importar desde qué directorio se ejecute la app.
RAIZ = Path(__file__).resolve().parent.parent

# Carga el .env si existe. Si falta, no falla: se usan los valores por defecto.
load_dotenv(RAIZ / ".env")


def _leer_ruta(nombre, por_defecto):
    """Devuelve una ruta absoluta; las relativas se resuelven desde la raíz."""
    valor = os.getenv(nombre, "").strip() or por_defecto
    ruta = Path(valor)
    return ruta if ruta.is_absolute() else RAIZ / ruta


def _leer_umbral(nombre):
    """Devuelve un número en (0, 1], o None si la variable está vacía."""
    texto = os.getenv(nombre, "").strip()
    if not texto:
        return None
    try:
        valor = float(texto)
    except ValueError:
        raise ValueError(f"{nombre} debe ser un número entre 0 y 1; se recibió '{texto}'.") from None
    if not 0.0 < valor <= 1.0:
        raise ValueError(f"{nombre} debe estar entre 0 y 1; se recibió {valor}.")
    return valor


def _leer_entero(nombre, por_defecto):
    """Devuelve un entero no negativo (por ejemplo, el índice de la cámara)."""
    texto = os.getenv(nombre, "").strip()
    if not texto:
        return por_defecto
    try:
        valor = int(texto)
    except ValueError:
        raise ValueError(f"{nombre} debe ser un entero; se recibió '{texto}'.") from None
    if valor < 0:
        raise ValueError(f"{nombre} no puede ser negativo; se recibió {valor}.")
    return valor


MODEL_PATH = _leer_ruta("MODEL_PATH", "models/modelo_rostros.pt")
UMBRAL_CONF = _leer_umbral("UMBRAL_CONF")  # None => se usa el umbral guardado en el modelo
CAMERA_INDEX = _leer_entero("CAMERA_INDEX", 0)
