"""Panel de pruebas: una ventana para probar el reconocimiento con la cámara, un video o una imagen.

Usa el mismo detector, el mismo reconocedor y el mismo suavizado que src/app.py.
Solo cambia de dónde vienen los frames, y agrega un control del umbral y un
resumen de lo que se reconoció durante la prueba.

Uso (desde la raíz del proyecto):
    python src/interfaz.py
"""
import time
import tkinter as tk
from collections import Counter
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

import config
from app import VERDE, MedidorFPS, SuavizadorConfianza, abrir_camara, procesar_frame
from detector import DetectorRostros
from reconocedor import ReconocedorRostros

ANCHO_VISTA, ALTO_VISTA = 800, 600  # área donde se muestra el video
LADO_MAXIMO = 960  # los frames más grandes (videos de teléfono) se reducen antes de procesarlos
CADA_CUANTOS_FRAMES = 5  # los textos del panel se refrescan cada 5 frames, no en todos
CARPETA_CAPTURAS = config.RAIZ / "capturas"
TIPOS_VIDEO = [("Videos", "*.mp4 *.mov *.avi *.mkv *.webm"), ("Todos los archivos", "*.*")]
TIPOS_IMAGEN = [("Imágenes", "*.jpg *.jpeg *.png *.bmp"), ("Todos los archivos", "*.*")]

# Colores de la ventana: fondo claro tipo papel, texto oscuro y un solo color de acento
FONDO, PANEL, TINTA, TENUE, ACENTO, VISTA = "#F4F1EA", "#FFFFFF", "#1F2937", "#6B7280", "#0F766E", "#E3DED2"
FUENTE, FUENTE_TITULO, FUENTE_DATOS = ("Segoe UI", 10), ("Segoe UI", 11, "bold"), ("Consolas", 10)


def limitar_lado(frame, lado_maximo=LADO_MAXIMO):
    """Reduce los frames muy grandes; el reconocedor trabaja a 224 px y no pierde nada."""
    alto, ancho = frame.shape[:2]
    lado = max(alto, ancho)
    if lado <= lado_maximo:
        return frame
    escala = lado_maximo / lado
    return cv2.resize(frame, (int(ancho * escala), int(alto * escala)), interpolation=cv2.INTER_AREA)


def nombre_visible(clase):
    """carlos_ortega -> Carlos Ortega (igual que la etiqueta que dibuja la aplicación)."""
    return clase.replace("_", " ").title()


def con_coma(numero, decimales=3):
    return f"{numero:.{decimales}f}".replace(".", ",")


class PanelPruebas:
    def __init__(self, raiz):
        self.raiz = raiz
        self.detector = DetectorRostros()
        self.reconocedor = ReconocedorRostros(config.MODEL_PATH, config.UMBRAL_CONF)

        self.captura = None  # cámara o video abierto
        self.fuente = None  # "camara", "video" o "imagen"
        self.periodo = 0.0  # segundos entre frames de un video, para reproducirlo a su velocidad
        self._proximo = 0.0
        self.imagen_original = None
        self.ultimo_frame = None  # último frame mostrado, para guardarlo como captura
        self._foto = None  # imagen que está en pantalla
        self._tarea = None  # identificador del próximo ciclo programado con after()
        self._reiniciar_resumen()

        self._construir_ventana()
        self._mostrar_umbral()
        self._mostrar_textos([], 0.0)

    # ------------------------------------------------------------------ ventana

    def _construir_ventana(self):
        raiz = self.raiz
        raiz.title("Reconocimiento de personas - Panel de pruebas")
        raiz.configure(bg=FONDO)
        raiz.resizable(False, False)
        raiz.protocol("WM_DELETE_WINDOW", self.cerrar)

        marco_vista = tk.Frame(raiz, width=ANCHO_VISTA, height=ALTO_VISTA, bg=VISTA)
        marco_vista.pack_propagate(False)  # el área de video conserva su tamaño aunque esté vacía
        marco_vista.grid(row=0, column=0, padx=(14, 0), pady=14, sticky="ns")  # tan alta como la columna derecha
        self.vista = tk.Label(marco_vista, bg=VISTA, fg=TENUE, font=("Segoe UI", 12),
                              text="Elija una fuente a la derecha:\ncámara en vivo, un video o una imagen.")
        self.vista.pack(expand=True, fill="both")

        lateral = tk.Frame(raiz, bg=FONDO, width=310)
        lateral.grid(row=0, column=1, sticky="ns", padx=14, pady=14)

        self._titulo(lateral, "Fuente")
        self._boton(lateral, "Cámara en vivo", self.iniciar_camara, principal=True)
        self._boton(lateral, "Abrir video", self.elegir_video)
        self._boton(lateral, "Abrir imagen", self.elegir_imagen)
        self._boton(lateral, "Detener", self.detener_por_usuario)

        self._titulo(lateral, "Umbral de «Desconocido»")
        self.texto_umbral = tk.StringVar()
        tk.Label(lateral, textvariable=self.texto_umbral, bg=FONDO, fg=TINTA, font=FUENTE, anchor="w").pack(fill="x")
        self.escala = tk.Scale(lateral, from_=0.300, to=0.999, resolution=0.001, orient="horizontal",
                               showvalue=False, command=self._cambiar_umbral, bg=ACENTO, troughcolor=VISTA,
                               highlightthickness=0, bd=0, sliderrelief="flat", activebackground=TINTA,
                               sliderlength=18, width=14)
        self.escala.set(self.reconocedor.umbral)
        self.escala.pack(fill="x", pady=(2, 4))
        calibrado = con_coma(self.reconocedor.umbral_calibrado)
        self._boton(lateral, f"Usar el calibrado ({calibrado})", self.usar_umbral_calibrado)
        if self.reconocedor.prototipos is not None:
            # La segunda verificación no se ajusta desde el panel: usa el valor calibrado en el notebook
            similitud = con_coma(self.reconocedor.umbral_similitud)
            tk.Label(lateral, text=f"Además: similitud mínima {similitud} (fija)", bg=FONDO, fg=TENUE,
                     font=FUENTE, anchor="w").pack(fill="x", pady=(4, 0))

        self._titulo(lateral, "Ahora")
        self.texto_ahora = tk.StringVar()
        tk.Label(lateral, textvariable=self.texto_ahora, bg=FONDO, fg=TINTA, font=FUENTE_DATOS,
                 justify="left", anchor="nw", height=6).pack(fill="x")

        self._titulo(lateral, "Resumen de esta prueba")
        self.texto_resumen = tk.StringVar()
        tk.Label(lateral, textvariable=self.texto_resumen, bg=FONDO, fg=TINTA, font=FUENTE_DATOS,
                 justify="left", anchor="nw", height=9).pack(fill="x")
        self._boton(lateral, "Guardar captura", self.guardar_captura)

        self.texto_estado = tk.StringVar(value="Listo.")
        tk.Label(raiz, textvariable=self.texto_estado, bg=FONDO, fg=TENUE, font=FUENTE,
                 anchor="w").grid(row=1, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 10))

    def _titulo(self, padre, texto):
        tk.Label(padre, text=texto, bg=FONDO, fg=TINTA, font=FUENTE_TITULO, anchor="w").pack(fill="x", pady=(10, 4))

    def _boton(self, padre, texto, accion, principal=False):
        fondo, letra = (ACENTO, "#FFFFFF") if principal else (PANEL, TINTA)
        boton = tk.Button(padre, text=texto, command=accion, bg=fondo, fg=letra, font=FUENTE, relief="solid",
                          bd=1, activebackground=ACENTO, activeforeground="#FFFFFF", cursor="hand2", anchor="w",
                          padx=10, pady=5)
        boton.pack(fill="x", pady=2)
        return boton

    # ------------------------------------------------------------------ fuentes

    def iniciar_camara(self):
        self.detener()
        try:
            self.captura = abrir_camara(config.CAMERA_INDEX)
        except RuntimeError as error:
            messagebox.showerror("Cámara", str(error))
            return
        self._preparar("camara", "Cámara en vivo")
        self._ciclo()

    def elegir_video(self):
        ruta = filedialog.askopenfilename(title="Elegir un video", filetypes=TIPOS_VIDEO)
        if ruta:
            self.cargar_video(ruta)

    def cargar_video(self, ruta):
        self.detener()
        captura = cv2.VideoCapture(str(ruta))
        if not captura.isOpened():
            messagebox.showerror("Video", f"No se pudo abrir el video:\n{ruta}")
            return
        self.captura = captura
        fps = captura.get(cv2.CAP_PROP_FPS)
        self.periodo = 1.0 / fps if 1 <= fps <= 120 else 1.0 / 30  # si el archivo no informa sus FPS se asume 30
        self._proximo = time.perf_counter()  # instante en que toca mostrar el siguiente frame
        self._preparar("video", Path(ruta).name)
        self._ciclo()

    def elegir_imagen(self):
        ruta = filedialog.askopenfilename(title="Elegir una imagen", filetypes=TIPOS_IMAGEN)
        if ruta:
            self.cargar_imagen(ruta)

    def cargar_imagen(self, ruta):
        # imdecode + fromfile soporta rutas con tildes en Windows (imread no).
        imagen = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)
        if imagen is None:
            messagebox.showerror("Imagen", f"No se pudo leer la imagen:\n{ruta}")
            return
        self.detener()
        self.imagen_original = limitar_lado(imagen)
        self._preparar("imagen", Path(ruta).name)
        self._procesar_imagen()

    def _preparar(self, fuente, nombre):
        """Deja todo en cero para una prueba nueva."""
        self.fuente, self.nombre_fuente = fuente, nombre
        self.suavizador, self.medidor = SuavizadorConfianza(), MedidorFPS()
        self._reiniciar_resumen()
        self.texto_estado.set(f"Probando: {nombre}")

    def _reiniciar_resumen(self):
        self.conteo = Counter()  # cuántas veces apareció cada etiqueta
        self.frames = self.frames_sin_rostro = 0

    def detener_por_usuario(self):
        self.detener()
        self.texto_estado.set("Detenido. El resumen de la prueba queda a la derecha.")

    def detener(self):
        """Cancela el ciclo y libera la cámara o el video (la luz de la cámara se apaga)."""
        if self._tarea is not None:
            self.raiz.after_cancel(self._tarea)
            self._tarea = None
        if self.captura is not None:
            self.captura.release()
            self.captura = None

    # ------------------------------------------------------------------ ciclo de video

    def _ciclo(self):
        """Un frame: captura, detección, reconocimiento, dibujo y programación del siguiente."""
        self._tarea = None
        if self.captura is None:
            return
        ok, frame = self.captura.read()
        if not ok:
            fin = "Fin del video." if self.fuente == "video" else "No se recibió imagen de la cámara."
            self.detener()
            self.texto_estado.set(f"{fin} El resumen de la prueba queda a la derecha.")
            return
        if self.fuente == "camara":
            frame = cv2.flip(frame, 1)  # efecto espejo, igual que la aplicación
        frame = limitar_lado(frame)

        resultados = procesar_frame(frame, self.detector, self.reconocedor, self.suavizador)
        fps = self.medidor.actualizar()
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, VERDE, 2)

        self._registrar(resultados)
        self._mostrar(frame)
        if self.frames % CADA_CUANTOS_FRAMES == 1:
            self._mostrar_textos(resultados, fps)
        self.raiz.update_idletasks()  # dibuja el frame ahora, sin esperar a que la ventana quede libre

        # Un video se reproduce a su velocidad original; la cámara, tan rápido como entregue frames.
        # Con la cámara la espera es 0: en Windows una espera de 1 ms puede durar hasta 15 ms.
        espera = 0.0
        if self.fuente == "video":
            # Se programa contra un reloj fijo y no desde el frame anterior: así los pequeños
            # retrasos de cada ciclo no se acumulan. Si el equipo no alcanza, no intenta recuperar.
            self._proximo = max(self._proximo + self.periodo, time.perf_counter() - 0.25)
            espera = self._proximo - time.perf_counter()
        self._tarea = self.raiz.after(max(0, int(espera * 1000)), self._ciclo)

    def _procesar_imagen(self):
        """Una imagen suelta: se analiza una vez, sin suavizado entre frames."""
        frame = self.imagen_original.copy()
        resultados = procesar_frame(frame, self.detector, self.reconocedor, SuavizadorConfianza())
        self._reiniciar_resumen()
        self._registrar(resultados)
        self._mostrar(frame)
        self._mostrar_textos(resultados, 0.0)

    def _registrar(self, resultados):
        self.frames += 1
        if not resultados:
            self.frames_sin_rostro += 1
        for nombre, _, _ in resultados:
            self.conteo[nombre] += 1

    # ------------------------------------------------------------------ salida en pantalla

    def _mostrar(self, frame):
        self.ultimo_frame = frame
        alto, ancho = frame.shape[:2]
        # El área de video puede ser más alta que ALTO_VISTA si la columna derecha lo es
        escala = min(ANCHO_VISTA / ancho, max(ALTO_VISTA, self.vista.winfo_height()) / alto)
        if abs(escala - 1) > 0.01:
            interpolacion = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
            frame = cv2.resize(frame, (int(ancho * escala), int(alto * escala)), interpolation=interpolacion)
        foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.vista.configure(image=foto, text="")
        self._foto = foto  # Tkinter no guarda la referencia: sin esta línea la imagen desaparece

    def _mostrar_textos(self, resultados, fps):
        if self.fuente is None:
            self.texto_ahora.set("Sin fuente activa.")
            self.texto_resumen.set("Todavía no hay resultados.")
            return
        ahora = [f"Fuente: {self.nombre_fuente[:28]}"]
        if self.fuente != "imagen":
            ahora.append(f"FPS: {fps:.1f}")
        ahora.append(f"Rostros en pantalla: {len(resultados)}")
        ahora += [f"  {nombre_visible(nombre):<18}{confianza:.2f}" for nombre, confianza, _ in resultados[:3]]
        self.texto_ahora.set("\n".join(ahora))

        total = sum(self.conteo.values())
        unidad = "Imágenes" if self.fuente == "imagen" else "Frames"
        resumen = [f"{unidad} analizados: {self.frames}", f"Sin rostro: {self.frames_sin_rostro}"]
        resumen += [f"{nombre_visible(nombre):<18}{veces:>5} {veces / total:>6.1%}"
                    for nombre, veces in self.conteo.most_common(7)]
        self.texto_resumen.set("\n".join(resumen))

    # ------------------------------------------------------------------ umbral

    def _cambiar_umbral(self, valor):
        self.reconocedor.umbral = float(valor)
        self._mostrar_umbral()
        if self.fuente == "imagen" and self.imagen_original is not None:
            self._procesar_imagen()  # una imagen fija se vuelve a evaluar con el umbral nuevo

    def usar_umbral_calibrado(self):
        self.escala.set(self.reconocedor.umbral_calibrado)
        self._cambiar_umbral(self.reconocedor.umbral_calibrado)

    def _mostrar_umbral(self):
        umbral = self.reconocedor.umbral
        origen = "calibrado" if abs(umbral - self.reconocedor.umbral_calibrado) < 0.0005 else "ajustado a mano"
        self.texto_umbral.set(f"En uso: {con_coma(umbral)} ({origen})")

    # ------------------------------------------------------------------ captura y cierre

    def guardar_captura(self):
        if self.ultimo_frame is None:
            self.texto_estado.set("Todavía no hay imagen que guardar.")
            return
        CARPETA_CAPTURAS.mkdir(exist_ok=True)
        ruta = CARPETA_CAPTURAS / f"captura_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imencode(".jpg", self.ultimo_frame)[1].tofile(str(ruta))
        self.texto_estado.set(f"Captura guardada en capturas/{ruta.name}")

    def cerrar(self):
        self.detener()
        self.detector.cerrar()
        self.raiz.destroy()


def main():
    raiz = tk.Tk()
    try:
        PanelPruebas(raiz)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raiz.withdraw()
        messagebox.showerror("No se pudo iniciar el panel", str(error))
        raiz.destroy()
        return
    raiz.mainloop()


if __name__ == "__main__":
    main()
