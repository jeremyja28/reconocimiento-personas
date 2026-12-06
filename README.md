# Sistema de Reconocimiento de Personas en Video en Vivo con Transfer Learning

Proyecto de la asignatura **Análisis, Procesamiento y Aplicación de IA**.
Docente: Ing. Alex Mora Parra, Mgtr.

## Integrantes

- Jeremy Jácome
- Alexis Barriga

Séptimo A, Sistemas de Información, PUCE Sede Ambato.

## Video demostrativo

Enlace al video: https://drive.google.com/file/d/1b9lqg5wykTUb9EuB2OMP_sik4l3FZltQ/view?usp=sharing

## Descripción

El sistema identifica en tiempo real, desde una webcam, a cuál de siete personas registradas pertenece cada rostro que aparece en la imagen. Si el rostro no corresponde a ninguna de ellas, lo marca como **Desconocido**.

Se basa en transfer learning: una red MobileNetV3-Small preentrenada en ImageNet se afina con un dataset propio de rostros. La elección del modelo, los experimentos y la calibración de los umbrales están documentados en `notebooks/entrenamiento.ipynb`.

## Arquitectura

Cada frame del video recorre cuatro etapas:

```
Webcam
  |
  v
1. Captura          OpenCV lee el frame (640x480) y lo refleja en espejo.
  |
  v
2. Detección        MediaPipe Face Detection ubica cada rostro y lo recorta
  |                 con la caja del detector, sin margen (de las cejas al mentón).
  v
3. Reconocimiento   MobileNetV3-Small afinado clasifica cada recorte
  |                 (224x224, en escala de grises) y mide cuánto se parece
  |                 el rostro a los ejemplos de la persona elegida.
  |                 Se promedian los últimos 3 frames. Solo se asigna un nombre
  |                 si la confianza y la similitud superan sus umbrales;
  |                 si no, responde "Desconocido".
  v
4. Visualización    OpenCV dibuja el recuadro, el nombre, la confianza y los FPS.
```

| Etapa | Archivo | Responsabilidad |
|---|---|---|
| Configuración | `src/config.py` | Lee y valida las variables del archivo `.env`. |
| Detección | `src/detector.py` | Clase `DetectorRostros`: recibe un frame y devuelve los rostros recortados con sus coordenadas. |
| Reconocimiento | `src/reconocedor.py` | Clase `ReconocedorRostros`: carga el modelo `.pt`, aplica las transformaciones y decide la identidad con los dos umbrales (confianza y similitud). |
| Captura y visualización | `src/app.py` | Bucle principal de video, suavizado de 3 frames, cálculo de FPS y dibujo. |
| Panel de pruebas | `src/interfaz.py` | Ventana con botones para probar el mismo flujo con la cámara, un video o una imagen, mover el umbral de confianza y ver un resumen. |
| Dataset | `scripts/capturar_rostros.py` | Guarda rostros de la webcam o de un video grabado en carpetas por persona. |
| Entrenamiento | `notebooks/entrenamiento.ipynb` | Fine-tuning, experimentos, evaluación, umbrales, Grad-CAM y exportación. |

## Modelo y resultados principales

**Modelo.** MobileNetV3-Small (2,54 millones de parámetros) con pesos preentrenados en ImageNet y la capa final reemplazada por una de siete salidas. El notebook entrena cinco configuraciones y exporta la de mayor exactitud de validación entre las que usan augmentation robusto. En esta ejecución fue la extracción de características: el extractor convolucional queda congelado y solo se entrena el clasificador, con AdamW (tasa de aprendizaje 0,001), el planificador StepLR, early stopping y las capas BatchNorm fijas. La configuración base, que ajusta toda la red con fine-tuning (0,001 en el clasificador y 0,0001 en el extractor), quedó 23 imágenes de validación por debajo. El entrenamiento usa un augmentation robusto, con variaciones propias de un cambio de cámara: resolución, desenfoque, ruido, curva de tonos, luz desigual y perspectiva.

**Regla de decisión.** Se asigna un nombre solo si se cumplen dos condiciones, calibradas en la sección 7 del notebook:

1. **Confianza.** La probabilidad más alta del clasificador es de al menos 0,723.
2. **Similitud de embeddings.** El embedding del rostro (los 1.024 valores que entran a la última capa de la red) tiene una similitud coseno de al menos 0,720 con el prototipo de la persona elegida, que es el promedio de los embeddings de sus imágenes de entrenamiento.

Si falla cualquiera de las dos, la respuesta es «Desconocido». La segunda condición no agrega otra red: usa un resultado intermedio de la misma pasada por MobileNetV3-Small.

**Dataset.** Siete personas registradas: cinco con 240 rostros, Carlos Ortega con 334 y Jeremy Jácome con 327 (1.861 en total), extraídos de 10 videos de teléfono y 6 sesiones de webcam. Una de esas sesiones, de 94 rostros, se tomó con la webcam al video de Carlos Ortega reproducido en un teléfono. La división es por video o sesión: 1.112 imágenes de entrenamiento, 374 de validación y 375 de prueba. El conjunto de no registrados tiene 246 rostros sintéticos (123 para calibrar el umbral y 123 para probarlo).

| Resultado en el conjunto de prueba | Valor |
|---|---|
| Exactitud de clasificación, sin umbral | 70,4 % (264 de 375) |
| Exactitud en videos y sesiones que la red no vio | 74,6 % (253 de 339) |
| Umbral de confianza calibrado | 0,723 |
| Umbral de similitud calibrado | 0,720 |
| Registrados reconocidos con su identidad | 30,9 % (116 de 375) |
| Registrados que reciben el nombre de otra persona | 1,9 % (7 de 375) |
| Registrados rechazados (aparecen como «Desconocido») | 67,2 % |
| Desconocidos aceptados por error | 2,4 % (3 de 123) |

| Experimento A/B (exactitud de validación) | Variante A | Variante B | Resultado |
|---|---|---|---|
| 1. Estrategia de transferencia | Feature extraction: 0,674 | Fine-tuning: 0,612 | Gana A, en contra de la hipótesis |
| 2. Data augmentation | Leve: 0,690 | Robusto: 0,612 | Gana A, pero queda fuera de la selección: no entrena con variaciones de cámara |
| 3. Optimizador | AdamW: 0,612 | SGD con momentum: 0,588 | Gana A |
| 4. Tasa de aprendizaje | Constante: 0,612 | StepLR: 0,612 | Empate exacto: la mejor época llega antes de que StepLR reduzca la tasa y las dos variantes entregan el mismo modelo |

Cuando el sistema asigna un nombre a una persona registrada, en la prueba es el correcto en 116 de 123 casos; las otras 7 imágenes reciben el nombre de otra persona. El precio es que rechaza dos de cada tres imágenes de personas registradas. Uno de cada cuarenta rostros no registrados todavía recibe un nombre, siempre el de Alexis Barriga. El resultado no es parejo entre personas: va de 33 de 60 imágenes reconocidas (Carlos Ortega) a ninguna de 60 (Damian Iza). A Jeremy Jácome se lo reconoce sobre todo con lentes, que es como aparece en su entrenamiento: en una sesión que la red no vio, 36 de 60 imágenes con lentes y 4 de 57 sin ellos.

Estas cifras cambian de un entrenamiento a otro. En la ejecución anterior, con seis personas, la configuración seleccionada fue el fine-tuning, los umbrales calibrados eran 0,867 y 0,728, se reconocía al 46,8 % de las imágenes de registrados, ninguna recibía un nombre equivocado y se aceptaba al 8,9 % de los desconocidos. El detalle y el análisis están en el notebook.

## Estructura del repositorio

```
reconocimiento-personas/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example            Plantilla de configuración (el .env real no se publica)
├── notebooks/
│   └── entrenamiento.ipynb Notebook de entrenamiento (10 secciones de la rúbrica)
├── src/
│   ├── config.py           Lectura y validación de la configuración
│   ├── detector.py         Detección y recorte de rostros
│   ├── reconocedor.py      Carga del modelo, preprocesamiento y decisión con los dos umbrales
│   ├── app.py              Captura de video, visualización y FPS
│   └── interfaz.py         Panel de pruebas: cámara, video o imagen, umbral y resumen
├── scripts/
│   └── capturar_rostros.py Extracción de rostros desde webcam, video o fotos
├── docs/
│   ├── consentimiento_informado.docx   Formato de consentimiento para cada persona registrada
│   └── guion_video.md                  Guion del video demostrativo
├── data/                   No se publica. Lo crea el script de captura
│   ├── conocidos/<persona>/
│   └── desconocidos/
└── models/                 No se publica. Lo crean el notebook y el detector
```

## Modelo entrenado

El archivo `modelo_rostros.pt` no está en el repositorio porque se entrenó con datos biométricos. Para ejecutar la aplicación sin reentrenar:

1. Descargar `modelo_rostros.pt` de la carpeta de Google Drive compartida con el docente a través del aula virtual (Moodle). El enlace no se publica en este repositorio abierto para resguardar los datos biométricos y consentimientos firmados.
2. Copiarlo en la carpeta `models/` del proyecto, de modo que quede en `models/modelo_rostros.pt`.

La misma carpeta de Drive contiene el dataset (`data.zip`) y los consentimientos informados firmados.

## Instalación

Requisitos: Python 3.13, una webcam y conexión a internet la primera vez (se descargan los pesos preentrenados de MobileNetV3-Small y el modelo de detección de MediaPipe, 230 KB).

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install --no-deps grad-cam==1.5.7
copy .env.example .env
```

Los comandos se escriben como `python -m pip` y `python -m notebook` a propósito: en Windows 11 con Smart App Control, los lanzadores `pip.exe` y `jupyter.exe` que se generan al instalar no tienen firma digital y quedan bloqueados, mientras que el intérprete de Python sí está firmado.

Grad-CAM se instala en un paso aparte y con `--no-deps` porque declara como dependencia una variante de OpenCV sin ventanas (`opencv-python-headless`) que sobrescribe a la variante completa y deja sin funcionar `cv2.imshow`. Sus demás dependencias ya están en `requirements.txt`.

En Linux o macOS: `source .venv/bin/activate` y `cp .env.example .env`.

## Uso

Todos los comandos se ejecutan desde la raíz del proyecto.

### 1. Capturar el dataset

El dataset de este proyecto tiene siete personas (nombres de clase sin espacios ni tildes): seis con 240 rostros y Jeremy Jácome con 327, más una sesión adicional de webcam de Carlos Ortega que se describe al final de este apartado. Cinco se registraron a partir de videos de unos 30 segundos grabados con teléfono, uno o más por persona: el script analiza cada video completo y guarda rostros repartidos a lo largo de toda su duración. Estos son los comandos que se usaron:

```
python scripts/capturar_rostros.py --nombre carlos_ortega  --video data/videos/video1.mp4 --cantidad 120
python scripts/capturar_rostros.py --nombre carlos_ortega  --video data/videos/video2.mp4 --cantidad 120
python scripts/capturar_rostros.py --nombre marco          --video data/videos/video3.mp4 --cantidad 240
python scripts/capturar_rostros.py --nombre carlos_parreno --video data/videos/video4.mp4 --cantidad 80
python scripts/capturar_rostros.py --nombre carlos_parreno --video data/videos/video5.mp4 --cantidad 80
python scripts/capturar_rostros.py --nombre carlos_parreno --video data/videos/video6.mp4 --cantidad 80
python scripts/capturar_rostros.py --nombre mateo_lopez    --video data/videos/video7.mp4 --cantidad 120
python scripts/capturar_rostros.py --nombre mateo_lopez    --video data/videos/video8.mp4 --cantidad 120
python scripts/capturar_rostros.py --nombre damian_iza     --video data/videos/video9.mov --cantidad 120
python scripts/capturar_rostros.py --nombre damian_iza     --video data/videos/video10.mov --cantidad 120
```

Cuando una persona tiene varios videos (con y sin gorra, con y sin lentes), el comando se ejecuta una vez por video con el mismo `--nombre`; el notebook reparte cada video entre entrenamiento, validación y prueba.

Los dos integrantes del equipo, Alexis Barriga y Jeremy Jácome, se capturaron directamente con la webcam, la misma cámara que usa la aplicación, en sesiones separadas. El notebook retiene la última sesión de cada uno para validación y prueba:

```
python scripts/capturar_rostros.py --nombre alexis_barriga --cantidad 120 --intervalo 0.25 --espera 8
python scripts/capturar_rostros.py --nombre alexis_barriga --cantidad 120 --intervalo 0.25 --espera 15
python scripts/capturar_rostros.py --nombre jeremy_jacome  --cantidad 120 --intervalo 0.25 --espera 8
python scripts/capturar_rostros.py --nombre jeremy_jacome  --cantidad 120 --intervalo 0.25 --espera 15
```

De Jeremy Jácome hay una tercera sesión, anterior a esas dos: los recortes de la medición que se hizo antes de registrarlo (ver «Atajo de cámara y su corrección»), guardados con el mismo detector y el mismo recorte. Va a entrenamiento. De sus 348 recortes se apartaron 21 en los que no se veía el rostro; quedan 98, 112 y 117 por sesión. Las tres sesiones se tomaron el mismo día, con un minuto de diferencia, y solo en la última aparece sin lentes.

De Carlos Ortega se añadió una sesión de webcam, porque la aplicación casi nunca lo reconocía con esa cámara. No estaba disponible para una captura directa, así que su video con gorra (`video1`) se reprodujo en un teléfono colocado frente a la webcam y se guardaron los rostros con el mismo detector y el mismo recorte, uno cada 0,25 segundos. De 106 recortes se descartaron 12 en los que no se veía su rostro; los 94 restantes quedaron en `data/conocidos/carlos_ortega` como la sesión `20261204_123659`, que va completa a entrenamiento. Es un sustituto. Con la persona presente, el comando es:

```
python scripts/capturar_rostros.py --nombre carlos_ortega --cantidad 120 --intervalo 0.25 --espera 8
```

Rostros **no registrados**, para calibrar y evaluar el umbral. El enunciado no admite fotos de personas sin su autorización, así que se usaron rostros sintéticos: imágenes generadas por una red StyleGAN, descargadas de thispersondoesnotexist.com, que no corresponden a ninguna persona real. Se guardan en una carpeta (una imagen por rostro) y el script recorta cada una con el mismo detector:

```
python scripts/capturar_rostros.py --desconocido --nombre sintetico --imagenes data/no_registrados --cantidad 400
```

La misma opción sirve para fotos o videos de personas reales que hayan dado su consentimiento (`--imagenes carpeta` o `--video archivo`, siempre con `--desconocido`).

Sin las opciones `--video` ni `--imagenes` el script captura desde la webcam: con la ventana abierta, la barra espaciadora inicia o pausa la captura y la tecla Q termina. Con `--espera 8` la captura inicia sola tras una cuenta regresiva de 8 segundos, e `--intervalo` fija los segundos entre una captura y la siguiente. En todos los modos solo se guarda cuando hay exactamente un rostro en la imagen, y los recortes de más de 320 px de lado se reducen a ese tamaño (ocurre con videos en alta resolución grabados de cerca).

### 2. Entrenar el modelo

Abrir `notebooks/entrenamiento.ipynb` y ejecutar todas las celdas en orden:

```
python -m notebook notebooks/entrenamiento.ipynb
```

También puede ejecutarse completo desde la terminal, dejando las salidas guardadas en el mismo archivo:

```
python -m nbconvert --to notebook --execute --inplace notebooks/entrenamiento.ipynb
```

Al finalizar queda el archivo `models/modelo_rostros.pt` con los pesos, la arquitectura, las clases, el tamaño de entrada, los dos umbrales calibrados y el prototipo de cada persona.

El notebook entrena cinco configuraciones del modelo, las compara con videos que la red no vio y exporta la mejor; en CPU tarda entre 12 y 17 minutos, según la carga del equipo. También puede ejecutarse en Google Colab con GPU, como se describe en la sección "Entrenamiento en Google Colab".

### 3. Ejecutar el reconocimiento en vivo

```
python src/app.py
```

La tecla Q cierra la ventana. El recuadro es verde con el nombre cuando la persona es reconocida y rojo con la etiqueta "Desconocido" cuando no.

### 4. Panel de pruebas

```
python src/interfaz.py
```

Abre una ventana con el mismo detector, el mismo modelo y el mismo suavizado que `src/app.py`, pensada para hacer pruebas sin escribir más comandos:

| Control | Qué hace |
|---|---|
| Cámara en vivo | Reconocimiento con la webcam, con los FPS sobre la imagen. |
| Abrir video | Reproduce un video grabado (`.mp4`, `.mov`, `.avi`) a su velocidad y reconoce cada frame. Sirve para probar a una persona que no está presente. |
| Abrir imagen | Analiza una fotografía (`.jpg`, `.png`). |
| Detener | Suelta la cámara o el video. |
| Umbral de «Desconocido» | Barra para probar otros umbrales de confianza al momento; el botón de abajo vuelve al calibrado. El cambio solo vale mientras la ventana está abierta; para dejarlo fijo se usa `UMBRAL_CONF` en `.env`. La similitud mínima se muestra debajo y no se modifica desde el panel. |
| Resumen de esta prueba | Cuántos frames recibió cada etiqueta desde que empezó la prueba. |
| Guardar captura | Guarda la imagen actual en `capturas/` (carpeta que no se publica). |

Una prueba justa con video usa una grabación que la red no vio al entrenar: los videos retenidos (2, 6, 8 y 9) o uno nuevo. Con un video de entrenamiento el resultado sale mejor de lo que será en la práctica.

## Entrenamiento en Google Colab

Flujo alternativo para entrenar con GPU. El notebook detecta por sí solo si corre en Colab.

| Paso | Dónde | Qué se hace |
|---|---|---|
| 1. Capturar | Equipo de la demostración | `python scripts/capturar_rostros.py --nombre ...` para cada persona y para los desconocidos. |
| 2. Empaquetar | El mismo equipo | `python -m zipfile -c data.zip data` |
| 3. Entrenar | Google Colab | Subir `notebooks/entrenamiento.ipynb` y `data.zip`, elegir un entorno de ejecución con GPU y ejecutar todas las celdas. La primera celda instala Grad-CAM y descomprime el dataset; la sección 9 descarga `modelo_rostros.pt`. |
| 4. Guardar la evidencia | Google Colab | Descargar el notebook ejecutado (`.ipynb` con sus salidas) y reemplazar con él el del repositorio. |
| 5. Demostrar | Equipo de la demostración | Copiar `modelo_rostros.pt` a la carpeta `models/` y ejecutar `python src/app.py`. |

Consideraciones:

- Conviene capturar el dataset con la misma cámara y en el mismo lugar de la demostración. Un cambio de cámara o de iluminación entre la captura y el uso reduce la confianza del modelo.
- El script de captura no usa PyTorch. En un equipo que solo captura basta con `python -m pip install opencv-contrib-python==4.14.0.94 mediapipe==1.2.3 python-dotenv==1.2.4`.
- El archivo `data.zip` debe crearse con el comando indicado. El compresor de PowerShell 5.1 escribe las rutas con barra invertida; el notebook lo corrige al descomprimir, pero el comando de Python evita el problema.
- Al subir `data.zip` las imágenes quedan en servidores de Google mientras dure la sesión: el consentimiento de los participantes debe cubrirlo, y conviene eliminar el archivo al terminar.

## Configuración

Variables del archivo `.env`:

| Variable | Valor inicial | Significado |
|---|---|---|
| `MODEL_PATH` | `models/modelo_rostros.pt` | Ruta del modelo exportado por el notebook. |
| `UMBRAL_CONF` | vacío | Confianza mínima para aceptar una identidad. Vacío: se usa el umbral calibrado en la sección 7 del notebook (0,723), que viaja dentro del modelo. Un número entre 0 y 1 lo reemplaza. |
| `CAMERA_INDEX` | `0` | Índice de la cámara. |

El umbral calibrado prioriza no dar nombre a los desconocidos. Si en el lugar de uso las personas registradas aparecen como «Desconocido» con demasiada frecuencia, se puede bajar `UMBRAL_CONF` (por ejemplo a `0.75`); la tabla de la sección 7 del notebook muestra cuánto sube a cambio la aceptación de desconocidos. El panel de pruebas permite ver el efecto de cada valor antes de fijarlo.

El umbral de similitud (0,720) también viaja dentro del modelo y no se cambia desde `.env`: aunque se baje el de confianza, no se asigna un nombre a un rostro que no se parece a los ejemplos de esa persona.

## Decisiones de diseño

- **Mismo detector en la captura y en vivo.** El dataset se arma con los recortes de MediaPipe, de modo que el modelo se entrena con el mismo tipo de imagen que recibirá después.
- **API Tasks de MediaPipe.** Las versiones actuales de MediaPipe ya no incluyen la API clásica `mp.solutions`; el detector usa `FaceDetector` de la API Tasks con el modelo BlazeFace de corto alcance, que se descarga una sola vez a `models/`.
- **MobileNetV3-Small.** Es la arquitectura más liviana de las permitidas (2,5 millones de parámetros), lo que deja margen para superar 10 FPS en CPU.
- **División por video.** Todos los frames de un video comparten fondo, luz y ropa. De cada persona con varios videos se retiene uno completo para validación y prueba, de modo que las métricas midan si el modelo reconoce a la persona en un video que no vio.
- **Se exporta el modelo evaluado.** La aplicación usa exactamente el modelo cuyas cifras se midieron. En una versión anterior, con cinco personas, se probó reentrenarlo con todas las imágenes y se descartó: con el mismo umbral aceptaba por error al 66,7 % de los desconocidos de prueba, frente al 11,4 % del modelo evaluado en esa versión.
- **Recorte ajustado y escala de grises.** El detector entrega la caja del rostro sin margen y el modelo recibe la imagen sin color. Ambas decisiones quitan atajos (gorra, cabello, ropa, tono de la luz) y salen de la prueba descrita más abajo.
- **Dos verificaciones antes de dar un nombre.** La confianza del clasificador solo compara a las personas registradas entre sí, y ante un rostro ajeno puede ser alta. Por eso se exige además que el embedding del rostro se parezca al prototipo de la persona elegida. Sale del fallo descrito en «Atajo de cámara y su corrección».
- **Augmentation con variaciones de cámara.** Todas las personas se entrenan con cambios de resolución, desenfoque, ruido, tonos, luz y perspectiva, para que el aspecto de una cámara no sirva para distinguir a una clase.
- **Umbrales calibrados con datos.** Los dos se eligen con las medidas tomadas en rostros registrados y no registrados, en lugar de fijarlos a ojo.
- **Suavizado de 3 frames.** La decisión se toma sobre el promedio de las probabilidades y de las similitudes de los tres últimos frames de cada rostro, lo que evita que la etiqueta parpadee.
- **Carga segura del modelo.** El archivo `.pt` solo contiene tensores y tipos básicos y se abre con `weights_only=True`.

### Prueba entre videos

La primera versión validaba con frames de los mismos videos del entrenamiento y obtenía 100 % en todas las configuraciones. Al probarla con un video nuevo de una persona ya registrada, en otro lugar y con gorra, no la reconoció en ninguna de 120 imágenes. Para medir ese problema se entrenó con una parte de los videos de cada persona y se evaluó con otro video suyo que la red no había visto (dos repartos distintos, 880 imágenes en total, configuración base del notebook):

| Recorte | Augmentation | Color | Exactitud en videos no vistos |
|---|---|---|---|
| Con margen del 20 % | Leve | Sí | 41,1 % |
| Con margen del 20 % | Agresivo | Sí | 49,4 % |
| Ajustado, sin margen | Leve | Sí | 47,6 % |
| Ajustado, sin margen | Agresivo | Sí | 57,7 % |
| Ajustado, sin margen | Agresivo | No (escala de grises) | 70,2 % |

En todas las filas la exactitud dentro de los mismos videos estuvo entre 90 % y 100 %: esa cifra no distingue una configuración de otra. De la tabla salen el recorte sin margen y la escala de grises. «Agresivo» es el augmentation fuerte de aquella versión (recorte, rotación, brillo, contraste, desenfoque y borrado de zonas); el augmentation robusto actual lo amplía con variaciones de cámara y se decidió después, por el caso que se describe a continuación.

Dos advertencias sobre estas cifras. Cada fila proviene de un solo entrenamiento por reparto y el resultado cambia varios puntos de una ejecución a otra, de modo que la tabla muestra una tendencia y no valores exactos. Y la mejora es parcial: con uno a tres videos por persona el modelo sigue dependiendo del lugar y de la luz de cada grabación.

### Atajo de cámara y su corrección

Al probar en vivo la versión anterior, otras personas frente a la webcam, entre ellas una registrada, aparecieron con el nombre de Alexis Barriga, la única persona que entonces estaba capturada con esa cámara. Las métricas no lo anticipaban: esa clase tenía 100 % de precisión y de recall en prueba. La red había aprendido el aspecto de la cámara (interior, luz, encuadre) además del rostro, y la prueba no podía verlo porque cada persona se evaluaba con la misma cámara con que se la grabó. Aquel sistema tampoco comparaba embeddings: decidía solo con la confianza del clasificador.

Se hicieron cuatro cambios: el augmentation robusto como configuración base, la verificación por similitud de embeddings, la sesión de webcam de Carlos Ortega y, al final, el registro de Jeremy Jácome con la webcam. La sección 8 del notebook comprueba los dos primeros aplicando variaciones propias de un cambio de cámara a rostros que la red no vio (749 imágenes de personas registradas y 123 rostros no registrados) y contando cuántos reciben un nombre que no les corresponde:

| Variación aplicada | Sin variaciones de cámara, solo confianza | Sistema actual, confianza y similitud |
|---|---|---|
| Sin cambios | 16,8 % y 44,7 % | 2,1 % y 3,3 % |
| Ruido de sensor | 71,4 % y 69,1 % | 0,3 % y 0,8 % |
| Encuadre 15 % más cerrado | 19,9 % y 56,9 % | 2,4 % y 10,6 % |
| Encuadre cerrado, desenfoque leve y ruido | 40,5 % y 85,4 % | 0,3 % y 3,3 % |

En cada celda, el primer valor es el porcentaje de imágenes de personas registradas que reciben el nombre de otra, y el segundo, el de rostros no registrados que reciben algún nombre. La fila del encuadre más cerrado es la peor del sistema actual. La tabla completa, con siete variaciones, está en el notebook.

Esta prueba es una imitación de un cambio de cámara. Con la webcam hay tres mediciones, hechas fuera del notebook.

**Persona no registrada.** Antes de registrar a Jeremy Jácome se midió con la aplicación qué etiqueta recibía frente a la webcam, con el modelo de la ejecución anterior (seis personas). En 741 cuadros apareció como «Desconocido» en 716 (96,6 %), como `carlos_parreno` en 23 (3,1 %), como `damian_iza` en 2 (0,3 %) y ninguna vez como `alexis_barriga`. Es el caso que había fallado y la única medición con una persona real no registrada. No se ha repetido con el modelo actual.

**Jeremy Jácome ya registrado.** Con el modelo actual, en las 117 imágenes de su sesión retenida, que la red no vio:

| Imágenes | Con su nombre | Con otro nombre | «Desconocido» |
|---|---|---|---|
| Con lentes (60) | 36 (60 %) | 0 | 24 |
| Sin lentes (57) | 4 (7 %) | 2 (Alexis Barriga) | 51 |

**Carlos Ortega.** Sobre los 94 recortes de su sesión de webcam, que son de entrenamiento:

| Modelo | Recortes con su nombre | Con otro nombre | «Desconocido» |
|---|---|---|---|
| Sin esas imágenes en el entrenamiento | 23 de 94 (24,5 %) | 0 | 71 |
| Ejecución anterior, seis personas | 79 de 94 (84,0 %) | 0 | 15 |
| Actual, siete personas | 53 de 94 (56,4 %) | 0 | 41 |

Las dos últimas filas no miden generalización, porque esos recortes son de entrenamiento. Quedan tres comprobaciones pendientes: reconocer a Carlos Ortega presente frente a la webcam, o en una grabación de webcam que no se haya usado para entrenar; confirmar que el video de otra persona mostrado en un teléfono no recibe su nombre, ya que sus imágenes de webcam son las únicas del dataset tomadas a una pantalla; y repetir con el modelo actual la medición de una persona no registrada frente a la webcam, porque en las pruebas del notebook `alexis_barriga` vuelve a ser el nombre más repetido entre los errores. La corrección de fondo es capturar a todas las personas con la misma cámara, en días distintos y con y sin sus accesorios habituales (`scripts/capturar_rostros.py` sin la opción `--video`), y volver a entrenar.

### Intento con un video de teléfono de Jeremy Jácome

Jeremy Jácome no pudo asistir a más capturas y envió dos videos grabados con su teléfono: `video11.mp4`, de 40 segundos, con lentes en la primera mitad y sin ellos en la segunda, y `video12.mp4`, de 20 segundos, en otro lugar y con otra ropa, que se reservó para medir. Del primero se obtuvieron 120 recortes con `capturar_rostros.py --video`; se apartaron 10 en los que no se veía el rostro y quedaron 55 con lentes y 55 sin ellos. El notebook se ejecutó completo dos veces más, con la misma sesión retenida, y cada modelo se midió además con la aplicación sobre los 622 cuadros del video 12:

| | Modelo entregado, sin el video 11 | Con los 110 recortes | Con los 55 recortes sin lentes |
|---|---|---|---|
| Exactitud en prueba, sin umbral | 0,704 | 0,616 | 0,707 |
| Umbrales calibrados | 0,723 y 0,720 | 0,605 y 0,681 | 0,559 y 0,661 |
| Registrados reconocidos (prueba) | 116 de 375 | 93 de 375 | 75 de 375 |
| Registrados con el nombre de otra persona (prueba) | 7 | 24 | 9 |
| Desconocidos aceptados (prueba) | 3 de 123 | 3 de 123 | 0 de 123 |
| Alexis Barriga reconocido (prueba) | 32 de 60 | 26 de 60 | 1 de 60 |
| Video 12 con lentes: cuadros con el nombre de Jeremy Jácome | 0 de 312 | 219 de 312 (70,2 %) | 0 de 312 |
| Video 12 sin lentes: cuadros con el nombre de Jeremy Jácome | 0 de 310 | 0 de 310 | 0 de 310 |

Con los 110 recortes, el sistema reconoce a Jeremy Jácome con lentes en un video de teléfono que no vio, pero da más nombres equivocados. En la prueba, 9 imágenes de Carlos Parreño reciben el nombre de Jeremy Jácome. Al pasar por la aplicación los videos retenidos, el de Carlos Parreño muestra el nombre de Jeremy Jácome en el 18 % de los cuadros y el suyo en el 1 %, frente al 26 % del modelo entregado; el de Carlos Ortega baja del 59 % al 33 %. Con solo los 55 recortes sin lentes, la exactitud se mantiene, pero la regla completa casi deja de reconocer a Alexis Barriga.

Se conservó el modelo anterior, que es el que describe este documento. En ninguna de las dos ejecuciones se reconoció a Jeremy Jácome sin lentes en el video 12, y con el modelo entregado ese video aparece como «Desconocido» en el 99 % de los cuadros; entre 5 y 7 de los 622, según la medición, reciben el nombre de Carlos Parreño. En el panel de pruebas, una imagen de su sesión retenida de webcam sí aparece con su nombre. Los recortes del video 11 no forman parte del dataset y las salidas de esas dos ejecuciones no están en el repositorio. La decisión se tomó conociendo los resultados en prueba.

## Rendimiento

Mediciones en Windows 11, en CPU y sin cámara, en un portátil con procesador Intel Core Ultra 7 256V:

| Etapa | Tiempo por frame |
|---|---|
| Ciclo completo con 1 rostro: detección, reconocimiento, suavizado y dibujo | 10,7 ms |
| Reconocimiento, suavizado y dibujo con 1 rostro (sin detección) | 9,1 ms |
| Reconocimiento, suavizado y dibujo con 3 rostros (sin detección) | 18,6 ms |

Cada fila se midió en una ejecución distinta y el tiempo cambia con la carga del equipo: la misma inferencia tomó entre 5 y 8 ms en rondas seguidas. La verificación por similitud no añade un costo medible (menos de 1 ms por frame), porque usa un resultado intermedio de la misma pasada por la red.

El ciclo completo queda muy por debajo de los 100 ms que permite el mínimo de 10 FPS. Los FPS que muestra la aplicación dependen además de la webcam, que normalmente entrega como máximo 30 FPS y menos con poca luz.

Medición con cámara, en el panel de pruebas y con un rostro en pantalla: entre 19 y 20 FPS en una habitación con poca luz, el ritmo al que la webcam entregaba imágenes. Con un video grabado a 60 FPS el mismo panel procesó los 60 frames por segundo, de modo que el límite en vivo lo pone la cámara y no el modelo.

El reconocedor limita PyTorch a 2 hilos (`HILOS_INFERENCIA` en `src/reconocedor.py`): con un modelo tan pequeño, 1 o 2 hilos dieron unos 5 ms por inferencia, frente a entre 7 y 13 ms con los 8 hilos que PyTorch usa por defecto en este equipo.

## Solución de problemas

| Mensaje | Causa | Solución |
|---|---|---|
| `Una directiva de Control de aplicaciones bloqueó este archivo` al importar `torch` o `cv2` | Smart App Control de Windows 11 consulta en línea la reputación de las librerías nativas sin firma digital, como las de PyTorch y OpenCV. En nuestras pruebas el bloqueo apareció con la conexión a internet degradada y desapareció al normalizarse. | Comprobar la conexión a internet y volver a ejecutar. Conviene probar la aplicación con antelación en el lugar de la demostración. |
| El mismo mensaje al ejecutar `jupyter` o `pip` | Los lanzadores `.exe` generados durante la instalación no tienen firma digital. | Usar `python -m notebook` y `python -m pip`. |
| `The function is not implemented. Rebuild the library with Windows, GTK+ 2.x or Cocoa support` | Quedó activa la variante de OpenCV sin ventanas. | `python -m pip uninstall -y opencv-python-headless` y luego `python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.14.0.94`. |
| `No se pudo abrir la cámara 0` | Otra aplicación usa la webcam o el índice no corresponde. | Cerrar la otra aplicación o cambiar `CAMERA_INDEX` en `.env`. |
| `No se encontró el modelo en models/modelo_rostros.pt` | Todavía no se entrenó el modelo. | Ejecutar `notebooks/entrenamiento.ipynb` completo. |

## Limitaciones conocidas

- **Dataset pequeño.** Entre uno y tres videos o sesiones de unos 30 segundos por persona. El modelo todavía depende del lugar y de la luz de cada grabación.
- **Cámaras distintas dentro del dataset.** Cinco personas se grabaron con teléfono y dos (Alexis Barriga y Jeremy Jácome) con la webcam que usa la aplicación. Con la versión anterior, otras personas frente a esa cámara recibían el nombre de Alexis Barriga. El augmentation robusto y la verificación por similitud lo reducen, pero no lo eliminan: en la prueba, 3 de 123 rostros no registrados, 2 imágenes de Jeremy Jácome y 1 de Damian Iza todavía reciben ese nombre. La única medición con una persona no registrada frente a la webcam se hizo con el modelo anterior. Para las personas grabadas con teléfono, la exactitud en vivo puede ser menor que la medida. Se corrige capturando a todas las personas con la misma cámara y en días distintos.
- **Lentes de Jeremy Jácome.** Su entrenamiento solo lo muestra con lentes. Sin ellos el sistema casi no lo reconoce (4 de 57 imágenes) y a veces le da el nombre de Alexis Barriga. Añadir a su entrenamiento un video de teléfono sin lentes no lo corrigió (ver «Intento con un video de teléfono de Jeremy Jácome»). Falta capturarlo sin lentes con la webcam.
- **Sesión de webcam sustituta.** Las imágenes de webcam de Carlos Ortega se tomaron a su video en la pantalla de un teléfono, no a él, y todas son de entrenamiento. No hay otras con las que medir si la aplicación lo reconoce en persona, y la red puede asociar el aspecto de una pantalla con su clase.
- **Resultado desigual entre personas.** Con las dos verificaciones, en las imágenes de prueba Carlos Ortega aparece con su nombre en el 55 % y Alexis Barriga en el 53 %; Carlos Parreño en el 30 %, Jeremy Jácome en el 27 %, Mateo López en el 25 % y Marco en el 22 %. A Damian Iza no se lo reconoce en ninguna. El resto del tiempo figuran como «Desconocido». Al pasar los videos retenidos completos por la aplicación, con el detector y el suavizado, Carlos Ortega aparece con su nombre en el 59 % de los cuadros, Carlos Parreño en el 26 %, Mateo López en el 11 % y Damian Iza en ninguno; en esos tres últimos videos, cerca del 2 % de los cuadros recibe el nombre de otra persona.
- **Rechazo de desconocidos imperfecto.** El clasificador siempre elige una clase; los dos umbrales filtran los casos de baja confianza o poco parecido, pero parte de los desconocidos recibe un nombre (2,4 % en prueba, y 10,6 % con un encuadre más cerrado), el 1,9 % de las imágenes de registrados recibe el nombre de otra persona y la mayoría de los registrados aparece como «Desconocido». Los umbrales se calibraron con rostros sintéticos, y frente a la webcam las tasas pueden ser distintas. Las cifras medidas están en la sección de resultados.
- **Resultados variables entre entrenamientos.** Las cifras corresponden a una ejecución con semilla 42; con otra semilla la exactitud de validación cambia varios puntos. En tres ejecuciones con datasets distintos cambiaron la configuración seleccionada, los umbrales calibrados y el reparto del reconocimiento entre personas. La configuración exportada en esta, con el extractor congelado, ganó por 23 imágenes de validación en un solo entrenamiento.

- **Sin detección de vida.** Una foto o un video mostrado frente a la cámara puede ser reconocido como la persona real.
- **No es escalable.** Registrar a una persona nueva obliga a capturar sus rostros y reentrenar. Los embeddings solo verifican la decisión del clasificador; no reemplazan el entrenamiento.
- El análisis completo está en la sección 10 del notebook.

## Nota de privacidad

- El rostro es un dato biométrico, considerado dato sensible por la Ley Orgánica de Protección de Datos Personales del Ecuador.
- Cada persona registrada firmó un consentimiento informado (formato en `docs/consentimiento_informado.docx`) que autoriza el uso académico de sus imágenes y establece su eliminación al cierre del periodo. Los consentimientos firmados están en la carpeta de Drive compartida con el docente.
- Los rostros no registrados son sintéticos: no pertenecen a ninguna persona real. No se usaron fotos de terceros ni de redes sociales.
- Las imágenes del dataset y el modelo entrenado no se publican en este repositorio (`.gitignore` excluye `data/`, `models/` y los archivos `.pt`); solo se comparten con el docente.
- El notebook ejecutado muestra rostros en sus salidas: se publica únicamente con el consentimiento de quienes aparecen.
- El sistema es una demostración académica y no debe usarse para control de acceso, asistencia ni vigilancia.

## Uso de inteligencia artificial

Se utilizó un asistente de IA generativa (Claude, de Anthropic) como apoyo para generar y depurar el código, ejecutar las capturas de webcam y los entrenamientos, obtener los rostros sintéticos, analizar el fallo observado en la prueba en vivo y proponer su corrección, y redactar el borrador de la documentación y de los análisis. La grabación de los videos, la obtención del consentimiento, la prueba en vivo que detectó el fallo, la revisión del código y de los resultados y la demostración estuvieron a cargo de los integrantes. La declaración completa está en la sección 10 del notebook.
