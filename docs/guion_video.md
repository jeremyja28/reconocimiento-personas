# Guion del video demostrativo

**Proyecto:** Sistema de Reconocimiento de Personas en Video en Vivo con Transfer Learning
**Integrantes:** Jeremy Jácome y Alexis Barriga
**Duración objetivo:** 11 minutos 55 segundos (el enunciado admite de 8 a 12 minutos)

Los textos están escritos para decirse a ritmo normal. Las cifras salen del notebook ejecutado; si se vuelve a entrenar, hay que actualizarlas. Si en el ensayo el tiempo se pasa, lo primero que se recorta es la lectura de cifras de la parte 3B: la tabla ya está en pantalla.

## Reparto y tiempos

| Parte | Tiempo | Acumulado | Quién habla | Qué se ve |
|---|---|---|---|---|
| 1. Presentación | 1:00 | 1:00 | Alexis y Jeremy | La portada y el diagrama del README con la voz de Alexis; Jeremy en su cámara |
| 2. Dataset | 1:20 | 2:20 | Jeremy (grabado aparte) | Sección 1 del notebook |
| 3. Entrenamiento | 5:00 | 7:20 | Jeremy (3A y 3C, grabado aparte), Alexis (3B) | Secciones 3 a 8 del notebook |
| 4. Ejecución de la aplicación | 1:20 | 8:40 | Alexis | Estructura del repositorio, instalación y arranque |
| 5. Pruebas en vivo | 2:10 | 10:50 | Alexis | Panel de pruebas con la cámara, sin cortes; Jeremy aparece en una imagen y en un video |
| 6. Cierre | 1:05 | 11:55 | Alexis y Jeremy | Jeremy en su cámara; la voz de Alexis sobre una lámina |

## Grabación por separado

Jeremy no estará presente en la grabación. Cada integrante graba lo suyo y las piezas se unen en la edición.

**Alexis** graba su voz leyendo sus textos de las partes 1, 3B, 4 y 6; en la edición van sobre láminas, igual que los de Jeremy. La parte 5 es la única que se graba con la pantalla: el panel de pruebas con la cámara en vivo, en una sola toma. En las partes en que habla Jeremy no graba nada.

**Jeremy** se graba en cámara, en un lugar silencioso y con la luz de frente, leyendo sus textos y mirando a la cámara. Hace un video por cada texto suyo, dieciocho en total, y nombra cada archivo con su parte y su número (por ejemplo, `Parte2Video3.mp4`). En la edición, en las partes 2, 3A y 3C su voz va sobre láminas con el contenido del notebook ejecutado (texto, código, tablas y figuras tal como quedaron guardados) y su imagen, en un recuadro; en las partes 1 y 6 aparece a pantalla completa.

**Para la parte 5**, Jeremy envió además un video suyo de unos 20 segundos, con y sin lentes, grabado con su teléfono, que no se usa para entrenar: `data/videos/video12.mp4`. Alexis lo abre en el panel con el botón «Abrir video». Antes abre, con el botón «Abrir imagen», una imagen de la sesión de webcam de Jeremy que la red no vio: `data/conocidos/jeremy_jacome/jeremy_jacome_20261204_160735_0108.jpg`.

## Antes de grabar

1. Ensayar con el panel de pruebas (`python src/interfaz.py`) en el mismo lugar y con la misma luz de la grabación. Probar primero lo que falló en la versión anterior: que otra persona se ponga frente a la webcam y comprobar que no aparece con el nombre de Alexis. Es la comprobación más importante: en las pruebas del notebook ese nombre vuelve a ser el más repetido entre los errores. Probar también que el video de otra persona, mostrado en un teléfono, no aparezca como Carlos Ortega: sus imágenes de webcam se tomaron a un video en un teléfono. Si algo de esto ocurre, o si Carlos Ortega está presente, capturarlo con la webcam y volver a ejecutar el notebook antes de grabar (las cifras de este guion cambian):

   ```
   python scripts/capturar_rostros.py --nombre carlos_ortega --cantidad 120 --intervalo 0.25 --espera 8
   ```

   Para una persona no registrada se agrega `--desconocido`. Solo con su consentimiento. El entrenamiento solo tiene a Jeremy con lentes y con la webcam. Se probó añadir un video de teléfono suyo, con y sin lentes, y se descartó porque aumentaba los nombres equivocados (ver «Preguntas probables»).
2. Saber qué esperar de cada persona. Las cinco personas grabadas con teléfono pueden aparecer como «Desconocido» frente a la webcam. En las imágenes de prueba el sistema reconoce a Carlos Ortega en el 55 % y a Alexis en el 53 %; a Carlos Parreño en el 30 %, a Jeremy en el 27 %, a Mateo López en el 25 % y a Marco en el 22 %; a Damian Iza, en ninguna. Jeremy debe salir con lentes: con ellos el sistema lo reconoce en el 60 % de las imágenes de una sesión que no vio, y sin ellos, en el 7 %. Su video para la parte 5 viene de otra cámara: en el panel aparece como «Desconocido» en el 99 % de los cuadros y, en 7 de 622, con el nombre de Carlos Parreño. La imagen de su sesión retenida sí aparece con su nombre. A Carlos Ortega lo reconoce en el 56 % de las imágenes de webcam con que se entrenó; con él presente todavía no se ha probado.
3. Para quien no esté presente o no sea reconocido en vivo, usar el botón «Abrir video» con su video retenido, que la red no vio: video 2 (Carlos Ortega), video 6 (Carlos Parreño), video 8 (Mateo López) o video 9 (Damian Iza). Para Jeremy se usan la imagen de su sesión retenida y el video 12, que envió para la parte 5. El video 3 (Marco) sí participó en el entrenamiento, y hay que decirlo si se usa. Con el modelo actual el video 9 no muestra el nombre de Damian Iza en ningún cuadro: si se usa, es para mostrar esa limitación.
4. La barra del panel solo cambia el umbral de confianza. La similitud mínima es fija, así que bajar la barra no siempre basta para que aparezca un nombre. Si se cambia el umbral, decirlo en el video: es un parámetro configurable y la sección 7 del notebook muestra el costo de bajarlo.
5. Tener abierto el panel de pruebas (`python src/interfaz.py`) con el entorno ya instalado: es lo único que se graba con la pantalla.
6. Las láminas de las partes 1, 2, 3, 4 y 6 salen del notebook ejecutado y del README tal como están guardados. No hace falta volver a ejecutar nada para grabar.
7. Tener presentes a las personas registradas que puedan asistir, con su consentimiento firmado, y a una persona no registrada que también acepte aparecer. Jeremy no estará presente: aparece en una imagen de su sesión retenida y en su video.
8. Grabar la pantalla con audio (OBS, o `Win + Alt + R` en Windows). La parte 5 se graba en una sola toma, sin cortes.

---

## Parte 1. Presentación (1:00)

**En pantalla:** la portada del proyecto con la voz de Alexis y Jeremy en su cámara, alternados en la edición. Al nombrar las etapas, el diagrama de arquitectura del README.

**ALEXIS:** Buenos días. Somos Alexis Barriga y Jeremy Jácome, de séptimo A de Sistemas de Información de la PUCE Ambato. Este es nuestro proyecto de la asignatura Análisis, Procesamiento y Aplicación de IA, con el ingeniero Alex Mora.

**JEREMY:** El problema es el siguiente: a partir del video en vivo de una cámara, el sistema debe detectar cada rostro, decir a cuál de las personas registradas pertenece y responder «Desconocido» cuando no es ninguna de ellas.

**ALEXIS:** Cada cuadro del video pasa por cuatro etapas. Primero, la captura con OpenCV. Segundo, la detección del rostro con MediaPipe, que lo recorta. Tercero, el reconocimiento con una red MobileNetV3-Small adaptada con transfer learning. Y cuarto, la visualización: la caja, el nombre, la confianza y los cuadros por segundo.

**JEREMY:** En este video mostramos el dataset, el entrenamiento, la aplicación funcionando y sus límites.

---

## Parte 2. Dataset (1:20)

**En pantalla:** sección 1 del notebook. Mostrar la tabla de carpetas, la tabla de imágenes por persona y partición, y la figura con ejemplos de rostros recortados.

**JEREMY:** El dataset es propio. Registramos a siete personas: Alexis y yo, que somos integrantes del equipo, y Carlos Ortega, Carlos Parreño, Damian Iza, Marco y Mateo López. A ellos cinco los grabamos con el teléfono en videos de unos treinta segundos, y a nosotros dos con la webcam del computador. Hay variedad: distintos lugares, con y sin gorra, con y sin lentes.

**JEREMY:** Los rostros se extraen con nuestro script `capturar_rostros.py`, que usa el mismo detector de la aplicación. Guardamos 240 rostros por persona. De Carlos Ortega añadimos 94 tomados con la webcam a su video, porque no pudo venir, y de mí hay 327, de tres sesiones. En total son 1.861.

**JEREMY:** La división no es al azar por imagen, es por sesión de grabación. De cada persona retenemos un video o una sesión completa que la red nunca ve al entrenar: la mitad va a validación y la otra mitad a prueba. Lo hicimos así porque los cuadros de un mismo video son casi iguales y, mezclados, inflan las métricas.

**JEREMY:** Cada persona registrada firmó un consentimiento informado. Para el conjunto de no registrados no usamos fotos de terceros: son 246 rostros sintéticos, generados por una red, que no pertenecen a ninguna persona real. Las imágenes y el modelo no se suben a GitHub.

---

## Parte 3. Entrenamiento (5:00)

### 3A. Modelo y transfer learning (1:05)

**En pantalla:** sección 3 (tabla de parámetros y latencia), sección 2 (figura con ejemplos de augmentation) y sección 4 (código de `crear_modelo` y `crear_optimizador`).

**JEREMY:** Elegimos MobileNetV3-Small con pesos preentrenados en ImageNet. Tiene dos millones y medio de parámetros, la mitad que EfficientNet-B0, y en la medición del notebook clasifica un rostro en unos 39 milisegundos frente a 64, medidos con el equipo ocupado. Como la aplicación corre en tiempo real y en CPU, esa diferencia decide.

**JEREMY:** Reemplazamos la última capa, de mil salidas, por una de siete, una por persona. Probamos dos formas de transferir: extracción de características, que congela el extractor y entrena solo el clasificador, y fine-tuning, que ajusta toda la red con una tasa diez veces menor en el extractor. Las capas BatchNorm quedan fijas porque el dataset es pequeño.

**JEREMY:** La línea base usa fine-tuning, AdamW, el planificador StepLR, un máximo de ocho épocas y early stopping con paciencia de tres. El aumento de datos es robusto: además de giros y cambios de brillo, imita otra cámara con baja resolución, desenfoque, ruido y luz desigual. Más adelante explicamos por qué.

### 3B. Laboratorio de experimentos (1:30)

**En pantalla:** secciones 4 y 5 del notebook ejecutado: el registro por época del entrenamiento base, las curvas y la tabla comparativa de los experimentos, tal como quedaron guardados.

**ALEXIS:** Este es el entrenamiento de la línea base. En cada época se ve la pérdida de entrenamiento, la pérdida de validación y la exactitud de validación.

**ALEXIS:** Hicimos cuatro experimentos A/B. Cada uno cambia una sola variable respecto a la línea base, y escribimos la hipótesis antes de ejecutarlo.

**ALEXIS:** Uno: extracción de características contra fine-tuning. Esperábamos que ganara el fine-tuning y ganó la extracción, 67,4 % contra 61,2 %. Dos: aumento de datos leve contra robusto. Ganó el leve, 69,0 % contra 61,2 %. Tres: AdamW contra SGD. Gana AdamW, 61,2 % contra 58,8 %. Cuatro: tasa constante contra StepLR. Empate exacto: la mejor época es la segunda y StepLR recién reduce la tasa en la cuarta, así que las dos variantes entregan el mismo modelo.

**ALEXIS:** Estos márgenes hay que leerlos con cuidado: cada variante se entrenó una sola vez y la validación oscila mucho entre épocas. En la ejecución anterior, con seis personas, ganaron el fine-tuning y el aumento robusto. Aplicamos el criterio que fijamos antes de entrenar, la mayor exactitud de validación entre las configuraciones con aumento robusto: la configuración final es la extracción de características, con los pesos de la quinta época. El aumento leve queda fuera porque no entrena con variaciones de cámara, y eso la validación no lo mide.

### 3C. Evaluación, umbrales y Grad-CAM (2:25)

**En pantalla:** sección 6 (exactitud y matriz de confusión), sección 7 (histograma de confianzas, histograma de similitud y tabla de la prueba) y sección 8 (figura de Grad-CAM y tabla del atajo de cámara).

**JEREMY:** En el conjunto de prueba la exactitud es de 70,4 %, y de 74,6 % en los videos que la red no vio. El error más repetido de la matriz es Damian Iza clasificado como Alexis, veinticuatro veces.

**JEREMY:** Cuando probamos en vivo la versión anterior, otras personas frente a la webcam aparecían con el nombre de Alexis. Alexis era el único capturado con la webcam; los demás, con teléfono. La red aprendió el aspecto de la cámara además del rostro, y las métricas no lo mostraban porque a cada persona la evaluábamos con su misma cámara.

**JEREMY:** Lo corregimos con cuatro cambios. El primero es el aumento robusto. El segundo es una segunda verificación. Para responder «Desconocido» calibramos un umbral de confianza: 0,723. Pero la confianza puede ser alta ante un rostro ajeno. Por eso comparamos además el embedding del rostro, que es el vector de 1.024 valores que la red calcula antes de su última capa, con el promedio de los ejemplos de esa persona. Si la similitud no llega a 0,720, la respuesta es «Desconocido».

**JEREMY:** El tercero son las imágenes de webcam de Carlos Ortega y el cuarto, mi registro con la webcam. Antes de registrarme me puse frente a la cámara como persona no registrada: la aplicación respondió «Desconocido» en el 96,6 % de los cuadros y nunca me puso el nombre de Alexis.

**JEREMY:** Con las dos condiciones, en la prueba se acepta por error al 2,4 % de los desconocidos, y 7 de 375 imágenes de registrados reciben el nombre de otra persona. El costo es alto: se rechaza al 67,2 % de las imágenes de los registrados, y a Damian Iza no se lo reconoce en ninguna. Preferimos ese error a dar un nombre equivocado.

**JEREMY:** Con Grad-CAM vemos dónde mira el modelo. En mi acierto, la activación está en la boca y en el puente de los lentes. Los dos errores son imágenes mías sin lentes, clasificadas como Alexis: el entrenamiento solo me tiene con lentes, y el modelo usa ese atajo. La segunda verificación rechaza los dos.

**JEREMY:** Exportamos el mismo modelo que evaluamos, con sus pesos, las clases, los dos umbrales y el prototipo de cada persona.

---

## Parte 4. Ejecución de la aplicación (1:20)

**En pantalla:** la estructura del repositorio y el README. Después, los comandos de instalación y de arranque.

**ALEXIS:** Este es el repositorio. El código está separado por responsabilidad: `detector.py` detecta y recorta, `reconocedor.py` carga el modelo y decide con los dos umbrales, `app.py` captura el video y dibuja, y `config.py` lee la configuración desde un archivo.

**ALEXIS:** La instalación son cinco pasos, que están en el README.

**En pantalla:** mostrar los comandos ya escritos, uno por uno.

```
git clone <enlace del repositorio>
cd reconocimiento-personas
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install --no-deps grad-cam==1.5.7
copy .env.example .env
```

**ALEXIS:** Clonamos el repositorio, creamos el entorno virtual, instalamos las librerías con las versiones fijadas y copiamos el archivo de configuración.

**ALEXIS:** El modelo entrenado no está en GitHub porque se entrenó con datos biométricos. Se descarga de la carpeta de Drive compartida con el docente y se copia en la carpeta `models`.

**En pantalla:** copiar `modelo_rostros.pt` a `models/` y ejecutar:

```
python src/app.py
```

**ALEXIS:** Con un solo comando se abre la cámara. La aplicación aplica el mismo preprocesamiento del entrenamiento: el mismo recorte, escala de grises, 224 por 224 píxeles y la misma normalización.

---

## Parte 5. Pruebas en vivo (2:10, una sola toma)

**En pantalla:** el panel de pruebas (`python src/interfaz.py`) con «Cámara en vivo» activa y los FPS visibles arriba a la izquierda de la imagen. No se corta la grabación en toda esta parte.

**ALEXIS:** También hicimos un panel de pruebas con el mismo modelo. Tiene botones para abrir la cámara, cargar un video o una imagen, una barra para mover el umbral de confianza y un resumen de cuántos cuadros recibió cada etiqueta. Las pruebas en vivo las hacemos aquí.

| Prueba | Qué se hace | Qué decir |
|---|---|---|
| 1. Registrados | Cada persona registrada pasa frente a la cámara, una por una | Decir el nombre real y leer el nombre y la confianza que muestra la caja verde |
| 2. Desconocido | Entra una persona no registrada | Señalar la caja roja y la etiqueta «Desconocido» |
| 3. Varias personas | Dos o más personas en el mismo cuadro | Mostrar que cada rostro tiene su propia caja y etiqueta |
| 4. Luz y ángulo | Girar la cabeza, alejarse, tapar parte de la luz | Comentar si la confianza baja o si cambia la etiqueta |
| 5. FPS | Señalar el contador | Leer el valor en voz alta |
| 6. Jeremy y otras personas ausentes | Botón «Abrir imagen» con la imagen retenida de Jeremy; botón «Abrir video» con su video de teléfono y con el video retenido de cada persona ausente | Decir que son imágenes y grabaciones que la red no vio al entrenar |

**ALEXIS:** Empezamos con las personas registradas. Me pongo frente a la cámara: el sistema muestra mi nombre y la confianza. (Repetir con cada persona registrada presente.)

**ALEXIS:** (Si una persona registrada aparece como «Desconocido».) A esta persona la grabamos con teléfono y aquí la ve otra cámara. El sistema prefiere no dar un nombre antes que dar uno equivocado. Abrimos su video retenido, que la red no vio al entrenar.

**ALEXIS:** Ahora entra una persona que no está registrada. La caja cambia a rojo y la etiqueta dice «Desconocido».

**ALEXIS:** Con dos personas en el mismo cuadro, cada rostro se detecta y se clasifica por separado.

**ALEXIS:** Ahora cambio el ángulo y me alejo de la luz. La confianza baja, y cuando cae por debajo del umbral la etiqueta pasa a «Desconocido».

**ALEXIS:** Arriba a la izquierda están los cuadros por segundo: con una persona en pantalla van entre 17 y 19, por encima de los diez que pide el enunciado.

**En pantalla:** botón «Abrir imagen» con `data/conocidos/jeremy_jacome/jeremy_jacome_20261204_160735_0108.jpg`; después, botón «Abrir video» con `data/videos/video12.mp4`.

**ALEXIS:** Jeremy no está hoy aquí. Abro una imagen suya, de la sesión de webcam que la red no vio al entrenar: aparece con su nombre. Ahora abro un video que grabó con su teléfono, en otro lugar: aparece como «Desconocido». A Jeremy lo registramos con esta webcam, y el sistema prefiere no dar un nombre antes que dar uno equivocado. En unos pocos cuadros aparece otro nombre: es el error que medimos en la sección 7.

**Si algo falla en la toma:** decirlo tal cual y relacionarlo con las limitaciones. Por ejemplo: «aquí el sistema le puso un nombre a una persona no registrada; es la falsa aceptación que medimos en la sección 7». Un fallo explicado vale más que una toma editada.

---

## Parte 6. Cierre (1:05)

**En pantalla:** Jeremy en su cámara y la voz de Alexis sobre una lámina con las mejoras y el cierre, alternados en la edición.

**JEREMY:** Las limitaciones. El dataset es pequeño: entre uno y tres videos o sesiones por persona. Cinco personas se grabaron con teléfono y dos con la webcam; redujimos el atajo de cámara que eso produjo, pero falta comprobarlo con más personas frente a la webcam. El sistema es prudente: rechaza a muchos registrados para no dar nombres equivocados. A mí casi no me reconoce sin lentes. Y no hay detección de vida: una foto puede engañarlo.

**ALEXIS:** Las mejoras. Capturar a todas las personas con la cámara de uso, en días distintos y con y sin sus accesorios. Y usar una red entrenada específicamente para producir embeddings de rostros, que permite registrar personas sin reentrenar.

**JEREMY:** Sobre la ética. El rostro es un dato biométrico, un dato sensible según la Ley Orgánica de Protección de Datos Personales. Por eso trabajamos con consentimiento firmado, no publicamos las imágenes ni el modelo, y los eliminaremos al cierre del periodo.

**ALEXIS:** Este sistema es una demostración académica. No debe usarse para control de acceso ni vigilancia. Gracias.

---

## Preguntas probables en la defensa

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué dividir por video y no al azar? | Los cuadros de un video son casi idénticos. Al azar, la validación daba 100 % y el modelo fallaba con un video nuevo de la misma persona. |
| ¿Por qué las BatchNorm quedan fijas? | Con pocos lotes, recalcular sus estadísticas produce un modelo que rinde bien al entrenar y mal al validar. |
| ¿Por qué una tasa de aprendizaje menor en el extractor? | Sus pesos ya son buenos y solo se ajustan levemente; la capa nueva parte de cero y necesita pasos más grandes. |
| ¿Por qué escala de grises y recorte sin margen? | Quitan atajos: color de la luz, gorra, cabello y ropa. En videos no vistos la exactitud subió de 58 % a 70 %. |
| ¿Por qué otra persona aparecía con el nombre de Alexis? | Alexis era el único capturado con la webcam. La red asoció el aspecto de esa cámara con su clase. La prueba no lo mostraba porque cada persona se evaluaba con la misma cámara con que se la grabó. |
| ¿Usaban embeddings antes? | No. La versión anterior decidía solo con la confianza del clasificador. Ahora el embedding se usa como segunda verificación. |
| ¿Qué es el embedding y qué es el prototipo? | El embedding es el vector de 1.024 valores que entra a la última capa de la red. El prototipo de una persona es el promedio de los embeddings de sus imágenes de entrenamiento. Se comparan con similitud coseno. |
| ¿Por qué dos umbrales y no uno? | La confianza compara a los registrados entre sí y puede ser alta con un rostro ajeno. La similitud comprueba que el rostro se parezca a los ejemplos de esa persona. En la prueba, juntas bajan los desconocidos aceptados de 3,3 % a 2,4 % y los nombres equivocados de 12 a 7. |
| ¿Cómo se eligieron los umbrales? | Cada uno se recorre de 0,300 a 0,999 y se toma el valor que maximiza el promedio entre registrados reconocidos y desconocidos rechazados. Primero el de confianza; después el de similitud, con el primero fijo. |
| ¿Por qué el aumento leve queda fuera de la selección? | En validación ganó (69,0 % frente a 61,2 %), pero queda fuera gane o pierda: no entrena con variaciones de cámara, y en la prueba de la sección 8 da el nombre de otra persona hasta en el 71,4 % de los casos, frente al 2,4 % como máximo del sistema actual. |
| ¿Por qué el modelo final es extracción de características y no fine-tuning? | Por el criterio fijado antes de entrenar: mayor exactitud de validación entre las configuraciones con aumento robusto. En esta ejecución ganó por 23 imágenes de 374. El fine-tuning se sobreajusta desde la tercera época; con el extractor congelado la red no puede memorizar los videos. Con más datos esperamos que el fine-tuning vuelva a ganar. |
| ¿Por qué la exactitud bajó respecto a la ejecución anterior? | Quedó en 70,4 % frente a 83,9 % con seis personas. Hay una clase más y el modelo seleccionado es otro. Con un dataset tan pequeño el resultado cambia de un entrenamiento a otro, y está declarado como limitación. |
| ¿Está resuelto el problema de la webcam? | Se redujo. Con Jeremy sin registrar frente a la webcam, la aplicación respondió «Desconocido» en el 96,6 % de los cuadros y nunca dio el nombre de Alexis; esa medición se hizo con el modelo anterior. Con el actual, en la prueba ese nombre todavía lo reciben 3 de 123 rostros no registrados. La corrección de fondo es capturar a todos con la misma cámara. |
| ¿Por qué a Jeremy no lo reconoce sin lentes? | Sus dos sesiones de entrenamiento lo muestran solo con lentes. En la sesión que la red no vio lo reconoce en 36 de 60 imágenes con lentes y en 4 de 57 sin ellos. Probamos añadir un video suyo sin lentes y no lo corrigió. Falta capturarlo sin lentes con la webcam. |
| ¿Hubo un intento anterior con Jeremy? | Sí. Con solo dos sesiones, el modelo no le daba su nombre en ninguna imagen de prueba. Añadimos a su entrenamiento los recortes de la medición previa y volvimos a ejecutar. Está declarado en la sección 6, porque la decisión se tomó conociendo el resultado en prueba. |
| ¿Probaron entrenar con un video de teléfono de Jeremy? | Sí, dos veces. Con el video completo, en su segundo video pasó de 0 % a 70 % de los cuadros con lentes, pero los nombres equivocados en la prueba subieron de 7 a 24 y Carlos Parreño aparecía como Jeremy. Con solo la parte sin lentes, el sistema reconocía a Alexis en 1 de 60 imágenes. En ningún caso lo reconoció sin lentes en ese video. Conservamos el modelo anterior; está en la sección 6. |
| ¿Por qué las imágenes de webcam de Carlos Ortega salen de un video? | No pudo venir a una nueva captura. Su video se reprodujo en un teléfono frente a la webcam. Es un sustituto declarado en el notebook: esas imágenes van solo a entrenamiento, y su video de prueba no se usó. |
| ¿Por qué cambian tanto las cifras de un entrenamiento a otro? | Al añadir imágenes o una persona cambia el número de lotes y, con él, todo el recorrido del entrenamiento. En tres ejecuciones ganaron tres configuraciones distintas. Con un dataset tan pequeño el resultado varía, y está declarado como limitación. |
| ¿Por qué no reentrenar con todos los datos antes de exportar? | Se probó en una versión anterior, con cinco personas: ese modelo aceptaba al 66,7 % de los desconocidos con el mismo umbral, frente al 11,4 % del evaluado, y no quedaba un conjunto aparte para calibrarlo. |
| ¿Por qué a algunos registrados casi no los reconoce? | El sistema exige confianza de 0,723 y similitud de 0,720. En un video no visto reconoce a Carlos Ortega en el 55 % de las imágenes, a Carlos Parreño en el 30 % y a Mateo López en el 25 %; a Damian Iza, en ninguna. Faltan más sesiones por persona y con la cámara de uso. |
| ¿Por qué Jeremy no aparece en vivo? | No pudo asistir a la grabación. Grabó sus partes por separado y en la prueba aparece en una imagen de su sesión retenida y en un video de su teléfono, que la red no vio al entrenar. |
| ¿Para qué sirve el panel de pruebas? | Usa el mismo detector y el mismo modelo que la aplicación, y permite probar con cámara, video o imagen y ver el efecto de mover el umbral de confianza. |
| ¿Por qué rostros sintéticos como no registrados? | El enunciado no admite fotos sin autorización. Un rostro sintético no pertenece a nadie. |
| ¿Qué significa el mapa de Grad-CAM? | Las zonas rojas son las que más empujaron hacia la clase predicha. |
| ¿Qué hace el suavizado de tres cuadros? | Promedia las probabilidades y las similitudes de los tres últimos cuadros de cada rostro para que la etiqueta no parpadee. |
