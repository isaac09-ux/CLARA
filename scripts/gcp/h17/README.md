# H17 · CLARA en una NVIDIA L4

El ensayo de 30 segundos procesa los primeros 1,800 cuadros de smoke_20261010 a 60 FPS. Una sola g2-standard-8 Spot ejecuta YOLO26x-pose a 1280 con TensorRT FP16, ByteTrack, VBallNet V4c en CUDA con paso 1 y el video anotado con NVENC. El OCR sigue en Vertex AI. El lanzador no solicita TPU.

## Desde Cloud Shell

Para usar la precarga de la L4 de la prueba anterior sin construir imágenes, usa este comando desde la raíz del repositorio.

~~~bash
H17_IMAGENES=4bb2533 bash scripts/gcp/h17/lanzar.sh --ejecutar
~~~

Esta opción verifica que la imagen y su precarga estén disponibles y que el código de inferencia coincida. Si alguna condición falla, se detiene antes de pedir la L4. No admite reconstruir ni combinar con --precargar. La ejecución consume recursos de Compute Engine, Vertex AI y almacenamiento.

| Opción de lanzar.sh | Alcance |
|---|---|
| --comprobar o --comprobar-l4 | Verifica proyecto, zonas, entrada, motor TensorRT y orden de cuadros sin reservar recursos. Es la opción predeterminada. |
| --ejecutar | Una pasada l4_base con 12 trabajadores de OCR y video anotado. |
| --solo-l4 | Comparación opcional en la misma L4. Tras l4_base añade l4_byte con 16 trabajadores de OCR y lectura anticipada de video. Realiza dos pasadas de OCR. |
| --precargar | Prepara únicamente la imagen de datos de la L4. Puede generar cargos de construcción y almacenamiento. |
| --estado [ID] | Consulta fases y registros. Sin ID busca la última actividad local. Admite registros de la etapa híbrida. |
| --diagnosticar UUID | Lee el registro de Cloud Build. |
| --recuperar-precarga UUID | Recupera un archivo de precarga L4 de Cloud Build interrumpido en Cloud Shell. Puede crear una imagen de datos. |
| --reanudar ID | Continúa un plan L4 compatible con sus imágenes y número de pasadas originales. Rechaza planes híbridos antes de reservar máquinas. |
| --recoger ID | Descarga y evalúa una prueba terminada, incluidas las comparaciones históricas. |

El identificador conserva el prefijo hyb- para mantener la compatibilidad con los archivos y registros. Un plan nuevo almacena solo_l4=1, la opción comparar_l4 y los commits del lanzador y de la imagen. Para una recuperación omite H17_IMAGENES. Si el plan L4 es anterior a la opción comparar_l4 se conservan las dos pasadas originales.

## Imágenes y recuperación Spot

Sin fijar H17_IMAGENES se busca una imagen compatible en la revisión actual y hasta cinco antecesores por primer padre. Se validan el código del contenedor y la receta de construcción. El lanzador reconoce la transición exacta de la receta antigua a la receta exclusiva de L4. Si falta una imagen compatible, puede iniciar Cloud Build sin cambiar latest. Para medir una descarga desde el registro usa H17_PRECARGA=off sin fijar H17_IMAGENES.

El disco de datos se monta en modo de sólo lectura y se elimina con la máquina. Su imagen global permanece disponible. El arranque verifica la configuración de Docker contra el manifiesto de Artifact Registry. Si Docker informa otro ID local, se contrastan la configuración, las capas y los parámetros de ejecución.

Por defecto se prueban us-west1-a, us-east1-c, us-central1-b, us-east4-a y us-central1-a. H17_L4_ZONES admite una lista separada por comas. Ante una retirada se confirma la baja y se prioriza otra región. H17_INTENTOS admite de uno a tres intentos por invocación, con dos por defecto. Los errores de permisos, de cuota o del programa y los estados inciertos no desencadenan otra reserva automática.

Cada pasada usa su propia carpeta de checkpoints en GCS. Guarda bloques de 300 cuadros y reutiliza respuestas de OCR válidas. La recuperación reconstruye el contexto y repite el trabajo aún sin confirmar, incluido un video incompleto. Los intentos recuperados quedan fuera de las comparaciones de FPS.

Mantén activo el supervisor. Si se interrumpe Cloud Shell consulta --estado ID antes de reanudar. La VM tiene un límite de 30 minutos. Si falta la confirmación de baja, revisa el script ~/CLARA_pruebas/ID/limpiar.sh antes de usarlo. Sólo corresponde a ese intento.

## Resultados

El informe distingue el bucle de inferencia de los FPS efectivos desde el arranque del proceso de análisis hasta que cierra el video anotado. Muestra por separado calentamiento, inferencia, OCR, video, preparación de máquinas, entradas e imágenes. La verificación y subida posterior del video quedan fuera. Las descargas y extracciones pueden solaparse. Una medición ausente aparece como s/d.

El mínimo de 21 FPS y la meta de 24 FPS del bucle se evalúan por separado de la velocidad final. El informe exige 1,800 cuadros de salida, H.264 a 1920×1080 y 60 FPS, TensorRT y evidencia de CUDA y NVENC. En la comparación se verifica la igualdad de los tracks crudos. La modalidad de una pasada no calcula ahorro.

Para comprobar dorsales, indica la ruta del ZIP o CSV original con CLARA_REFERENCIA. También se reconoce ~/CLARA_TPU_L4_H17.zip. Se verifica la huella del CSV en Cloud Shell. Las 2,269 posiciones son una muestra. Sin referencia sólo se miden rendimiento y consistencia. Puedes incorporarla después con --recoger ID.

El resumen queda en ~/CLARA_pruebas/ID/resumen.json y ~/ID.zip. Los videos quedan bajo videos/ en el prefijo de la prueba. El trabajador publica hasta 64 KiB de registros parciales cada 30 segundos. Mantén privados los archivos del partido.
