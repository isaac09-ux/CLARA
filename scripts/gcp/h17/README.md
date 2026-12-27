# H17 · FPS efectivos de CLARA

El ensayo usa los primeros 1,800 cuadros de `smoke_20261010` a 60 FPS con ByteTrack, YOLO26x-pose a 1280, VBallNet V4c con paso 1, OCR Helium y video anotado por NVENC. Las opciones del ensayo se aplican en sus contenedores. El flujo habitual conserva sus valores.

Desde la raíz de esta rama en Cloud Shell, ejecuta una de estas opciones con `bash scripts/gcp/h17/lanzar.sh` seguido de la opción.

| Opción | Alcance |
|---|---|
| `--comprobar-l4` | Verifica archivos, motor TensorRT y servicios para la prueba L4. |
| `--solo-l4` | En una sola L4 Spot, compara el control de 12 workers con 16 y lectura anticipada del siguiente cuadro durante el render. Mide el conjunto de ambos cambios y muestra los tiempos por fase. |
| `--comprobar` | Añade la revisión del tipo y la versión de TPU. Es la opción predeterminada. |
| `--ejecutar` | Compara TPU v6e-1 para pose y L4 para balón y video contra la misma L4 ejecutando todo. En ambos usa 16 workers y lectura anticipada. |
| `--con-deep` | Añade Deep OC-SORT con ReID en CPU y sin otro render. Sólo permite comparar bucle y dorsales de este pase adicional. |
| `--diagnosticar UUID` | Consulta el registro de un build de los últimos siete días. Usa el UUID de Cloud Build, distinto del identificador de la prueba. No lanza máquinas ni repite la construcción. |
| `--precargar` | Construye y guarda las imágenes de datos del ensayo. Añade `--con-deep` para preparar también el clasificador de la variante Deep en la TPU. |
| `--reanudar ID` | Continúa una prueba H17 que ya use el esquema de checkpoints con el mismo commit. |
| `--recoger ID` | Vuelve a generar el reporte de una prueba terminada. |

Las comprobaciones leen objetos del bucket y no crean máquinas. Las ejecuciones consumen recursos de Cloud Build, máquinas Spot, Vertex AI, almacenamiento y transferencia. Cada prueba ejecuta OCR dos veces y Deep añade una tercera. La comprobación de orden TPU repite la pose en serie sin consultas OCR. Exige igualdad de los tracks crudos entre las dos ejecuciones TPU o entre los dos pases L4 en modo local.

## Cómo leer el resultado

Los FPS efectivos se calculan desde el arranque del primer proceso de análisis hasta el término del último, incluidos calentamiento, inferencia, OCR, intercambio entre hosts y finalización del MP4. La comparación híbrida presupone relojes sincronizados. Se reporta aparte la preparación de imágenes y máquinas. La verificación del MP4 y su posterior subida a GCS quedan fuera. El informe comprueba 1,800 paquetes H.264, 1920×1080 a 60 FPS y la ruta NVENC en ambos videos.

La TPU procesa el siguiente lote de ocho imágenes mientras la CPU asocia el anterior. El tiempo de las etapas puede solaparse. El control en serie se ejecuta después y puede encontrar compilaciones en caché. Compara el tiempo total y revisa los avisos, el número de consultas, los límites de servicio, las detecciones de balón y la calidad antes de decidir. El mínimo del bucle es 21 FPS y el objetivo 24 o más. Repite en el clip largo antes de generalizar el resultado de 30 segundos.

Para comprobar dorsales, deja el ZIP original en `~/CLARA_TPU_L4_H17.zip` o exporta `CLARA_REFERENCIA` con la ruta al ZIP o a su CSV. Se comprueba la huella del CSV en Cloud Shell. Las 2,269 posiciones son una muestra de referencia, no una etiqueta de todas las jugadoras. El emparejamiento exige mejor IoU mutuo de al menos 0.60 y margen de 0.10. Sin ese archivo sólo hay medición de rendimiento y consistencia. Se puede añadir después con `--recoger ID`.

## Preparar una vez y ejecutar

Desde la raíz de CLARA en Cloud Shell, comprueba los datos, prepara las imágenes y ejecuta el ensayo de ByteTrack.

```bash
bash scripts/gcp/h17/lanzar.sh --comprobar &&
bash scripts/gcp/h17/lanzar.sh --precargar &&
bash scripts/gcp/h17/lanzar.sh --ejecutar
```

Las siguientes ejecuciones de esa versión sólo necesitan `--ejecutar`. Para medir un arranque sin precarga usa `H17_PRECARGA=off bash scripts/gcp/h17/lanzar.sh --ejecutar`. Si no existe una precarga del digest exacto, el lanzador usa el registro. Los cambios de código o de imagen base pueden requerir otra precarga. La variante Deep comparte la imagen L4.

- La L4 conserva CUDA, TensorRT, ONNX Runtime GPU, NVENC y el stack del control de pose y OCR. La construcción en dos etapas separa bibliotecas NVIDIA, PyTorch y los demás paquetes. La TPU lleva PyTorch CPU, XLA, pose, asociación y OCR. Sólo la TPU de Deep incluye los pesos del clasificador. Se excluyen las dependencias opcionales de audio y embeddings.
- La precarga usa una imagen de **datos** por función y digest sobre el sistema original de cada acelerador. Cloud Build empaqueta Docker en ext4. Al arrancar, la L4 recibe un disco de borrado automático y la TPU v6e-1 recibe un Hyperdisk Balanced zonal. Se monta en modo de sólo lectura y se verifica el ID de configuración contra el manifiesto de Artifact Registry. Un digest incorrecto detiene la prueba.
- `--precargar` no reserva aceleradores. Consume Cloud Build y almacenamiento. Las imágenes globales `clara-h17-*` permanecen en el proyecto hasta que las retires. Puedes listarlas con `gcloud compute images list --no-standard-images --filter='labels.clara-h17:*'`. El lanzador elimina el archivo de transferencia tras intentar importar la imagen. Si se interrumpe el proceso, revisa también `h17-temporal/ID/`.
- El informe separa arranque, descarga de entradas, carga local, bucle, inferencia, OCR y render. Con el registro, se mide la unión de intervalos observados de descarga y extracción de capas de Docker. Pueden solaparse. Si Docker no informa una fase, aparece `s/d`. Con precarga, la descarga de capas del registro vale cero. La lectura del disco y la importación de Docker están en la carga local. El acceso al manifiesto se incluye en el tiempo total de imagen. La métrica de pose incluye la transferencia y, en L4, el seguimiento. El tiempo dedicado a V4c en modo híbrido incluye la decodificación y los checkpoints.

## Recuperación entre zonas

El lanzador solicita ambos hosts en paralelo y valida el catálogo antes de pedir capacidad Spot. Por defecto prueba v6e-1 en `us-central1-b,us-east1-d,us-east5-a,us-east5-b` y G2 en `us-west1-a,us-east1-c,us-central1-b,us-east4-a,us-central1-a`. Prioriza la misma región cuando sea posible. Puedes fijar el orden con `H17_TPU_ZONES` y `H17_L4_ZONES`, separando las zonas con comas. Conserva el tipo de acelerador.

Ante falta de capacidad confirmada se pasa a la siguiente zona. Si desaparece un host, se libera el intento antes de reservar reemplazos y se prioriza otra región para el rol afectado. Se vuelven a pedir los roles con fases pendientes. `H17_INTENTOS` admite de 1 a 3 intentos por invocación, con 2 predeterminados incluido el primero. Un fallo del código, de un modelo, permisos, cuota o un estado incierto no dispara otra reserva automática.

Cada fase publica su marcador en `fases/` después de guardar sus entregables. La TPU guarda bloques de 120 cuadros y la L4 de 300 en `checkpoints/`. Al reanudar, se relee el video para reconstruir el contexto y se restaura el seguimiento. No se repite la inferencia de los bloques confirmados. El trabajo que seguía en memoria o en tránsito puede repetirse. OCR reutiliza respuestas confirmadas que coincidan con los recortes y parámetros. Un render incompleto se repite desde el inicio. Una recuperación sirve para obtener resultados, pero queda fuera del comparativo de velocidad.

Mantén Cloud Shell abierto para la supervisión automática. Si se corta la sesión, usa el ID de la misma prueba y el mismo commit.

```bash
bash scripts/gcp/h17/lanzar.sh --reanudar ID
```

Una reserva exclusiva en GCS evita dos intentos simultáneos. Si falta la confirmación de limpieza, se verifican las bajas en las zonas guardadas. Si la reserva anterior sigue activa, revisa los recursos antes de ejecutar `bash ~/CLARA_pruebas/ID/limpiar.sh`. Este comando elimina las máquinas de la prueba y su disco auxiliar de TPU. La L4 tiene un límite de 30 minutos y la TPU intenta borrarse a los 35 minutos si su arranque y permisos lo permiten. Si el supervisor desaparece, comprueba que no queden discos `ID-aN-cache` en la zona TPU. Las pruebas anteriores a este esquema carecen de los bloques necesarios.

## Resultados y diagnóstico

El resumen queda en `~/CLARA_pruebas/ID/resumen.json` y `~/ID.zip`. Los videos quedan en `videos/` dentro del prefijo de la prueba. Mantén privados los archivos del partido. Si falla la construcción, H17 consulta los últimos mensajes de Cloud Logging y guarda el registro local en `~/CLARA_pruebas/ID/build-ROL.log`.

En cada intento los dos hosts híbridos intentan guardar los últimos 64 KiB de sus registros cada 30 segundos. La TPU también intenta dejar `estado/tpu.apagado` al apagarse. Tras sustituir ID y el número de intento, consulta los registros con estos comandos.

```bash
R="gs://clara-scouting-gen-lang-client-0253000117/out/smoke_20261010_ID"
A="$R/intentos/1"
gcloud storage ls -l "$A/estado/*" "$A/logs/*" "$R/fases/*"
gcloud storage cat "$A/tpu.arranque.json" "$A/l4.arranque.json"
gcloud storage cat "$A/logs/tpu.parcial.log" | tail -25
```

Implementado por OpenAI Codex.
