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
| `--recoger ID` | Vuelve a generar el reporte de una prueba terminada. |

Las comprobaciones leen objetos del bucket y no crean máquinas. Las ejecuciones consumen recursos de Cloud Build, máquinas Spot, Vertex AI, almacenamiento y transferencia. Cada prueba ejecuta OCR dos veces y Deep añade una tercera. La comprobación de orden TPU repite la pose en serie sin consultas OCR. Exige igualdad de los tracks crudos entre las dos ejecuciones TPU o entre los dos pases L4 en modo local.

## Cómo leer el resultado

Los FPS efectivos se calculan desde el arranque del primer proceso de análisis hasta el término del último, incluidos calentamiento, inferencia, OCR, intercambio entre hosts y finalización del MP4. La comparación híbrida presupone relojes sincronizados. Se reporta aparte la preparación de imágenes y máquinas. La verificación del MP4 y su posterior subida a GCS quedan fuera. El informe comprueba 1,800 paquetes H.264, 1920×1080 a 60 FPS y la ruta NVENC en ambos videos.

La TPU procesa el siguiente lote de ocho imágenes mientras la CPU asocia el anterior. El tiempo de las etapas puede solaparse. El control en serie se ejecuta después y puede encontrar compilaciones en caché. Compara el tiempo total y revisa los avisos, el número de consultas, los límites de servicio, las detecciones de balón y la calidad antes de decidir. El mínimo del bucle es 21 FPS y el objetivo 24 o más. Repite en el clip largo antes de generalizar el resultado de 30 segundos.

Para comprobar dorsales, deja el ZIP original en `~/CLARA_TPU_L4_H17.zip` o exporta `CLARA_REFERENCIA` con la ruta al ZIP o a su CSV. Se comprueba la huella del CSV en Cloud Shell. Las 2,269 posiciones son una muestra de referencia, no una etiqueta de todas las jugadoras. El emparejamiento exige mejor IoU mutuo de al menos 0.60 y margen de 0.10. Sin ese archivo sólo hay medición de rendimiento y consistencia. Se puede añadir después con `--recoger ID`.

## Recuperación y costos

Si falla la construcción, H17 muestra la imagen afectada y consulta sus últimos 100 mensajes en Cloud Logging. Conserva la salida en `~/CLARA_pruebas/ID/build-tpu.log` o `build-l4.log`. Si faltan permisos para consultar los registros, abre el enlace que imprime el lanzador.

Mantén Cloud Shell abierto. El lanzador muestra el ID y el prefijo del bucket. El resumen se guarda en `~/CLARA_pruebas/ID/resumen.json` y se genera `~/ID.zip`. Los MP4 quedan en `videos/` dentro del prefijo de la prueba. Mantén privados los archivos del partido.

El controlador intenta eliminar cada máquina al terminar y también ante un error. La L4 tiene un límite de 30 minutos. En la TPU se programa además un intento de borrado a los 35 minutos sujeto al arranque del sistema y a los permisos de la cuenta. Si se pierde la sesión, comprueba si quedan máquinas de la prueba y usa `bash ~/CLARA_pruebas/ID/limpiar.sh` sustituyendo ID por el identificador impreso. Una interrupción Spot invalida el ensayo. Las imágenes y los objetos quedan en el proyecto.

### Si desaparece la TPU

El lanzador consulta la TPU aproximadamente cada 30 segundos. Ante `NOT_FOUND` comprueba también el listado de la zona. Si confirma que el nodo desapareció antes de `tpu.ok`, cancela el ensayo e intenta liberar la L4. Si falla la consulta por permisos o por red, conserva el recurso en la lista de pendientes de limpieza.

Durante la prueba híbrida cada máquina intenta actualizar los últimos 64 KiB de su registro en `logs/tpu.parcial.log` o `logs/l4.parcial.log` cada 30 segundos. Al apagarse antes de terminar, la TPU intenta subir `estado/tpu.apagado` con la hora, el indicador `preempted` si está disponible y el final del registro. Si se corta la red, puede quedar sólo la copia periódica. Un valor `UNKNOWN` deja abierta la causa del apagado.

Para consultar los registros desde otra pestaña, sustituye `ID` por el identificador completo de la prueba.

```bash
R="gs://clara-scouting-gen-lang-client-0253000117/out/smoke_20261010_ID"
gcloud storage ls -l "$R/estado/*" "$R/logs/*"
gcloud storage cat "$R/logs/tpu.parcial.log" | tail -25
```

La caché de balón puede sobrevivir a la interrupción. Por sí sola no permite regenerar el video anotado ni calcular los FPS efectivos de la prueba. El lanzador no reserva máquinas de reemplazo.

Implementado por OpenAI Codex.
