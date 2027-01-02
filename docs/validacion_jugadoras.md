# Cómo validar los IDs del clip de etapa 3

El ensayo mide 1,800 cuadros a 60 FPS. El cuadro 0 del clip es el 3,600 del video preprocesado. El último es el 5,399. Usa esta prueba para un intervalo sin cambio de cancha. La referencia usa el lado y el dorsal dentro del intervalo.

## Lanzar la prueba con una L4

Desde la raíz del repositorio en Cloud Shell, elige la cantidad de vCPU. El valor por omisión es 8. La comprobación consulta los archivos de entrada y muestra la máquina y las opciones de CLARA sin construir la imagen ni reservar la GPU.

```bash
bash scripts/gcp/run_etapa3_l4.sh --comprobar --vcpus 24
```

La [tabla G2](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines#g2_machine_types) asigna dos L4 a `g2-standard-24`. Para conservar una L4 con 24 vCPU, CLARA solicita una `g2-standard-32` con 12 núcleos visibles y dos hilos por núcleo. [Google factura y aplica cuota por la máquina completa](https://docs.cloud.google.com/compute/docs/instances/customize-visible-cores#pricing). Tanto `--vcpus 24` como `--vcpus 32` consumen la misma cuota y tienen la misma tarifa de VM. Con 8 o 16 se usa la G2 del tamaño correspondiente.

Este comando inicia una ejecución de pago con una VM Spot de hasta 45 minutos y OCR de Vertex AI. Repite el valor elegido en la comprobación.

```bash
ZONE=us-west1-b bash scripts/gcp/run_etapa3_l4.sh --ejecutar --vcpus 24
```

### Seguimiento de la cancha si se mueve la cámara

Para el mismo clip de 60 a 90 s, agrega `--track-court` en ambas llamadas. Si se omite, sigue vigente la calibración fija. La primera orden comprueba entradas. La segunda inicia la VM y el OCR de pago.

```bash
bash scripts/gcp/run_etapa3_l4.sh --comprobar --vcpus 32 --track-court
```

```bash
ZONE=us-west1-b bash scripts/gcp/run_etapa3_l4.sh --ejecutar --vcpus 32 --track-court
```

Cada llamada lee `modelos/smoke_20261010_cal.json` y valida su estructura, escala, tamaño y orientación en Cloud Shell. La VM compara la huella SHA-256 con la de la llamada a `--ejecutar` antes de extraer el clip. La comprobación previa no ve las líneas del video. El cuadro 0 del clip debe corresponder a la vista de la calibración. Si la cámara ya se movió antes del segundo 60, revisa la alineación inicial. El seguimiento estima cambios posteriores respecto a esa vista.

En `resumen.calibracion`, revisa `gate_score` y `seguimiento`. Se esperan 900 controles. El primero comprueba el ancla del cuadro 0 y los otros 899 corresponden a los cuadros pares del 2 al 1798. El seguimiento exige el porcentaje configurado de coincidencias de RANSAC (45 % por omisión), excluye las cajas de las jugadoras y conserva el último ajuste válido si falta evidencia. Una cámara fija puede dar una sola homografía distinta. `held` cuenta actualizaciones descartadas, `reasons` explica los motivos y `wall_s` mide el tiempo de seguimiento dentro del bucle.

En esta prueba conservadora, una actualización descartada, una advertencia de alineación o marcas o la falta de evidencia de seguimiento impiden aprobar el control técnico. Esto permite revisar el resultado sin aprobar automáticamente la precisión de las posiciones ni de los IDs.

### Comprobar las marcas antes de lanzar la L4

En MIRA, prioriza esquinas y cruces de líneas del piso. En vista de esquina la secuencia empieza con el fondo visible y ambos extremos de la línea de ataque cercana. Si una referencia queda fuera del cuadro, selecciona otra visible. Los rombos ámbar estiman centros en perspectiva a partir de al menos cuatro cruces y los dos extremos marcados. Solo los clics explícitos entran en el JSON. Si hay una diferencia mayor de 12 px, revisa el punto y la distribución de las marcas antes de exportar.

En exportaciones nuevas con vista lateral o media cancha con red a izquierda o derecha, el eje transversal y el orden de las esquinas respetan la orientación de la imagen. Se mantiene la posición de la red. Los JSON anteriores conservan sus coordenadas. Si una vista lateral se marcó invirtiendo esquinas para evitar la advertencia de espejo, vuelve a comprobarla antes de comparar posiciones entre versiones.

Con NumPy, SciPy y OpenCV puedes comprobar el mismo punto de partida del intervalo de prueba sin GPU ni llamadas de OCR. Para el video original a 60 fps, el segundo 60 corresponde al cuadro 3600. Si ya tienes el recorte de 30 s, usa el cuadro 0.

```bash
python3 src/cal_diagnose.py smoke_20261010_cal.json --video smoke_20261010_clara.mp4 --frame-index 3600
```

El diagnóstico separa el archivo original del reajuste que usa CLARA. El reajuste de puntos requiere reducir el RMS en cancha sin aumentar el RMS de imagen, tanto en modo fijo como dinámico. Sin video también puedes contrastar cada clic con las demás marcas. Una discrepancia grande orienta la revisión visual. Puede deberse a la perspectiva, la lente o varias marcas. El diagnóstico deja intacto el archivo.

Con `--track-court` y marcas reales, CLARA prueba el ajuste conjunto una vez en el cuadro inicial. El campo `gate_score.points_lines` incluye las predicciones `leave_one_out`, la marca sugerida en `review` cuando hay evidencia y la decisión. Se ajustan clics y segmentos de al menos tres lados. Los segmentos interiores quedan fuera del ajuste. `held_rms_px` compara la base y el candidato sobre esos mismos segmentos en píxeles.

Solo `accepted` sustituye la matriz en memoria. Requiere bajar el error de control al menos 0.25 px sin empeorar una línea individual más de 0.25 px, conservar la alineación interior y exterior, limitar el aumento del RMS de marcas a 0.5 px y el movimiento de los extremos a 12 px. Se mantienen los controles geométricos y las alertas anteriores. Una mejora parcial con `review_required` o `no_validated_gain` conserva el reajuste de partida. La validación de identidades y la revisión visual siguen aparte.

### Repetir el ensayo con seis intersecciones

En la toma de esquina del smoke, la opción `--cal-seis` recibe la huella del JSON original de ocho marcas. Requiere `--track-court` y Node en Cloud Shell. Conserva las dos esquinas cercanas y los cuatro cruces de las líneas de ataque con las bandas. Descarta los dos centros solo en la copia del ensayo. Mantiene los filtros de personas, la escala y la posición de la red.

```bash
original=5396baaf10ce98c481d886ed7100e04ff04c9d0eaeb8317ba26d8d7c67781ca6
opciones=(--vcpus 32 --track-court --cal-seis "$original")
bash scripts/gcp/run_etapa3_l4.sh --comprobar "${opciones[@]}"
```

La comprobación vuelve a calcular la matriz con MIRA desde el commit activo, sin subir archivos ni crear recursos. Si la huella del original cambió, revisa la calibración que hay en el bucket. Un error bajo en los seis clics por sí solo no demuestra que la proyección sea correcta en el fondo lejano.

Para iniciar la prueba de pago en la misma sesión, tras revisar las marcas y la salida anterior, usa

```bash
ZONE=us-west1-b bash scripts/gcp/run_etapa3_l4.sh --ejecutar "${opciones[@]}"
```

Solo `--ejecutar` publica `modelos/smoke_20261010_cal_6_<sha256>.json` sin sobrescribir objetos. Comprueba su huella antes del build y otra vez en la VM. Para volver al ensayo anterior, omite `--cal-seis` y su huella.

### Consultar el resultado

Al terminar, consulta el valor `vcpus_visibles` que observó el proceso, `gpu_count` y los FPS del bucle y del proceso completo.

```bash
bash scripts/gcp/run_etapa3_l4.sh --resultado
```

## Modelo de apariencia

Con `--vit`, CLARA y LUCIA usan [NVIDIA C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M/tree/c0457f5dc26ca145f954cd4fc5bb6114e5705ad8). El modelo se carga dentro del proceso. En la primera ejecución se descarga la arquitectura publicada por NVIDIA y el archivo de pesos Safetensors de aproximadamente 1.72 GB. Hugging Face recibe la solicitud de descarga. La extracción utiliza los píxeles localmente. La lectura de dorsales sigue usando los recortes enviados a Vertex AI.

La etapa 3 usa `scripts/gcp/Dockerfile.etapa3` sobre la base CUDA existente. Añade `einops` sin reinstalar PyTorch y comprueba las importaciones antes de reservar la VM. En otras imágenes anteriores de CLARA, actualizar las dependencias de la base para usar `--vit`.

El ensayo de etapa 3 solicita este modelo de forma explícita y comprueba su revisión en el informe de ejecución y en la firma. Una carga fallida o un lote inválido interrumpe la ejecución. La alternativa anterior se puede seleccionar fuera del ensayo con `--vit --vit-model google/siglip-base-patch16-224`. Una ejecución sin `--vit` no descarga C-RADIO.

Se emplean lotes de hasta 32 recortes de 256 por 144 píxeles, RGB en el intervalo [0, 1], sin recorte central, extraídos en el post-bucle tras `crossings.partition` para mantener el bucle principal libre de contención en GPU. El descriptor global tiene 2,304 componentes. La L4 usa precisión mixta BF16 si está disponible. El informe separa `apariencia` de `estadisticas_apariencia` y añade `desglose_post_s` con los segundos de cada sub-fase del post-bucle. La lectura de dorsales en Vertex AI usa `16` workers por omisión (configurable con `ID_MAX_WORKERS` entre 4 y 16) bajo el control de cuota `QuotaGate`. Comparar sobre el mismo clip la cobertura, los cambios de ID y las fusiones erróneas. Los umbrales de similitud anteriores siguen sujetos a revisión.

Para comprobar los pesos sin video ni Vertex AI, usar un entorno de pruebas con las dependencias del proyecto. La suite normal no descarga el modelo. La siguiente prueba opcional procesa imágenes sintéticas en CPU y verifica también la agregación por trayectoria.

```bash
CLARA_RADIO_SMOKE=1 python3 -m unittest discover -s tests -p test_cradio.py
```

## Comprobar el corte de T23 y las asociaciones visuales

Desde la raíz del repositorio en Cloud Shell, este comando lee solo `benchmark.json` y `con_ocr/scouting_data.json`. No arranca una VM, descarga video ni solicita otra lectura OCR.

```bash
python3 scripts/gcp/check_t23.py --run clara-ids-20261231-031705-b5e51c
```

También se puede indicar `--carpeta RUTA` con la misma estructura local. Sin argumentos se usa la última ejecución de etapa 3. La prueba comprueba la huella del JSON, el clip de 60 a 90 s y las coordenadas de cuatro observaciones de referencia. Localiza el cruce aunque cambien los IDs. El último cuadro observado antes del hueco es el 557 y el primero posterior es el 584. No se rellena el intervalo.

- El código 0 exige un corte guardado que coincida con la referencia y mantenga separadas las jugadoras. Se admiten los dorsales pendientes con lecturas en las anclas o una confirmación independiente tras el corte con dos cuadros legibles propios. El código 1 indica que la salida guardada no coincide. El 2 señala un problema con los datos o la referencia. En la ejecución anterior `clara-ids-20261231-014505-85202f`, el corte recalculado sobre el hueco se informa aparte y no cuenta como un acierto guardado.
- Con `--solo-asociaciones` se omite la prueba de T23 y se conserva la verificación del clip y de las huellas. El código 0 en este modo solo indica que se pudo calcular el diagnóstico. `total_pares` y `motivos` resumen las comparaciones del registro reconstruido en memoria. El informe en Cloud Storage permanece intacto.
- `provisionales` resume por tramo lo que ocurre al compararlo con cada tramo confirmado. Se registra el primer filtro que impide la propuesta o se marca `propuesta`. `revision` ordena los tramos dudosos por observaciones e incluye el recuento de lecturas legibles por dorsal.
- `solapes` distingue los intervalos con cuadros comunes de los que se solapan por un hueco interno. `sin_simultaneidad` muestra para inspección los tramos confirmados del mismo lado, equipo y ámbito que no coinciden en ningún cuadro observado de esa identidad. El par de cuadros se presenta en orden provisional y confirmado. Se informa la distancia en metros y el coseno de los vectores guardados, incluso para huecos largos. Estos datos no participan en las decisiones de identidad.
- Una propuesta exige continuidad de movimiento en ambos sentidos, el mismo lado, equipo y ámbito, y similitud coseno de al menos 0.95. Se descartan rivales, cadenas y coincidencias incompatibles con otros tramos de la misma jugadora. Una propuesta nunca transfiere un dorsal, un ID confirmado ni un toque.

### Cómo comprobar una posible asociación

CLARA estima la velocidad en cada eje con la mediana de las velocidades entre el cuadro del extremo y cada cuadro vecino. Conserva la posición observada en el extremo. Usa entre cinco y nueve observaciones consecutivas del mismo fragmento a cada lado según la duración del hueco. La separación observada debe caber en 0.15 m más 6 m/s por el tiempo transcurrido. El error de ajuste y las proyecciones en ambos sentidos tienen un límite de 0.35 m. Cada transición admite hasta 0.25 s, equivalentes a 15 cuadros a 60 FPS.

Un tramo provisional puede caber entero dentro de una ausencia de una trayectoria confirmada. Se comprueban dos transiciones por separado. La entrada va desde la última observación anterior al hueco hasta el comienzo del provisional. La salida va desde el fin del provisional hasta la reaparición de la confirmada. Si falta evidencia en algún extremo o hay otra candidata viable, se descarta la asociación. La propuesta guarda ambos pares de cuadros y conserva las muestras y los IDs originales.

Para repetir la evaluación sin inferencia, usar `--solo-asociaciones`. En `sin_simultaneidad[].movimiento`, cada transición contiene sus cuadros y el motivo de rechazo. Si se llegó a calcular la proyección, también se informan los errores de ida, vuelta y ajuste en metros. Un rechazo nulo solo acredita esa transición. Los demás filtros siguen activos.

```bash
python3 scripts/gcp/check_t23.py --solo-asociaciones --run clara-ids-20261231-031705-b5e51c |
  jq -c '.propuestas_con_vectores_guardados, (.provisionales[] | select(.id == 21 or .id == 68) | {id, pares, sin_simultaneidad})'
```

Tras separar una trayectoria mixta, cada tramo recuperable usa tres observaciones contiguas propias. Se reutiliza el vector del cuadro exacto si está disponible. Se excluyen los cruces pendientes y los recortes con solapamiento fuerte. `recuperacion_visual` informa de los cuadros usados antes de la fusión por dorsal, los recortes reutilizados y los nuevos. `desglose_post_s.appearance_recovery_s` incluye la lectura y la inferencia de recuperación. Es el mismo tiempo que `recuperacion_visual.wall_s` y se cuenta una sola vez.

## Qué significa el resultado

- `passed_technical` exige el objetivo de 24 FPS en el bucle, una salida íntegra, vectores de apariencia y el perfil de OCR sin errores ni limitación de solicitudes. El informe indica por separado el mínimo de 21 FPS, los FPS tras el postprocesado y los del proceso completo.
- `cobertura_tramos` y `cobertura_observaciones` son fracciones entre 0 y 1. La segunda pondera cada combinación observada de trayectoria y cuadro. Ambas incluyen en el denominador las identidades provisionales, dudosas o sin resolver. Las jugadoras que el detector omitió requieren inspección visual. El histograma de ocupación incluye cuadros vacíos.
- La regla inicial es conservadora. Una medición técnicamente válida con cobertura completa queda en `pendiente_revision` y devuelve código 0 para permitir continuar con la revisión. Si falla la medición o falta cobertura, queda rechazada y devuelve un código distinto de cero. En ambos casos el archivo original conserva `passed=false`.
- Solo en el informe revisado puede aparecer `passed=true`. Requiere también una muestra completa sin errores, omisiones, detecciones sobrantes, dorsales desconocidos ni cambios o fusiones de ID incorrectos. La aprobación se limita a las observaciones revisadas. Un denominador de cero en regresos significa que ese caso sigue sin evaluarse.

## Revisión independiente en Cloud Shell

Después de una ejecución con esta versión, desde la raíz del repositorio, descarga los dos JSON de la misma corrida. El primer bloque solo lee los resultados guardados.

```bash
(
  set -eu
  vm=$(cat "$HOME/.clara_etapa3.ultima")
  proyecto=${PROJECT_ID:-$(gcloud config get-value project)}
  base="gs://${BUCKET:-clara-scouting-$proyecto}/benchmarks/$vm"
  dir="$HOME/revision-$vm"
  mkdir "$dir"
  mkdir "$dir/con_ocr"
  gcloud storage cp "$base/benchmark.json" "$dir/benchmark.json"
  gcloud storage cp "$base/con_ocr/scouting_data.json" "$dir/con_ocr/scouting_data.json"
  python3 scripts/gcp/validate_players.py "$dir" --plantilla "$dir/referencia.json"
)
```

La plantilla incluye un cuadro por segundo y los extremos de cada trayectoria. Se pueden añadir cuadros de cruces, ausencias y regresos. El campo `cuadro_video` indica el cuadro en el video preprocesado y `posicion_m` permite ubicar la trayectoria en la cancha. La plantilla deja los dorsales y lados en blanco para que se revisen de forma independiente. Para cada cuadro, incluso si está vacío, completar lo siguiente.

1. Registrar cada jugadora visible una sola vez con `lado` A o B, `dorsal` entero del 1 al 99 y `track_id` de la caja. Dejar `dorsal` en `null` si la identificación es incierta.
2. Añadir una entrada con `track_id` en `null` para cada jugadora omitida. Quitar la entrada si la caja era una detección falsa. El validador cuenta las cajas retiradas como sobrantes.
3. Marcar `revisado` en `true` después de verificar el cuadro. Conservar la huella de la corrida. Mantener el archivo de revisión fuera del repositorio.

```bash
dir="$HOME/revision-$(cat "$HOME/.clara_etapa3.ultima")"
python3 scripts/gcp/validate_players.py "$dir" --referencia "$dir/referencia.json"
```

El validador funciona sin GPU, OpenCV ni llamadas al OCR. Crea `benchmark.validated.json` sin sobrescribir archivos. Si se requiere una segunda revisión, conservar el informe anterior con otro nombre. El código de salida es 0 al aprobar, 1 al rechazar y 2 si la entrada es inválida. Una referencia solo sirve para el archivo de trayectorias con el que se creó.

La precisión es la fracción de coincidencias exactas de lado y dorsal entre las asignaciones confirmadas con etiqueta conocida. Las omisiones, abstenciones y etiquetas desconocidas se muestran aparte. Un cambio de ID compara observaciones confirmadas consecutivas de una misma jugadora. Una fusión incorrecta ocurre si el mismo ID se atribuye a varias jugadoras. Un regreso entre tramos es correcto si conserva el ID y ambos extremos coinciden con la revisión.

## Estadísticas de contacto

Con registro de jugadoras, `touches_by_player` usa los IDs confirmados del video y `touches_by_track` conserva el desglose físico. Se exige un veredicto espacial `real`, balón observado y muestra de la trayectoria en ese cuadro. Sin evidencia suficiente el evento se conserva sin crédito individual. Al desactivar la comprobación espacial o si faltan los datos necesarios para hacerla, los contactos quedan sin atribución individual. Si la única duda era la identidad, una revisión posterior permite recuperar el toque al confirmar la jugadora y verificar de nuevo la evidencia. Los archivos antiguos sin registro mantienen el conteo por trayectoria. Los datos de movimiento del informe táctico siguen separados por trayectoria.
