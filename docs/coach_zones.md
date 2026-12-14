# Zonas para el coach: prueba en MIRA

Prototipo local, 2026-10-18. Combina ubicación automática con revisión del coach.
La pantalla está en **MIRA → Revisar zonas**, o directamente en `/zonas`.

## Uso

1. Pulsa **Ver jugada** para reproducir alrededor del contacto candidato.
2. Si la propuesta coincide con la ubicación de la jugadora, pulsa
   **Confirmar y seguir**. Para corregirla, toca otro cuadro y confirma.
3. **Después** conserva el momento pendiente. **No hubo contacto** registra
   tu observación aparte del detector.
4. **Guardar revisión** descarga tus decisiones. **Recuperar revisión**
   permite abrirlas después, incluso desde otro navegador.

El progreso se guarda también en el navegador cuando su almacenamiento está
disponible. La pestaña conserva el video y las selecciones al cambiar entre
herramientas de MIRA, y pausa la reproducción cuando se oculta.

## Qué se está revisando

La ubicación de la **jugadora al contacto candidato**. La propuesta usa el
track atribuido y una muestra de posición a no más de 0.2 segundos del
contacto. No usa la proyección del balón aéreo para inventar la ubicación de
una jugadora desconocida. Sin muestra válida queda pendiente.

Se calculan simultáneamente las seis zonas existentes y las nueve zonas de
scouting. Por ejemplo, una selección `A8` conserva su lectura habitual `A6`.
Los prefijos A/B son mitades geométricas de la cancha; no identifican por sí
solos al club o al equipo rival. La numeración respeta la orientación actual
de CLARA, incluyendo media cancha con red en cualquiera de sus dos extremos.

Una confirmación de zona no confirma automáticamente dorsal, clase de acción,
evaluación estadística o ganador del punto. El conteo de ocupación por track
incluido en el modelo cuenta muestras; no se presenta como mapa de ataques.

## Preparar una revisión

Desde la raíz de CLARA, con las dependencias de MIRA ya instaladas:

```powershell
.\.venv\Scripts\python.exe src/coach_zones.py out/partido/scouting_data_enriched.json --out mira/public/clara/coach-zones.html
cd mira
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Abre `http://127.0.0.1:3000/zonas` y selecciona el mismo clip usado para
analizar ese scouting. Si el video ya se sirve desde MIRA, se puede pasar
`--video-url /clara/partido.mp4`. `--video` sirve para una revisión HTML abierta
directamente desde disco; un navegador puede bloquear URLs `file:` desde HTTP.

La opción **Prueba anterior** usa los primeros 45 segundos de
`out/cosecha_h_segB/annotated.mp4`, transcodificados a H.264, y los contactos
de su propio `scouting_data_enriched.json`. El video anotado conserva los
frames y FPS del original; el recorte empieza en cero, sin cambio de tiempos.
`--preview-seconds 45` limita los momentos de la muestra y la pantalla indica
que es una prueba. Los archivos generados en `mira/public/clara/` son locales
y ya están excluidos de Git.

## Copa seleccionada y punto actual

El coach corrigió el enlace: el video correcto es
[20261010_174417.mp4 en Drive](https://drive.google.com/file/d/1lck3Pp3A0boz6MCnbAXDmG6ZHvrR_HkE/view).
La descarga del enlace anterior se detuvo y sus parciales se retiraron.
El original de esta copa pesa unos 15.23 GB. Para la prueba se recuperó la
versión 1080p ofrecida por Drive: H.264, 1920×1080, 29.97 FPS,
991,920,738 bytes y 2305.11 segundos (38:25).

La copia está en `data/videos/20261010_174417_1080p.mp4`. MIRA sirve un enlace
físico al mismo archivo desde `/clara/copa-20261010.mp4`, evitando duplicarlo.
`public/clara/coach-sources.json` selecciona esta copa por defecto y permite
volver a la prueba anterior. No se reutilizan sus contactos o estadísticas.

Después de la limpieza del usuario se comprobó que video y servidor seguían
disponibles. Se inspeccionaron momentos a 0, 60, 300, 900, 1800 y 2200 s;
la cámara cambia de encuadre. El piloto se limita a **05:00–05:30**, con una
calibración de su primer frame y seguimiento de cámara dentro del fragmento.

Dos intentos automáticos no dieron una calibración publicable:

- `court_best.pt` no produjo una cancha utilizable en cinco frames del piloto.
- SAM3 produjo una región con alineación interior 0.537 y de borde 0.46, pero
  al inspeccionar el overlay el cuadrilátero cubría una sección equivocada del
  piso. Se rechazó para calcular zonas. Evidencia en
  `out/copa_20261010/sam_cal/`.

### Ajuste del coach, ya preparado en MIRA

1. Abrir `http://127.0.0.1:3000/?calibrar=copa-20261010`. La imagen del
   minuto 05:00 ya se carga a 1920×1080, con la vista lateral seleccionada.
2. Elegir referencias conocidas en el mapa y marcar sus posiciones en la
   foto: mínimo cuatro; pueden ser esquinas o cruces internos de líneas.
   Comprobar que las líneas proyectadas coincidan con las de la cancha.
3. Pulsar **Guardar en CLARA** y volver a **Revisar zonas**.

La sesión local en `mira/.clara-session.json` está excluida de Git. Los
endpoints existentes de sesión y guardado la leen cuando no hay una sesión
por variables de entorno; estas últimas mantienen precedencia. El destino
del archivo local se limita a `out/` de CLARA. Se conserva la orientación
`lateral`, que antes el endpoint de sesión convertía a `far`.

El endpoint de guardado inicia `scripts/coach_copa_pilot.py --once` después de
guardar `out/copa_20261010/cal_coach.json`. La preparación no depende de dejar
un proceso esperando abierto. Al guardar:

- Ejecuta CLARA con seguimiento de cámara sobre los 30 segundos del piloto.
- Ejecuta `touch_machine` y genera una revisión de seis/nueve zonas.
- Coloca los contactos en el video completo con un desplazamiento de 300 s.
- Publica la revisión de esa misma copa y actualiza el selector de MIRA.

La calibración usada por cada ejecución se congela con su huella SHA-256.
Si se guarda otro ajuste durante el análisis, MIRA lo encola para ejecutarlo
después del actual, evitando dos inferencias simultáneas.

MIRA consulta los cambios cada cinco segundos, conservando el partido elegido.
Cada calibración publicada cambia la versión de la revisión para recargarla
cuando termina un nuevo ajuste, incluso si el nombre del HTML es el mismo.
Las revisiones guardadas incluyen el desplazamiento de tiempo y no se aceptan
si corresponden a otro inicio de fragmento. El estado del trabajo está en
`out/copa_20261010/coach_job.json`; ante un error se conserva el diagnóstico y
se espera un ajuste nuevo. Aún no se ha ejecutado la inferencia del piloto:
falta recibir una calibración del coach.

## Guardado y alcance

Las decisiones descargadas incluyen huella SHA-256 del JSON original, ID de
evento, estado y zonas de seis/nueve. Contactos del mismo frame tienen IDs
distintos. Se rechazan revisiones de otro archivo, IDs desconocidos, zonas
inválidas y confirmaciones que no coinciden con la propuesta original.

El scouting de entrada y sus contactos no se modifican. Estas revisiones aún
no se ingieren en LUCÍA ni se exportan a `.dvw`: esa conexión queda para una
etapa posterior al feedback del coach.

## Comprobaciones realizadas

- 22 pruebas Python: nueve zonas en ambos lados, equivalencia de las seis
  zonas con la función actual de CLARA (incluidas fronteras), media cancha,
  posiciones fuera de cancha, muestras lejanas, procedencia, desplazamiento
  temporal y HTML seguro.
- Prueba de la interfaz con jsdom: corregir zona, conservar seis/nueve,
  dejar pendiente, marcar ausencia de contacto, restaurar y quitar revisión.
- 17 pruebas de MIRA: navegación, preservación del iframe, selección de
  partido, video sin anotaciones ajenas, actualización y recarga de propuestas,
  sesión y arranque del piloto únicamente tras guardar la calibración.
- Arranque real del motor local en modo `--once`, sin calibración: termina
  con estado `awaiting_calibration`, sin ejecutar una inferencia ficticia.
- HTTP real de MIRA: pantalla y HTML con respuesta 200; video con respuesta
  206 a solicitudes por rango. Video de muestra verificado: H.264, 30 FPS, 45 s.

- Edge real en modo headless: reproducción y salto al minuto 01:00 de la copa;
  resolución y duración correctas; selección de la copa por defecto.
- Edge real: calibrador precargado con el frame de esta copa; guardado
  deshabilitado antes de cuatro marcas; imagen visible dentro de la pantalla.
  Se corrigió el centrado vertical que desplazaba la imagen bajo el panel.

No se ha recibido todavía la calibración del coach. La revisión de MIRA mostró además
que una prueba antigua del HUD esperaba nombres de esquinas de la vista de
fondo, aunque el calibrador ya arranca en vista lateral; esa expectativa se
actualizó sin cambiar el calibrador.
