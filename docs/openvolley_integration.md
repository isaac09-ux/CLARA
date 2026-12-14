# Data Volley / OpenVolley: integración con CLARA

Investigación: 2026-10-18. Código local revisado: `2bf015c`.
Estado: investigación y diseño; no hay un exportador `.dvw` implementado ni
compatibilidad validada con las aplicaciones externas.

Actualización de la misma sesión: hay un [prototipo de revisión de zonas para
el coach en MIRA](coach_zones.md), con seis/nueve zonas, video y correcciones.
Es un primer paso de revisión; la exportación `.dvw` sigue pendiente.

CLARA puede aportar eventos propuestos desde video a un flujo de scouting
compatible con OpenVolley. El trabajo principal es completar y revisar la
semántica de los eventos: contacto, identidad, acción y evaluación son datos
distintos. La propuesta es construir una tabla de eventos revisables antes del
serializador `.dvw`.

## Qué hace cada herramienta

| Herramienta | Función documentada | Utilidad para CLARA |
|---|---|---|
| Data Volley | Captura por códigos, análisis táctico y estadístico, sincronización con video | Referencia del vocabulario y del flujo de scouting |
| ovscout2 | Aplicación R/Shiny abierta: captura por clics o teclado; datos compatibles con `.dvw` | Referencia para revisión de acciones y posible intercambio de archivos |
| datavolley | Lectura y análisis de archivos de scouting en R | Lector externo para verificar una futura exportación |
| pydatavolley | Lectura de `.dvw` a tablas en Python | Comparación con anotaciones existentes e integración con nuestro entorno |
| ovva | Visualización conjunta de video y archivo de scouting | Consumidor potencial de nuestros eventos revisados |

Fuentes primarias: [Data Volley][dv], [ovscout2][ovs],
[datavolley][dvr], [pydatavolley][pydv], [ovva][ovva].

En la captura por clics, ovscout2 calibra las esquinas de la cancha, registra
contactos al pulsar sobre el video y ofrece información precargada. En la
captura por teclado se introducen códigos. Esto ofrece una referencia para
asistencia al analista; su documentación no presenta ese flujo como un detector
automático completo de contactos y acciones. Véanse su [README][ovs] y
[manual][ovsmanual].

## Qué representa un `.dvw`

Es un archivo de texto con secciones de metadatos, equipos, plantillas, sets,
video y registros de scouting separados por `;`. El [ejemplo público de
OpenVolley][example] y su [escritor en R][writer] permiten inspeccionar la
estructura real. Entre las secciones están `[3MATCH]`, `[3TEAMS]`,
`[3PLAYERS-H]`, `[3PLAYERS-V]`, `[3VIDEO]` y `[3SCOUT]`.

El código normalizado identifica equipo (`*` local, `a` visitante), dorsal,
habilidad, tipo de balón y evaluación. Por ejemplo, `*07AH#` describe a la
número 7 local, ataque sobre balón alto, punto. Es un ejemplo de código de
acción, no una fila completa ni un archivo importable.

| Clase de CLARA | Habilidad Data Volley |
|---|---|
| `serve` | `S` |
| `reception` | `R` |
| `set` | `E` |
| `attack` | `A` |
| `block` | `B` |
| `dig` | `D` |
| `freeball` confirmada | `F` |

Las evaluaciones `=`, `/`, `-`, `!`, `+`, `#` dependen de la habilidad: `#`
puede significar punto en ataque o recepción perfecta. La confianza de un
detector no es esa evaluación. El tipo de balón también depende de la acción.
Referencia: [manual de Data Volley Media][manual], apartados 3.1 y 3.1.1
(páginas impresas 26–33). No se ha comprobado cada variante de Data Volley 4.

Un lector puede tolerar datos incompletos; eso no convierte un borrador en
scouting estadístico completo. El perfil de exportación propuesto más abajo
es una decisión de calidad de CLARA, no una afirmación de que todos los
lectores rechacen físicamente cada campo vacío.

## Qué hay hoy en el código local

| Dato de destino | Fuente local | Tratamiento necesario |
|---|---|---|
| Tiempo de video | `touches[].frame`, `fps`, `video` | Usar FPS real; declarar offset si se refiere al video original de un recorte |
| Jugadora | `touches[].track_id` → `tracks[].id` → `identity.number` | Resolver identidad; un track no es un dorsal |
| Equipo | `tracks[].team` y `side` | Mapear A/B o lado geométrico a equipos reales por segmento; considerar cambios de campo |
| Acción | `touches[].label`, `label_source` | Conservar procedencia y revisión; no asumir que toda etiqueta está confirmada |
| Acción sugerida por juez | `vjudge_action`, `vjudge_action_reliability` | Mantener aproximada; no promoverla automáticamente a `label` |
| Rally de contactos | `touch_rallies[]`, `touches[].rally_id` | Agrupación temporal; no equivale por sí sola a punto oficial |
| Otros intervalos | `rallies[]`, `play_segments[]`, `rally_intervals.py` | Esquemas distintos; conciliar por tiempo, no intercambiar IDs |
| Coordenadas | `court_x/y`, `court_size_m`, calibración | Identificar origen, orientación y qué objeto se proyectó |
| Evaluación estadística | No se encontró en los contactos de la muestra | Añadir desde anotación o inferencia validada |
| Set, marcador, rotación, ganador del punto | No se encontraron como campos de partido en la muestra | Aportar metadatos/contexto revisado; no derivarlos solo de pausas |

Referencias locales:

- [`touch_machine.py`](../src/touch_machine.py): atribución, agrupación,
  `label_touches_geometricos`, escritura de `touches` y `touch_rallies`.
- [`event_labels.py`](../src/event_labels.py): etiquetas débiles por secuencia
  y geometría; exporta para entrenamiento, no para Data Volley.
- [`touch_video_fusion.py`](../src/touch_video_fusion.py): acciones aproximadas,
  recuperación con `track_id=None`; puede omitir `rally_id` entre intervalos.
- [`clara.py`](../src/clara.py): `tracks[].identity`, equipo y coordenadas.
- [`jersey_id.py`](../src/jersey_id.py): identidad OCR y plantilla detectada.

Advertencias concretas para el adaptador:

- El valor por defecto `freeball` de `event_labels.py` también cubre contactos
  sin clasificar. Exportarlo siempre como `F` inventaría una acción específica.
- Las etiquetas de posición/secuencia son hipótesis. Ni el primer contacto
  observado tiene que ser el saque ni el segundo tiene que ser una recepción.
- `touch_machine` conserva `rallies` y escribe su agrupación en
  **`touch_rallies`**. Usar `rallies` como alias rompería la interpretación.
- Identificar a una jugadora requiere `(equipo, dorsal)`: ambos equipos pueden
  tener una número 7. La plantilla detectada agregada por número no basta.
- Un contacto recuperado puede carecer de jugadora, coordenadas o secuencia;
  conservarlo como pendiente permite revisarlo sin completar datos ficticios.

## Comprobación de salidas existentes

Muestra de conveniencia: tres JSON ya presentes en `out/`, leídos sin
reprocesar ni modificar videos. Los archivos tenían fecha de modificación
2026-07-26. No son una selección representativa de todo CLARA.

| Carpeta bajo `out/` | Contactos | Con track | Con dorsal¹ | Con etiqueta | Dorsal + etiqueta | Con evaluación² |
|---|---:|---:|---:|---:|---:|---:|
| `scout_20260722_tb_ra` | 166 | 35 | 16 | 5 | 1 | 0 |
| `scout_20260722_tb_s1e` | 32 | 3 | 0 | 1 | 0 | 0 |
| `scout_20260722_tb_s1f` | 505 | 107 | 34 | 13 | 1 | 0 |
| Total | 703 | 145 | 50 | 19 | 2 | 0 |

¹ Unión por `track_id` con `tracks[].id`; `identity.number` no nulo.
² Presencia no nula de `evaluation` o `evaluation_code` en el contacto.

Los 19 contactos etiquetados tienen `label_source=heuristic_pos`: 17 saques y
2 recepciones. Los tres archivos declaran 30 FPS y cancha completa de 9×18 m.
Sus run IDs, respectivamente: `cbcd654e0fb6892a`, `ef80cb05381d5297`,
`bc1720609f1c12b8`.

Son conteos de disponibilidad de campos. No se contrastaron con verdad de
terreno: no miden recall, precisión, corrección del dorsal ni validez de los
rallies. Ninguno reúne actualmente la evaluación exigida por el perfil de
exportación revisada que proponemos.

## Coordenadas y zonas: conversión explícita

### Cómo obtiene cada sistema la zona

En el flujo documentado de Data Volley, la persona que hace scouting indica
las zonas de origen/destino mediante números o dibuja la dirección en el
diagrama de cancha. Esa descripción no implica detección automática de las
líneas o del punto de contacto en el video. Véase [Directions analysis][dv].

CLARA obtiene primero una calibración de la cancha, manual, asistida o
automática según la configuración. La homografía lleva puntos de imagen a
coordenadas del piso. Para cada persona, `clara.py` usa el centro inferior
de la caja de detección como aproximación de su apoyo en el suelo; después
`zone_for_court_pos` clasifica la posición por lado, columna y distancia a
la red. Para una cancha estándar, son tres columnas de 3 m, una franja
delantera de 3 m y una trasera de 6 m por equipo. La numeración se invierte
en el otro lado de la red para respetar su orientación.

Así, las zonas actuales describen ocupación espacial de jugadoras; la zona
dominante y el perfil porcentual se calculan contando sus muestras. No indican
por sí solos la posición de rotación, la zona de ataque al tocar ni el destino
del balón. Además de convertir la cuadrícula, una integración debe elegir qué
objeto, instante y significado espacial corresponde a cada acción de scouting.

Fuentes locales: `src/clara.py:315` (clasificación), `src/clara.py:1604`
(punto inferior de la caja), `src/clara.py:2124` (perfil de ocupación), y
`src/setup_calibration.py:17` (calibración manual). Una calibración desplazada,
una caja incorrecta o una jugadora en salto pueden desplazar la zona estimada.

OpenVolley representa la cancha completa en coordenadas de dibujo de
`(0.5, 0.5)` a `(3.5, 6.5)`, con red en `y=3.5`, y documenta zonas de
scouting **1–9**, incluyendo subzonas. No basta copiar nuestras zonas 1–6.
Fuentes: [`ggcourt`][court] y [`dv_xy`][zones].

Solo para una calibración de cancha completa, con `x` de 0 a 9 m de izquierda
a derecha y `y` de 0 a 18 m del fondo inferior al superior, la transformación
a esas coordenadas de dibujo es:

```text
x_openvolley = 0.5 + x_m / 3
y_openvolley = 0.5 + y_m / 3
```

Esto no codifica por sí solo los índices de coordenadas del `.dvw`. Tampoco
resuelve el lado del equipo, la media cancha, ejes invertidos ni el cambio de
campo. Se deben probar esquinas, red y zonas de ambos lados antes de serializar.

Además, los `court_x/y` de un balón aéreo son una proyección sobre el piso;
no representan necesariamente el punto de contacto real o el destino del
ataque. No deben convertirse automáticamente en origen/destino estadístico.

## Ruta de implementación propuesta

1. **Tabla de eventos para revisión (JSON/CSV).** Una fila por contacto con
   `event_id`, run de origen, frame, tiempo, track, equipo/dorsal propuestos,
   acción y fuente, evaluación pendiente, rally y motivos de revisión.
   Mantener desconocidos como nulos y separar hipótesis de valores revisados.
   El ID debe distinguir contactos del mismo frame y quedar ligado al run;
   las correcciones referencian ese ID, sin alterar el JSON de percepción.
2. **Piloto anotado.** Revisar un set corto con plantilla, equipos y marcador
   conocidos; corregir contactos omitidos/sobrantes y agregar evaluaciones.
   Registrar si el video comienza a mitad de un rally o set. Mantener todos
   los intentos observados, también los ataques que continúan en juego.
3. **Exportación `.dvw` de alcance declarado.** Generar un borrador completo
   del piloto revisado: metadatos, plantillas, video, acciones y contexto.
   Para el perfil revisado, exigir equipo, dorsal, acción y evaluación;
   conservar pendientes fuera de ese perfil con un informe de cobertura.
   No rellenar `+`, una rotación o un ganador para lograr que el archivo abra.
4. **Validación externa.** Leer el archivo con `datavolley::dv_read` y revisar
   sus mensajes; contrastar acciones, equipos, tiempos, zonas y marcadores
   contra la tabla revisada. Probar apertura y navegación en ovscout2/ovva.
   La compatibilidad con Data Volley comercial requiere una prueba propia.

Como apoyo, `pydatavolley` permite inspeccionar `.dvw` existentes desde Python.
Para escribir, no asumir que basta modificar columnas y llamar a `dv_write`:
su [documentación][writehelp] sigue calificándolo de experimental y advierte
sobre actualización de códigos. El [código actual][writer] contiene lógica de
regeneración; esa diferencia debe verificarse contra una versión fijada y un
archivo de prueba antes de elegirlo como dependencia.

La prueba de aceptación del piloto debe demostrar conservación de los campos
revisados, sincronización con el video correcto y reporte explícito de datos
pendientes. Que un lector abra el archivo es solo una parte de la prueba.

## Alcance de esta investigación

Se revisaron documentación y código fuente públicos, el código de CLARA y los
tres archivos indicados. No se instalaron herramientas externas, no se subieron
partidos, no se ejecutó un lector R/Python externo ni se modificó el pipeline.
El entregable es este diseño, no un exportador listo para producción.

[dv]: https://www.dataproject.com/Products/EN/en/Pallavolo/DataVolley
[ovs]: https://github.com/openvolley/ovscout2
[ovsmanual]: https://ovscout2.openvolley.org/articles/ovscout2-user-manual.html
[dvr]: https://github.com/openvolley/datavolley
[pydv]: https://github.com/openvolley/pydatavolley
[ovva]: https://github.com/openvolley/ovva
[manual]: https://dataprojectwebsoftware.blob.core.windows.net/software/dvw4media/DataVolleyMedia_handbook.pdf
[example]: https://raw.githubusercontent.com/openvolley/datavolley/master/inst/extdata/example_data.dvw
[writer]: https://raw.githubusercontent.com/openvolley/datavolley/master/R/write.R
[writehelp]: https://datavolley.openvolley.org/reference/dv_write.html
[court]: https://datavolley.openvolley.org/reference/ggcourt.html
[zones]: https://datavolley.openvolley.org/reference/dv_xy.html
