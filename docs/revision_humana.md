# Revisar dorsales por tramo

El lanzador de seguimiento usa ByteTrack por defecto y activa `--identify --human-review`. En una ejecución directa de CLARA o LUCIA, agrega ambos argumentos para habilitar la revisión. La variante Deep OC-SORT sigue disponible con el argumento `deepocsort`. Cada corrida tiene su propia carpeta en GCS.

1. Descarga `revision.html` y `scouting_data.json` de la misma carpeta. Conserva el JSON original sin reformatear.
2. Abre el HTML descargado en el navegador. Funciona sin red. Revisa las camisetas y las personas junto a la línea. Los primeros 150 casos tienen hasta seis recortes si se generó el video anotado. Puedes cargar el video de entrada completo, con la misma resolución y duración, incluso con `--no-annotate`. Comprueba el partido y el encuadre. La caja verde solo aparece donde existe una medición. Las corridas normales guardan las coordenadas en el HTML y usan tu video local. Los clips incrustados son opcionales para paquetes preparados aparte.
3. Si la misma jugadora permanece en el tramo, confirma su dorsal. Una alerta heredada de la pista original permite revisar cada parte. Si el OCR leyó varios números en el tramo, la casilla de continuidad requiere tu verificación visual. Para separar jugadoras, busca el primer cuadro de la siguiente y pulsa **Dividir aquí**. Un hueco lleva a la siguiente muestra real. Puedes repetir el corte. Marca cada parte y pulsa **Guardar partes**. **Sin identificar** conserva las posiciones sin dorsal. **No es jugadora** retira las muestras seleccionadas de la copia. Los cortes sugeridos no se aplican solos.
4. Descarga `decisiones.json`. En Cloud Shell, coloca los dos JSON juntos y ejecuta desde CLARA, reemplazando la ruta por la de esos archivos.

```bash
DIR="$HOME/revision"
python3 src/fragment_review.py "$DIR" "$DIR/decisiones.json"
```

El programa usa la biblioteca estándar de Python y genera `scouting_data.reviewed.json` sin cambiar el original. Rechaza otra corrida, dorsales inválidos, dos decisiones para el mismo tramo y dorsales simultáneos del mismo lado. Para una segunda revisión, usa otra carpeta con el original y carga las decisiones anteriores en el HTML. Los casos que dejas pendientes siguen sin atribución.

**Cargar decisiones** acepta exportaciones anteriores con el mismo JSON original. Comprueba los avisos de solapamiento antes de aplicar. El respaldo del navegador depende de su configuración. Descarga el archivo antes de cerrar. El CSV es un resumen de los tramos decididos y no sustituye a `decisiones.json`.

La ruta TPU pasa por el mismo exportador de CLARA. Para habilitar la revisión conserva tus argumentos de ejecución y agrega `--identify --human-review` en los argumentos de LUCIA con el OCR configurado. La exportación de cajas ocurre al final, fuera del bucle de inferencia.

## Interpretar la salida

- `#? | T42` significa dorsal sin confirmar. `~T42` representa una caja visual estimada entre dos mediciones. No genera estadísticas adicionales.
- Los fragmentos sin lectura local se separan antes de unir identidades. Dos variantes del mismo cuadro cuentan una vez. Dos grupos de lecturas incompatibles necesitan una frontera física para proponer el corte. Un tramo junto a la línea solo se excluye de las pistas si el revisor lo confirma.
- El editor permite corregir los casos pendientes y controles individuales. Las identidades confirmadas que reúnen varios fragmentos quedan protegidas contra una edición global. El editor antiguo no guarda cambios sobre estas corridas.
- En la copia revisada, `human_review.changes` conserva la decisión y la propuesta original. `roster_detected` y las pistas reflejan los cambios. Un dorsal humano no genera votos de OCR. Usa el JSON revisado al volver a calcular toques. El video, las zonas agregadas, los indicadores de calidad y los informes ya generados conservan los resultados automáticos.
- Cada parte de un corte conserva sus propias muestras, lecturas y referencias a las imágenes originales. El primer intervalo conserva el ID de origen y los siguientes reciben nuevos ID. Los agregados de pista que necesitan recálculo quedan a nulo. `human_review.reviewed_samples` distingue posiciones verificadas, sin identificar y excluidas. Para evaluar otra corrida relaciona el mismo partido, cuadro y jugadora. Los ID son locales.
- Para comparar rendimiento, revisa `progress.json` y distingue `fps_bucle` de `fps_efectivo`. Compara corridas completas, sin reproducción de checkpoints, con V4c a paso 1 y los mismos parámetros. Objetivo de bucle en L4 de al menos 21 fps, preferentemente 24 o más. Verifica los cruces, las defensas y el balón en video antes de aceptar una mejora.
