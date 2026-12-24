# Revisar dorsales por tramo

El lanzador de seguimiento usa ByteTrack por defecto y activa `--identify --human-review`. En una ejecución directa de CLARA o LUCIA, agrega ambos argumentos para habilitar la revisión. La variante Deep OC-SORT sigue disponible con el argumento `deepocsort`. Cada corrida tiene su propia carpeta en GCS.

1. Descarga `revision.html` y `scouting_data.json` de la misma carpeta. Conserva el JSON original sin reformatear.
2. Abre el HTML descargado en el navegador. Es privado y funciona sin red. Revisa primero los cambios de camiseta y las personas junto a la línea. Los recortes se toman antes de dibujar las cajas, hasta tres por caso para los primeros 150 casos. Con `--no-annotate` o sin recortes, abre el video local completo de esa corrida. La duración es una comprobación parcial. Verifica que coincidan el partido y el tiempo.
3. Confirma el número solo si ves la misma camiseta en todo el tramo. Si hay dos jugadoras sin separación clara elige **Sin identificar**. **No es jugadora** retira el tramo de las pistas, muestras y poses de la copia revisada. Puedes deshacer decisiones o cargar un archivo de decisiones anterior antes de exportar. No compartas el HTML públicamente porque incluye imágenes del partido.
4. Descarga `decisiones.json`. En Cloud Shell, coloca los dos JSON juntos y ejecuta desde CLARA, reemplazando la ruta por la de esos archivos.

```bash
DIR="$HOME/revision"
python3 src/fragment_review.py "$DIR" "$DIR/decisiones.json"
```

El programa usa la biblioteca estándar de Python y genera `scouting_data.reviewed.json` sin cambiar el original. Rechaza otra corrida, dorsales inválidos, dos decisiones para el mismo tramo y dorsales simultáneos del mismo lado. Para una segunda revisión, usa otra carpeta con el original y carga las decisiones anteriores en el HTML. Los casos que dejas pendientes siguen sin atribución.

## Interpretar la salida

- `#? | T42` significa dorsal sin confirmar. `~T42` representa una caja visual estimada entre dos mediciones. No genera estadísticas adicionales.
- Los fragmentos sin lectura local se separan antes de unir identidades. Dos variantes del mismo cuadro cuentan una vez. Dos grupos de lecturas incompatibles necesitan una frontera física para proponer el corte. Un tramo junto a la línea solo se excluye de las pistas si el revisor lo confirma.
- El editor permite corregir los casos pendientes y controles individuales. Las identidades confirmadas que reúnen varios fragmentos quedan protegidas contra una edición global. El editor antiguo no guarda cambios sobre estas corridas.
- En la copia revisada, `human_review.changes` conserva la decisión y la propuesta original. `roster_detected` y las pistas reflejan los cambios. Un dorsal humano no genera votos de OCR. Usa el JSON revisado al volver a calcular toques. El video, las zonas agregadas, los indicadores de calidad y los informes ya generados conservan los resultados automáticos.
- Para comparar rendimiento, revisa `progress.json` y distingue `fps_bucle` de `fps_efectivo`. Compara corridas completas, sin reproducción de checkpoints, con V4c a paso 1 y los mismos parámetros. Objetivo de bucle en L4 de al menos 21 fps, preferentemente 24 o más. Verifica los cruces, las defensas y el balón en video antes de aceptar una mejora.
