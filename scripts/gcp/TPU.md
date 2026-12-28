# Cloud TPU retirada de las corridas de CLARA

En la prueba H17 con v6e-1, pose y copia tardaron unos 14.5 s por lote de ocho cuadros tras el calentamiento. La protección de tiempo detuvo la corrida. Este dato describe la etapa de pose de ese ensayo. No mide los FPS finales de una L4.

Esta rama vuelve a NVIDIA. Los antiguos lanzadores de TPU e híbrido salen antes de reservar máquinas. El código compartido de aceleradores queda disponible para leer y probar configuraciones anteriores. Los resultados históricos y las imágenes almacenadas en GCP se conservan.

- Para la prueba corta de 30 segundos consulta [H17 en una L4](h17/README.md).
- Para el partido usa [launch_match.sh](launch_match.sh) y la imagen NVIDIA correspondiente.
- Para recuperar registros antiguos usa el identificador original con la opción de consulta de H17. Para medir NVIDIA inicia una prueba nueva. Los checkpoints de un ensayo híbrido no se pueden aplicar al seguimiento local.
