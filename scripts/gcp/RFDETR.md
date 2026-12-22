# Prueba A/B de RF-DETR en CLARA

En Cloud Shell, desde una copia limpia del commit a probar, ejecuta `bash scripts/gcp/validate_rfdetr.sh`. El script empaqueta HEAD con Git y envía el código a Cloud Build. Usa el proyecto activo, su repositorio `clara-repo` en `us-central1` y la base `clara:base-cu13`. La etiqueta `rfdetr-<SHA completo>` se publica si pasan Flake8, pytest y la inferencia de prueba con los pesos oficiales a 576 y 888. La comprobación de CPU con una imagen vacía valida interfaces y dimensiones. Mide velocidad y precisión en la L4 con video real.

## Mantener fijo el balón para comparar las poses

Usa la misma imagen experimental para las tres corridas. En `launch_match.sh`, define `IMAGE_TAG=rfdetr-$(git rev-parse HEAD)`, asigna un MATCH_ID distinto por corrida y pasa todos los argumentos como quinto parámetro. El arranque reutiliza el video preprocesado por ID. Comprueba que el SHA-256 del video y la calibración coincidan. Empieza con los mismos 30 segundos a 1080p y 60 fps. Conserva los mismos ajustes de OCR, calibración y anotación.

| Prueba | Argumentos de personas |
| --- | --- |
| Referencia | `--pose yolo --person-model yolo26x-pose.pt --imgsz 1280 --yolo-half --yolo-trt` |
| RF-DETR 576 | `--pose rfdetr --imgsz 576` |
| RF-DETR 888 | `--pose rfdetr --imgsz 888` |

Agrega en las tres corridas `--mode scouting --stride 1 --pose-stride 1 --ball-detector yolo --ball-model /mnt/scratch/modelos/balon/yolo11s_volleyball.pt` si ya está en GCS el checkpoint de balón. También puedes mantener VBallNet fijo, sin caché y con `--vballnet-pred-step 1`. Si cambias el detector de balón, abre otra serie de pruebas.

La imagen incluye los pesos nativos de RF-DETR Keypoint Preview. Puedes especificar una copia local con `--person-model /ruta/al/checkpoint.pth`. Usa únicamente pesos compatibles con el orden COCO de 17 puntos. La inferencia es PyTorch FP32. La comparación con TensorRT FP16 de YOLO mide las configuraciones desplegadas. Las confianzas por punto pueden tener distinta calibración.

## Comparar detectores de balón

Mantén fijos los argumentos de personas. Sustituye solo los argumentos de balón por `--ball-detector rfdetr --ball-model /mnt/scratch/modelos/balon/volleyball.pth` cuando dispongas de un modelo ajustado. La ruta es ilustrativa. El checkpoint debe identificar su arquitectura de detección y una sola clase llamada `volleyball`, `ball`, `balón` o `balon`. El detector usa su resolución de entrenamiento. La imagen incluye el paquete principal de RF-DETR, sin la extensión Plus para 2XL. No incluye pesos especializados de balón.

## Criterios para decidir

- En `scouting_data.json` revisa `run.modelos`, `timing.loop_fps`, `timing.ms_per_frame` y `ball_metrics`. Las etapas de pose y balón se pueden solapar. Evita sumar los tiempos como si fueran secuenciales.
- Anota contactos visibles, jugadora responsable y posición del balón antes de revisar las predicciones. Usa `raw_tracks.json` para verificar muñecas durante bloqueos y remates, continuidad del ID y cobertura del fondo de la cancha. Cuenta fallos y falsos positivos por separado.
- Elige según aciertos de atribución, pérdidas alrededor del toque y cambios de identidad. Una mayor cobertura o confianza media por sí sola no basta. Confirma el resultado en varios clips y después en un partido largo antes de sustituir los valores predeterminados.
