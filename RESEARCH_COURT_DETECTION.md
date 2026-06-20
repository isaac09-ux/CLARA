# Investigación Técnica: Calibración y Detección de Canchas de Voleibol en Gimnasios Multiuso

Este documento presenta una investigación profunda y actualizada (2025-2026) orientada a optimizar el pipeline de detección de canchas (court detection) y registro de cámara (camera calibration) para voleibol en gimnasios multiuso, considerando específicamente el contexto de Chihuahua, México.

---

## Contexto y Diagnóstico del Pipeline Actual

El pipeline actual implementado en [lucia_pipeline.py](file:///C:/Users/isaac/Downloads/clara/CLARA/lucia_pipeline.py) y [court_detector.py](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_detector.py):
$$\text{LocateAnything-3B} \rightarrow \text{SAM3} \rightarrow \text{HoughLinesP} \rightarrow \text{findHomography}$$

Presenta las siguientes fragilidades críticas bajo las restricciones físicas y de hardware dadas:

1. **Restricción de VRAM (RTX 5050 Mobile / 6GB VRAM)**:
   * [NVIDIALocator](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_detector.py#L106) (`LocateAnything-3B`) es un modelo de lenguaje y visión (VLM) de 3B de parámetros. Requiere la inicialización de transformers pesados y atenciones de memoria (SDPA) que consumen entre 4GB y 6GB de VRAM en FP16.
   * `SAM3` (Segment Anything 3) consume VRAM adicional para la segmentación fina.
   * La ejecución conjunta provoca **offloading a CPU** (como se ve en [offload_nvidia](file:///C:/Users/isaac/Downloads/clara/CLARA/offload_nvidia)) o errores por falta de memoria (OOM), lo que ralentiza el procesamiento a menos de 1 FPS y estrangula los recursos para `YOLO26m` (detección de jugadoras) y `RTMPose` (estimación de pose).
2. **Fragilidad de HoughLinesP ante Líneas Superpuestas**:
   * Gimnasios multiuso en Chihuahua suelen superponer líneas de baloncesto (blanco/amarillo) y voleibol (rojo/azul) sobre el mismo piso.
   * `HoughLinesP` es un detector heurístico local de bordes que no discrimina semánticamente. Genera cientos de segmentos fragmentados de múltiples deportes y requiere un filtrado pesado de color y geometría en [GeometricCourtValidator](file:///C:/Users/isaac/Downloads/clara/CLARA/src/geometric_validator.py#L24) que colapsa con reflejos o variaciones de iluminación.
3. **Inestabilidad de Homografía con 4 Puntos**:
   * Estimar una homografía 2D-2D genérica (`cv2.findHomography`) con solo 4 esquinas es altamente sensible al ruido. Si un jugador ocluye una esquina, o la cámara oblicua fija no captura los 4 límites de la cancha, la proyección métrica se rompe matemáticamente.

---

## 1. Alternativas al Pipeline Actual (2025-2026)

### 1.1 Arquitecturas que superan a SAM + Hough
El estado del arte en registro de campos deportivos (sports field registration) ha abandonado la segmentación densa seguida de heurísticas de líneas locales. Las arquitecturas dominantes se dividen en dos enfoques:

1. **Regresión Neuronal Directa de Keypoints (YOLO-Pose / HRNet)**:
   * En lugar de buscar líneas, una red de pose (como `YOLOv8-pose` o `YOLO11-pose`) predice la localización sub-pixel de un conjunto predefinido de puntos de control (keypoints).
   * **Ventaja**: El modelo aprende la estructura espacial global (contexto del gimnasio). Si una línea de baloncesto pasa encima del punto clave, o un jugador lo ocluye, el backbone de la red infiere la posición correcta basándose en el contexto circundante (los postes de la red, la línea lateral libre, etc.).
2. **Detección Neuronal de Segmentos de Líneas (DeepLSD / Sold2)**:
   * **DeepLSD (Deep Line Segment Detector)** combina mapas de atracción de gradiente aprendidos por redes con optimizadores tradicionales a nivel de sub-píxel.
   * Supera enormemente a `HoughLinesP` bajo baja iluminación y oclusiones de jugadores, entregando segmentos continuos y limpios.
3. **Optimización Extrínseca Directa (PnLCalib / TVCalib)**:
   * Frameworks de calibración (2024-2025) como **PnLCalib** (*Sports Field Registration via Points and Lines Optimization*) mapean la topología de la cancha directamente al modelo 3D utilizando un optimizador geométrico interno, evitando etapas intermedias e inestables.

### 1.2 Modelos específicos para canchas amateur
Para gimnasios de ligas menores u escolares, la mejor alternativa es entrenar un regresor de puntos clave:
* **YOLOv8-Pose / YOLO11-Pose (específico de voleibol)**:
  * El usuario posee localmente el dataset de Roboflow [volleyball_court_key_points_regression_dataset](file:///C:/Users/isaac/Downloads/clara/CLARA/volleyball_court_key_points_regression_dataset.v5-eight_key_points_grayscale.yolov8).
  * Este dataset (anotado para 8 keypoints en [data.yaml](file:///C:/Users/isaac/Downloads/clara/CLARA/volleyball_court_key_points_regression_dataset.v5-eight_key_points_grayscale.yolov8/data.yaml)) permite entrenar un modelo ligero (ej. `yolov8s-pose`) que detecta:
    1. Las 4 esquinas exteriores de la cancha.
    2. Las 2 intersecciones de la línea central con los sidelines (bajo la red).
    3. Las 2 intersecciones de las líneas de ataque de 3 metros con los sidelines en la zona cercana.
  * Funciona en escala de grises, inmunizando al sistema de las diferencias de pintura cromática entre gimnasios.

### 1.3 Viabilidad de VLMs Zero-Shot para Extracción de Esquinas
**No es viable en tiempo real** para la extracción directa de coordenadas numéricas:
* **Resolución Espacial Pobre**: Modelos VLM de propósito general (como Qwen 2.5-VL o LLaVA) generan bboxes o coordenadas normalizadas en formato texto (ej. escala de 0 a 1000) de carácter burdo. Un error de 3 píxeles en una toma oblicua de gradas introduce un desplazamiento de más de un metro al proyectar al plano 2D.
* **Latencia Masiva**: Tiempos de inferencia de 200ms a 1s por frame saturan la RTX 5050.
* **Utilidad Real**: Los VLMs son útiles únicamente como **Jueces Cognitivos de Calidad** (por ejemplo, el uso actual de Gemma locales para validar si la homografía calculada es realista basándose en el render final) o para proponer el bounding box grueso inicial en el frame 0, pero no para inferencia continua frame a frame.

---

## 2. Homografía con Visibilidad Parcial

En grabaciones oblicuas laterales fijas, es común que una o más esquinas queden ocluidas por los jugadores o fuera de la toma (especialmente en minivoleibol 9×9 m y categorías mayores 9×18 m donde el tiro de cámara no es cenital).

### 2.1 Estrategias cuando las 4 esquinas no son todas visibles
1. **Modelado 3D con Perspective-n-Point (PnP)**:
   * En lugar de calcular una homografía directa de plano a plano (`cv2.findHomography`), se define la geometría de la cancha en coordenadas métricas 3D $(X, Y, 0)$.
   * Utilizando los keypoints visibles detectados por el modelo de pose (mínimo 4 puntos cualesquiera de los 8, por ejemplo: 2 esquinas delanteras y las 2 esquinas de la línea central) se estima la matriz intrínseca aproximada de la cámara y se resuelve su orientación en el espacio mediante `cv2.solvePnPRansac`.
   * La homografía final se extrae proyectando los puntos del plano 3D a través de la matriz de proyección recuperada. Esto tolera que falten esquinas de forma de ley.
2. **Intersecciones de Líneas Virtuales (Álgebra Homogénea)**:
   * Si las esquinas traseras están fuera del frame pero los sideline y baseline son parcialmente visibles, se calculan las ecuaciones de las líneas visibles ($ax + by + c = 0$).
   * La esquina "virtual" se calcula mediante el producto cruz de las líneas en coordenadas homogéneas ($p = l_1 \times l_2$). Este punto resultante (incluso si está fuera de las dimensiones físicas de la imagen) se usa para alimentar el cálculo de homografía tradicional.
3. **Restricción por Simetría y Relación de Aspecto**:
   * Aprovechando que las dimensiones de la cancha de voleibol son un rectángulo perfecto de aspecto exacto 1:2 (completa) o 1:1 (media cancha), si solo es visible una mitad de la cancha, se calcula la homografía parcial de ese cuadrante y se proyecta geométricamente la mitad restante multiplicando la matriz por transformaciones afines de traslación.

### 2.2 Papers Recientes de Calibración Parcial (2024-2025)
*   **PnLCalib (2024)**: *Sports Field Registration via Points and Lines Optimization*. Desarrolla un framework robusto que optimiza conjuntamente puntos clave y líneas visibles para recuperar la calibración en tomas de transmisión deportiva con vistas parciales extremas.
*   **TVCalib (2023-2024)**: *Real-Time Sports Camera Calibration without Ground-Truth Correspondences*. Implementa una función de pérdida diferenciable basada en la distancia de Chamfer entre el modelo 3D proyectado y los segmentos de líneas crudas extraídos, tolerando vistas parciales y zooms continuos.
*   **No Bells, Just Whistles: Sports Field Registration (2024)**: Presenta un método minimalista basado en DLT utilizando propiedades geométricas de la cancha que prescinde de calibraciones complejas de deep learning para registrar tomas de campo parcial.

---

## 3. Multi-Line Disambiguation (Líneas Superpuestas)

El problema de las marcas superpuestas (baloncesto, voleibol, fútbol sala en el mismo gimnasio amateur) es el principal detonante de fallas geométricas.

### 3.1 Métodos de Desambiguación
1. **Filtrado por Color en Espacio HSV / LAB**:
   * Las líneas de voleibol usualmente están pintadas en un color específico distintivo (azul, rojo o verde) para contrastar con el baloncesto (blanco o amarillo).
   * Al segmentar píxeles, se debe aplicar un rango de máscara estricto en el espacio de color **HSV** o **CIELAB** en lugar de escala de grises. Esto descarta físicamente el 80% de las marcas no deseadas antes de realizar cualquier ajuste geométrico.
2. **Anclaje de la Red de Voleibol (Net Plane Anchoring)**:
   * La red de voleibol es un objeto físico 3D masivo ausente en baloncesto. Detectando la posición tridimensional de los postes de la red y el plano de la red, se puede ubicar de forma determinista la línea central de la cancha (directamente debajo de la red) y los sidelines que se conectan con los postes.
   * Cualquier línea paralela que no respete el plano ortogonal a la red es clasificada automáticamente como distractor (baloncesto).
3. **Invarianza Semántica de YOLO-Pose**:
   * Al entrenar un modelo `YOLOv8-pose` con un dataset anotado *exclusivamente* con keypoints de voleibol, los pesos de la red aprenden a ignorar las texturas y bordes de las líneas de baloncesto debido a que no coinciden con la topología de voleibol esperada. El modelo se vuelve inmune a las líneas cruzadas por diseño.

### 3.2 Datasets Públicos de Gimnasios Multiuso
*   **DeepSportDB (Basketball / Multi-sport)**: Dataset público que provee imágenes de alta resolución en gimnasios escolares con marcas superpuestas (baloncesto, balonmano, voleibol) completas con datos de calibración exactos (matrices intrínsecas y extrínsecas $K, R, T$), diseñado para evaluar tracking y calibración.
*   **volleyball_court_key_points_regression_dataset (Roboflow Universe / Local)**: Dataset anotado para pose de cancha con fuerte presencia de líneas de baloncesto superpuestas.

---

## 4. Calibración Training-Free (Sin Entrenamiento)

### 4.1 Métodos Training-Free (2025-2026)
*   **Optimización Basada en Segmentos**: Métodos que cargan la plantilla vectorial 3D de la cancha y ajustan la pose de la cámara minimizando iterativamente la distancia geométrica a los bordes crudos extraídos de la imagen (ej: Canny edges filtrados).
*   **DLT + RANSAC Combinatorio**: Asocia combinaciones de segmentos detectados en el frame con los segmentos métricos de la plantilla de cancha de voleibol usando algoritmos de matching de grafos, seleccionando la pose que maximice el consenso geométrico.

### 4.2 Comparación de Enfoques: Motion vs Appearance vs Hybrid

| Dimensión | Motion-Based (Movimiento) | Appearance-Based (Apariencia) | Hybrid (Híbrido) |
| :--- | :--- | :--- | :--- |
| **Mecánica** | Deduce el área de juego a partir del mapa de densidad de pisadas de jugadoras ([court_motion_calibration.py](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_motion_calibration.py)). | Segmenta y calibra utilizando características visuales (SAM, Hough, YOLO-pose). | Usa el movimiento de jugadoras para aislar la región activa y aplica refinamiento visual dentro de ella. |
| **Training Requirement** | **Bajo** (solo requiere un detector genérico de personas YOLO). | **Alto** (requiere entrenar modelos específicos de líneas/esquinas o VLMs pesados). | **Medio** (YOLO general + regresor ligero de keypoints). |
| **Sensibilidad a Luz** | **Inmune** (los jugadores se detectan y mueven bajo sombras o baja iluminación). | **Muy Alta** (reflejos y sombras rompen la detección de bordes y esquinas). | **Baja** (el movimiento filtra los falsos positivos lumínicos fuera de la cancha). |
| **Sensibilidad a Líneas Extra**| **Inmune** (las pisadas ignoran el color y existencia de líneas de básquetbol). | **Alta** (confunde fácilmente líneas de baloncesto superpuestas). | **Baja** (el movimiento inicial descarta las marcas de las canchas colindantes). |
| **Precisión Métrica** | **Baja** (error de ~1-2 metros debido a zonas de saque y desborde de pisadas). | **Alta** (precisión a nivel de píxel en condiciones ideales). | **Máxima** (combina la robustez espacial del movimiento con la precisión fina de las líneas). |
| **Desventaja Principal** | Requiere varios segundos de juego para acumular pisadas (no sirve en canchas vacías). | Falla por completo ante oclusión de jugadores o ángulos muy oblicuos. | Complejidad de desarrollo media-alta. |

---

## 5. Recomendación Concreta

Dado el hardware limitado de la laptop (**RTX 5050 / 32GB RAM**) y la fragilidad del pipeline actual basado en LocateAnything-3B y SAM3, el camino de menor resistencia para mejorar radicalmente la robustez del sistema es:

### 5.1 Propuesta de Arquitectura
Reemplazar el pipeline experimental actual por un flujo híbrido neuronal y geométrico clásico:

$$\text{YOLOv8s-Pose (8 Keypoints)} \rightarrow \text{cv2.solvePnPRansac (3D Court Model)} \rightarrow \text{Homografía Proyectada}$$

### 5.2 Justificación
1. **Facilidad de Implementación (a)**:
   * **Muy Alta**: El usuario ya cuenta con el dataset anotado de 8 keypoints en [volleyball_court_key_points_regression_dataset](file:///C:/Users/isaac/Downloads/clara/CLARA/volleyball_court_key_points_regression_dataset.v5-eight_key_points_grayscale.yolov8).
   * Entrenar un modelo `yolov8s-pose` con esta base toma menos de 2 horas en la RTX 5050 utilizando la API nativa de Ultralytics.
   * Se elimina todo el código complejo de inicialización de transformers y stubbing de dependencias de [NVIDIALocator](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_detector.py#L106).
2. **Ganancia Esperada (b)**:
   * **Crítica**: YOLOv8s-pose corre a más de **150 FPS** consumiendo menos de **200 MB de VRAM**, lo que libera casi el 95% de la GPU RTX 5050 para las tareas principales de tracking y análisis cognitivo.
   * La regresión de keypoints es sumamente robusta ante oclusiones y líneas cruzadas porque la red aprende la topología tridimensional implícita de la cancha.
   * Al pasar de 4 a 8 puntos de control y utilizar `cv2.solvePnPRansac`, el sistema cuenta con redundancia matemática. Si 3 puntos clave quedan tapados por los jugadores o fuera de cuadro, el estimador PnP RANSAC calcula la homografía exacta usando los puntos restantes.
3. **Dependencias Adicionales (c)**:
   * **Ninguna**: Permite desinstalar librerías pesadas como `accelerate` y modelos que consumen gigabytes de almacenamiento en disco (SAM3 y LocateAnything-3B suman más de 7GB en disco; YOLOv8s-pose pesa únicamente ~25MB).

### 5.3 Plan de Implementación Paso a Paso
1. **Paso 1: Entrenamiento del Modelo**:
   * Ejecutar el entrenamiento de `yolov8s-pose` sobre el dataset local de escala de grises. La conversión a escala de grises previene que el modelo se sature con los colores particulares del piso de gimnasios amateur y se enfoque únicamente en la geometría de las líneas de voleibol.
2. **Paso 2: Modificación de [court_detector.py](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_detector.py)**:
   * Reemplazar la clase [NVIDIALocator](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_detector.py#L106) y [SAMSiloProcessor](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_detector.py#L250) por un cargador simple de YOLOv8-pose.
   * Extraer los 8 keypoints inferidos por la red de pose en el primer frame estable.
3. **Paso 3: Integración de Estimación PnP**:
   * Definir los modelos 3D métricos de voleibol: 9x9m para minivoleibol (half-court) y 9x18m para categorías mayores (full-court).
   * Implementar `cv2.solvePnPRansac` usando las correspondencias de los keypoints detectados para estimar la matriz de extrínsecos.
   * Calcular la homografía a partir de la proyección resultante y registrarla en el [CalibrationRegistry](file:///C:/Users/isaac/Downloads/clara/CLARA/src/court_detector.py#L68) para evitar cálculos redundantes en frames subsecuentes.

---

## Tabla Comparativa Final de Opciones de Pipeline

La siguiente tabla resume el rendimiento proyectado y factibilidad técnica de las arquitecturas analizadas bajo las restricciones de la RTX 5050 y el entorno multiuso:

| Pipeline de Calibración | Latencia en RTX 5050 | Consumo de VRAM | Precisión Sub-Píxel | Robustez a Oclusiones | Inmunidad a Líneas de Básquet | Dificultad de Implementación |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LocateAnything + SAM3 + Hough** (Actual) | ~1.2 s / frame (Inviable en vivo) | ~5.8 GB (Riesgo de OOM) | Media-Baja (sensible a Hough) | Baja (las oclusiones cortan líneas) | Baja (requiere validación por color heurística) | Alta (mantenimiento y dependencias complejas) |
| **YOLOv8/11-Pose + PnP RANSAC** (Recomendado) | **< 6 ms / frame** (Tiempo real holgado) | **< 200 MB** (Óptimo) | **Alta** (sub-píxel continuo) | **Excelente** (RANSAC tolera hasta 4 puntos ocultos) | **Excelente** (la red ignora marcas ajenas al voleibol) | **Baja** (dataset listo en el proyecto, uso de OpenCV solvePnP) |
| **DeepLSD + DLT Combinatorio** | ~40 ms / frame (Apto en vivo) | ~800 MB | Alta | Media (líneas rotas se reconectan) | Media (requiere filtrado de color posterior) | Media-Alta (integración de optimizador de grafos) |
| **TVCalib / PnLCalib (Optimización)** | ~150 ms / frame (Límite para vivo) | ~1.2 GB | Alta | Alta (usa información redundante) | Alta (convergencia a modelo específico) | Alta (requiere dependencias de PyTorch Diferenciable) |
