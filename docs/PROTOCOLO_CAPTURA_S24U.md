# Protocolo de captura S24U — v1 (F0.0 del plan detector)
**2026-08-01. Fundamento: ablación de corrupciones (jitter de mano =
recall 4% vs 87% estable — el ego-motion es EL asesino, todo lo demás
es inocente). El video grabado con este protocolo ES el test set
congelado del plan detector v3.**

## Checklist de cancha (en orden)

1. **MONTAJE FIJO — innegociable.**
   Trípode/clamp; si no hay: clamp o apoyo firme al BARANDAL de la
   grada, o el cel recargado contra superficie sólida e inmóvil.
   JAMÁS en mano, ni "manos firmes". Si algo lo mueve a media grabación,
   anotar el minuto.
2. **Cámara**: lente principal (1×). NADA de ultra-wide (distorsión) ni
   zoom digital.
3. **Formato**: 1080p @ 60 fps · **HDR APAGADO** (la lección *_sdr) ·
   **estabilización digital APAGADA** (en montaje fijo solo mete
   micro-warps).
4. **Exposición**: modo Pro si es cómodo — shutter 1/500 (si el gym
   está oscuro, 1/250), ISO auto, y BLOQUEAR exposición/enfoque (AE/AF
   lock) apuntando a la cancha para que no bombee con el juego.
5. **ENCUADRE — cancha COMPLETA más el aire del balón.**
   ⚠️ CORRECCIÓN 2026-08-02 (medida, no opinada): una versión previa de
   este protocolo decía "encuadra la cancha, no el gimnasio". El A/B
   pareado sobre `20260529_195308.mp4` lo REFUTÓ: recortar a la zona de
   cancha **bajó** la detección de balón de 67.5% a 48.0% (-19.5), porque
   el recorte corta el aire por donde vuela el balón (saques y arcos
   altos salen del cuadro).
   - Cancha completa con **ambas líneas de fondo** y las **zonas de
     saque (~4-6 m detrás)**.
   - **Aire generoso sobre la red** — el balón vive ahí; recortarlo
     cuesta caro y medido.
   - Evitar solo lo que no aporta nada: medio techo vacío o gradas
     lejanas si se pueden dejar fuera SIN comer aire de juego.
   - Zoom óptico 1×; nada de zoom digital.
6. **Duración**: TODO el partido si el almacenamiento da (1080p60 ≈
   90 MB/min ≈ 5.5 GB/h). El piloto oficial = los primeros 15 min; el
   resto es corpus regalado.
7. **Logística**: batería cargada o conectada · modo avión (que una
   llamada no mate la toma) · limpiar el lente con la playera 10
   segundos antes (en serio).

## Qué anotar (2 líneas en el cel al terminar)

- Distancia aprox a la cancha y altura de grada.
- Ajustes usados (fps/shutter/lente) y cualquier incidente (golpe al
  montaje, gente cruzando, cambio de luz).

## Qué NO hacer

- No panear siguiendo el juego (el encuadre es FIJO — que el balón
  entre y salga).
- No recortar/editar el archivo: se copia CRUDO a la lap.
- No 4K (calor+batería+peso sin ganancia para el detector; el input
  del modelo es 512×288).

## Al llegar a casa

Copiar el archivo crudo a `data/videos/` con nombre
`20260802_piloto_s24u_<rival>_gradas.mp4` — Claude corre F0.2 sobre él
(calibración + GT contiguo + métricas por zona) y ese video queda
CONGELADO como la vara del detector para siempre.
