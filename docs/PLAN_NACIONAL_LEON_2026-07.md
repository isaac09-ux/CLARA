# PLAN NACIONAL LEÓN — semana del 2026-07-20 (15 partidos, scouting puro)

> 1400 equipos registrados. 5 días × 3 juegos/día = 15 partidos a scoutear.
> Día 1: un equipo de Monterrey, uno de Camargo, uno de Tampico. Ninguno es
> partido propio: **scouting puro** — los DOS lados de cada video son rivales.
> Primer test a VOLUMEN de la receta batalla-probada (RESUME_2026-07-14).

## La aritmética que manda (hardware chico)

- A ~1.04 fps, un video de 8 min ≈ 8 h de run. 3 videos/día ≈ **24 h de
  cómputo por día de torneo = saturación exacta de la máquina, cero margen.**
- **ASUNCIÓN a validar el día 1**: videos tipo Kyoto (3–8 min por
  partido/set). Si en León se graban partidos completos (60–90 min), esta
  aritmética NO alcanza ni de lejos y la selección de sets clave se vuelve
  obligatoria antes de encolar (recortar en la aduana, no en el run).
- Consecuencia operativa: la cola se administra por **PRIORIDAD, no por
  orden de llegada**. Regla: primero el rival que se enfrenta antes o el más
  probable en el bracket. Se acepta desde ahora que la cola puede cerrar
  días después del torneo — en scouting puro la intel no caduca el domingo.

## El hueco a cerrar ESTA semana: dos rivales por video

El pendiente #3 del RESUME_2026-07-14 ("la ensalada no se ingesta — backlog
si algún día importa") **dejó de ser backlog**: en scouting puro cada video
trae 2 equipos scouteables, y hoy en LUCIA `_match_id = sha1(video|fecha)`
(store.py:316-318) con UN `opponent` por fila de `matches` — la segunda
ingesta del mismo video pelea con la primera por el mismo `match_id`.

- Propuesta mínima: permitir dos ingestas del mismo video diferenciando el
  identificador por lado (p. ej. derivar `match_id` de `video#<lado>` en modo
  scouting-puro, o incluir `our_side` en el hash SOLO en ese modo). La
  idempotencia se conserva (mismo video+lado → mismo id).
- Toca `_match_id` ⇒ **test de equivalencia obligatorio**: los match_id de
  los ~8 partidos ya ingestados NO deben cambiar (predicado viejo explícito,
  divergencias declaradas).
- Sin esto se pierde la mitad de la cosecha: 15 de 30 equipos-partido.
- El checkpoint de lados se vuelve DOBLEMENTE crítico: con dos ingestas por
  video, un lado invertido contamina DOS equipos, no uno.

## Ciclo diario (el ritmo)

```
NOCHE  (post-juegos)  bajar videos → nombre-bitácora → aduana HDR→SDR →
                      cal MIRA (Isaac marca; una por posición de cámara) →
                      lanzar RUN #1 (corre toda la noche)
MAÑANA                QC cal+toques del #1 → lanzar RUN #2 →
                      checkpoint de lados + etiquetar (×2 lados) +
                      pose/biomecánica/aduana del #1 (minutos)
TARDE                 lanzar RUN #3 (o el siguiente en prioridad) →
                      cerrar el #2 · juez de video del #1 si aplica
```

- Regla de oro: **la máquina nunca duerme; Isaac sí.** Los runs son
  desatendidos (960 desacoplado, open-set, checkpoint-friendly); lo manual
  (MIRA, QC, checkpoint de lados, etiquetar, --review) son minutos y se
  agrupa en dos ventanas al día.
- Si la posición de cámara se repite entre días (misma cancha/grada), la cal
  del día anterior sirve de arranque — pero el QC a ojo es diario, sin
  excepciones (el interior_score da falsos negativos).
- Juez de video (si #85/#86 mergeados y hay GEMINI_API_KEY): post-run por
  partido, centavos; `--review` son ~8 clips (2–4 min). Su gate de
  sensibilidad se re-mide por partido — el gimnasio nuevo no lo agarra en
  curva.

## Checklist pre-torneo (esta semana)

1. [ ] **LUCIA: ingesta de dos rivales por video** (arriba) + test de
       equivalencia de match_id.
2. [ ] Mergear #85 (diseño) y #86 (touch_video_fusion v0.1) si el juez va
       al nacional.
3. [ ] `GEMINI_API_KEY` en el entorno + **estreno del juez sobre p1**
       (validar el flujo completo ANTES del campo: auditar → --review →
       fusión a archivo aparte).
4. [ ] Rosters de Monterrey/Camargo/Tampico a `data/rosters/` si se
       consiguen — gimnasio desconocido = OCR posiblemente cojo; el roster
       es la red (techo=legibilidad, confirmado 3×).
5. [ ] Disco: 64 GB libres hoy; 15 videos+proxies ≈ 20–40 GB. Política de
       purga ANTES del torneo: `annotated.mp4` se borra tras el QC (el
       artefacto gordo), videos crudos a Drive/externo tras la aduana.
6. [ ] Cámara: repetir la receta elevada de Kyoto (98–99 % de poses
       usables, la mejor cosecha del proyecto) — buscar grada alta/lateral
       en cada cancha de León.
7. [ ] Ensayo en frío del ciclo con un video viejo (opcional: la receta ya
       está probada 2×; lo nuevo a ensayar es el ×2 de etiquetado).

## Qué gana el registro

Los 15 partidos suben lucia.db de ~8 a ~23 partidos — y a **30
equipos-partido** si se cierra el hueco de dos rivales. Es el salto
longitudinal más grande del proyecto y el primer torneo donde cada número
sale con régimen firmado desde el día uno.
