# CLARA — Integración de canibalizaciones contra los 3 cuellos (2026-06-28)

> Resultado de la sesión "seguir evaluando repos para canibalizar" + "integrar todo
> lo que ataca esos 3 cuellos". Investigación: 3 agentes (balón / toques / capacidades
> nuevas) → candidatos frescos verificados contra las restricciones de CLARA (AMD/CPU
> sin CUDA, 720p tribuna, jugadoras ~38px, dev solo). Integración: 4 módulos como
> post-procesadores opcionales con **degradación con gracia** (patrón CLARA: si falta
> una dependencia, avisa y sigue, no rompe el pipeline).

## Qué se integró (mapeo a cuellos)

| Cuello | Módulo | Canibaliza | Estado |
|---|---|---|---|
| **Recall del balón** (~34% gym propio) | `src/ball_inpaint.py` (nuevo) | InpaintNet de TrackNetV3 (MIT) | ✅ verificado (smoke sintético) |
| **Toques** (~24% precisión) | `src/temporal_touch_head.py` (extendido) | MS-TCN++ + T-MSE (ASFormer) + bootstrap (TimestampActionSeg) | ✅ verificado (forward/backward) |
| **Capacidad nueva: rallies/contacto** | `src/audio_events.py` (nuevo) | PANNs (silbato) + librosa (golpe) | ✅ importa con/ sin deps |
| **Win visual de scouting** | `src/birdseye.py` (nuevo) | minimapa cenital sobre court coords ya calibradas | ✅ verificado (PNG/MP4/heatmap) |

## Cómo se usa

```bash
# Balón: reparación parabólica de huecos de oclusión (opt-in, A/B-éalo con GT)
python src/touch_machine.py scouting_data.json --inpaint

# Toques: el cabezal ya entrena multi-etapa + T-MSE; bootstrap sin GT humano
python src/temporal_touch_head.py ab touch_gt.json scouting.json video.mp4
#   (multi-stage/T-MSE on por defecto; n_stages=1 + lam_tmse=0 = cabezal original)

# Audio (rallies + golpes) y minimapa cenital, desde el pipeline principal:
python src/clara.py video.mp4 --audio --birdseye
#   --audio  → adjunta whistles/hits/rallies a scouting_data.json
#   --birdseye → genera birdseye.mp4 + birdseye_heat.png

# Standalone también:
python src/audio_events.py video.mp4 --fps 30
python src/birdseye.py scouting_data.json
python src/ball_inpaint.py scouting_data.json --out reparado.json
```

## Decisiones de diseño

- **`--inpaint` es opt-in (no default).** El balón gatea todo aguas abajo; cualquier
  cambio en su trayectoria debe medirse con GT (la disciplina de eval del
  `RESEARCH_AUDIT_2026.md`) antes de quedar activo por defecto. ball_inpaint **nunca
  toca detecciones reales** — solo añade frames marcados `inpaint=parabolic|linear`
  con `is_interpolated=True`, que `reconstruct_ball` trata como rellenos.
- **Multi-etapa + T-MSE quedaron on por defecto** en `train`/`train_multi`
  (`n_stages=3`, `lam_tmse=0.15`). Para reproducir el cabezal viejo: `n_stages=1,
  lam_tmse=0`. `forward()` sigue devolviendo `(B,T)` → no rompe `run_ab`/smoke.
- **Audio inmune a 38px:** es el descubrimiento clave de la sesión. El silbato y el
  "pock" del golpe suenan igual a 38px que de cerca → canal de contacto independiente
  del balón (recall ~34%). Requiere `ffmpeg` en el PATH + `panns-inference`/`librosa`.

## Lo que FALTA (honesto)

La **integración** está hecha y verificada (sintaxis, `import clara` OK, smokes en
`.venv`). Lo que NO se puede cerrar sin tus datos/hardware:

1. **Instalar deps opcionales de audio** (no estaban en `.venv`):
   `pip install panns-inference librosa soundfile` + tener **ffmpeg** en el PATH.
2. **Validación numérica real** (requiere clips + GT):
   - ball_inpaint: A/B `touch_machine --inpaint` vs sin, con `touch_gt`. ¿Sube recall
     sin meter falsos picos?
   - toques: re-correr `run_ab` con ≥2 clips etiquetados y comparar multi-etapa+T-MSE
     vs el cabezal viejo. El bootstrap solo da un arranque (techo = heurístico).
   - audio: correr sobre un partido real y verificar que los silbatos delimitan
     rallies y los onsets caen sobre contactos.
3. **Cruce audio↔balón** (siguiente paso natural, no hecho): usar los `hits` de audio
   como prior/confirmación en `detect_touches` — un toque con onset de audio cerca es
   mucho más probable. Esto podría mover el ~24% de verdad. Diseño pendiente.

## Candidatos evaluados pero NO integrados (para no perder tiempo)

- **SAHI teselado** sobre el heatmap del balón — la idea vale pero requiere tocar
  `ball_vballnet.py` (correr el heatmap sobre tiles); más invasivo, diferido.
- **BlurBall blur-center labeling** — robable cuando se etiquete `ball.csv`.
- **BST feature-engineering** (pose⊕balón⊕cancha) — para enriquecer el vector del
  cabezal de toques; el cabezal ya consume pose+balón, ampliar features es iterativo.
- **VNL-STES dataset** — oro para EVALUAR el cabezal de toques (6.137 eventos de
  voleibol con localización temporal); revisar licencia del dataset.
- Rechazados por hardware/dominio: WASB-HRNet, DeepSport/BallSeg, MonoTrack, T-DEED,
  COMEDIAN (todos GPU/broadcast). Ver el detalle en el historial de esta sesión.

## Referencias (repos canibalizados)

- InpaintNet: github.com/qaz812345/TrackNetV3 (MIT)
- MS-TCN/MS-TCN++: arXiv:1903.01945, arXiv:2006.09220 · ASFormer: github.com/ChinaYi/ASFormer (MIT)
- Bootstrap de labels: TimestampActionSeg, arXiv:2103.06669
- PANNs: github.com/qiuqiangkong/panns_inference (Apache-2.0) · librosa (ISC/BSD)
