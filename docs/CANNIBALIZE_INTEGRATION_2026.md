# CLARA — Integración de canibalizaciones contra los 3 cuellos (2026-06-28)

> Resultado de la sesión "seguir evaluando repos para canibalizar" + "integrar todo
> lo que ataca esos 3 cuellos". Investigación: 3 agentes (balón / toques / capacidades
> nuevas) → candidatos frescos verificados contra las restricciones de CLARA (AMD/CPU
> sin CUDA, 720p tribuna, jugadoras ~38px, dev solo). Integración: 5 módulos como
> post-procesadores opcionales con **degradación con gracia** (patrón CLARA: si falta
> una dependencia, avisa y sigue, no rompe el pipeline).

## Qué se integró (mapeo a cuellos)

| Cuello | Módulo | Canibaliza | Estado |
|---|---|---|---|
| **Recall del balón** (~34%) | `src/ball_inpaint.py` (nuevo) | InpaintNet de TrackNetV3 (MIT) | ✅ validado (flujo real: 8→5 toques, −falsos picos) |
| **Toques** (~24%) — modelo | `src/temporal_touch_head.py` (extendido) | MS-TCN++ + T-MSE (ASFormer) + bootstrap (TimestampActionSeg) | ✅ verificado (3 etapas fwd/bwd) |
| **Toques** (~24%) — fusión | `src/touch_audio_fusion.py` (nuevo) | panel multi-lente; corrobora toques con onsets de audio | ✅ validado (detecta offset exacto, 5/5 confirmados) |
| **Rallies/contacto** | `src/audio_events.py` (nuevo) | PANNs (silbato) + librosa (golpe) — **inmune a 38px** | ✅ stack end-to-end (ffmpeg+PANNs+librosa) |
| **Win visual de scouting** | `src/birdseye.py` (nuevo) | minimapa cenital sobre court coords ya calibradas | ✅ validado (PNG/MP4/heatmap, cp1252-safe) |

## Cómo se usa

```bash
# Cadena de toques completa (audio → fusión):
python src/clara.py video.mp4 --audio --birdseye      # adjunta audio_events + minimapa
python src/touch_machine.py out/scouting_data.json \
    --inpaint --audio-fusion --audio-recover          # recall balón + fusión audio↔toques

# Cabezal temporal de toques (multi-etapa + T-MSE; bootstrap sin GT humano):
python src/temporal_touch_head.py ab touch_gt.json scouting.json video.mp4

# Standalone:
python src/ball_inpaint.py scouting_data.json --out reparado.json
python src/audio_events.py video.mp4 --fps 30
python src/birdseye.py scouting_data.json
python src/touch_audio_fusion.py scouting_enriched.json
```

## Flags nuevos
- `clara.py`: `--audio` (adjunta whistles/hits/rallies al scouting), `--birdseye` (minimapa+heatmap).
- `touch_machine.py`: `--inpaint` (reparación parabólica), `--audio-fusion` (cruce audio↔toques),
  `--audio-recover` (recupera toques ocluidos desde onsets), `--audio-discard` (descarta visuales
  débiles no corroborados, triple-gateado).

## La fusión audio↔toques (la palanca grande contra el ~24%)

`touch_audio_fusion.fuse_audio_touches()` — diseñada por un panel multi-lente (precisión /
recall / robustez-offset). **La llave maestra es el offset**: nada se confirma ni recupera si
los relojes de audio y video no se alinean con confianza.

1. Estima+valida un **offset global** (correlación cruzada densa de |aceleración| ⟷ tren de
   onsets, validada por z-score/prominencia, con la mediana-de-deltas como control + MAD).
2. Si **no es inequívoco** → sólo añade `contact_confidence` base + diagnóstico (≈hoy).
3. Si es fiable → corrobora cada toque 1-a-1 en ventana asimétrica (`tol_pre>tol_post`: el
   backtrack de librosa adelanta el onset). Re-scoring: boost si confirmado, atenuación suave si no.
4. Recall opt-in: onsets fuertes sin toque visual → toques `audio_recovered` (oclusión).
5. Descarte opt-in y triple-gateado.

Todo **aditivo** (claves nuevas: `contact_confidence`, `audio_confirmed`, `audio_offset_frames`,
`source`…), preserva sort-by-frame, nunca rompe `touches[]`.

**Validación controlada (`.venv`, flujo real):** sobre un scouting sintético con onsets
inyectados a offset −3 frames, la fusión **detectó el offset exacto** (−3f / −0.1s), `reliable=True`
vía xcorr (peak_z 1.91), **5/5 toques confirmados**, re-scoring coherente (confirmados ~0.75,
recuperados débiles ~0.1), y passthrough idéntico con `enable=False`/sin-audio.

## Validación de audio con footage real (2026-06-28, RESUELTO)
Vía `scripts/ephemeral_validate.py` (harness efímero: baja de Drive, borra el mp4 tras
extraer audio, `try/finally` garantiza el borrado; `--keep-audio`/`--wav-path` para iterar
sin re-bajar). Sobre un partido real (`20260619`, 4.2 min):
- **Golpes:** 48 detectados, agrupados en clusters tipo-rally (no ruido) — el insumo de la fusión.
- **Silbato:** **PANNs/AudioSet NO reconoce el silbato deportivo** (max_score 0.11). Resuelto con un
  **detector por TONO** (DSP, sin red): energía de banda z-scoreada con baseline robusto mediana/MAD
  + planitud espectral + estabilidad de frecuencia (descarta chirridos de zapatilla) + **auto-banda**
  (se calibra al cluster de frecuencia del silbato presente). Resultado: **8 silbatos consistentes**
  a 3493 Hz → **4 rallies**. `audio_events.analyze(whistle_method='tone')` es el default.

## Auto-banda robusta a distribuciones bimodales (2026-06-30, 2º partido)
Validado sobre un 2º partido (`1ZNDvTn…`, 20 min) la auto-banda daba **0 silbatos**: el centro se
calculaba como **media ponderada** de los candidatos y, con una distribución **bimodal** (voces
agudas ~2 kHz + silbato ~4 kHz), la media caía en el **valle vacío** entre clusters (3178 Hz) y
descartaba TODO. Fix: el centro ahora es el **cluster más denso (moda)** vía mean-shift de un paso
(candidato con más vecinos en ±`auto_band_hz`, refinado con media ponderada por estabilidad DENTRO
del cluster). Resultado tras el fix: **42 silbatos** a ~4040 Hz → **21 rallies** (68 candidatos → 42;
el cluster de voces ~2 kHz correctamente excluido). El silbato de este partido es más agudo (~4.1 kHz)
que el del `20260619` (3493 Hz): la auto-banda ahora se adapta a cada partido sin tocar parámetros.

## Estado del entorno (instalado esta sesión)
- ✅ Deps de audio en `.venv`: `librosa`, `soundfile`, `torchlibrosa`, `panns-inference` (con
  `--no-deps` para no tocar torch 2.12.1+cpu). CSV de labels AudioSet + checkpoint CNN14 (327 MB)
  pre-descargados a `~/panns_data/` con curl (panns usa `wget`, ausente en Windows).
- ✅ `ffmpeg` 8.1.2 vía winget. `audio_events._ffmpeg_bin()` lo auto-localiza (winget no deja
  shim en PATH hasta reiniciar la shell).

## Lo que FALTA (honesto) — bloqueado por datos solo-locales
**No hay video ni `scouting_data.json` en disco** (solo `touch_gt.json` de 1 clip `wa0006_30s.mp4`
sin su video/scouting — datos solo-locales aún no restaurados del backup). Por eso la validación
NUMÉRICA con footage real está bloqueada. Todo lo demás está hecho y verificado con smokes/
fixtures sintéticas en el flujo real. Falta, cuando restaures los clips:

1. **A/B con GT** de cada palanca: `--inpaint` (¿los toques eliminados eran falsos?), fusión
   (¿sube precisión sin perder recall?), re-correr `run_ab` del cabezal con ≥2 clips etiquetados.
2. **Calibración de umbrales de audio** con audio real: el silbato ya está ✅ (auto-banda robusta a
   bimodalidad, validada en 2 partidos a 3.5 y 4.1 kHz — ver sección arriba). Queda la robustez del
   onset del golpe ante tonos sostenidos (la validación sintética mostró que los onsets se
   confunden con tonos largos → posible filtro de banda del "pock"); 327 golpes en el 2º partido sin
   GT para confirmar cuántos son reales.
3. **Restaurar** `wa0006_30s.mp4` + roster/calibraciones del backup para cerrar el lazo.

## Candidatos evaluados pero NO integrados (diferidos)
- **SAHI teselado** sobre el heatmap del balón (requiere tocar `ball_vballnet.py`; más invasivo).
- **BlurBall blur-center labeling** (robable al etiquetar `ball.csv`).
- **BST feature-engineering** (pose⊕balón⊕cancha para enriquecer el vector del cabezal).
- **VNL-STES dataset** — oro para EVALUAR el cabezal (6.137 eventos de voleibol; revisar licencia).
- Rechazados por hardware/dominio: WASB-HRNet, DeepSport/BallSeg, MonoTrack, T-DEED, COMEDIAN (GPU/broadcast).

## Referencias (repos canibalizados)
- InpaintNet: github.com/qaz812345/TrackNetV3 (MIT)
- MS-TCN/MS-TCN++: arXiv:1903.01945, arXiv:2006.09220 · ASFormer: github.com/ChinaYi/ASFormer (MIT)
- Bootstrap de labels: TimestampActionSeg, arXiv:2103.06669
- PANNs: github.com/qiuqiangkong/panns_inference (Apache-2.0) · librosa (ISC/BSD)
