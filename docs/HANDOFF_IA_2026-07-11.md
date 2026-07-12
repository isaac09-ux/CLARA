# HANDOFF — CLARA + LUCIA para análisis o continuación por otra IA

> Documento autocontenido (2026-07-11). Si eres una IA retomando este
> proyecto: lee esto completo antes de tocar nada. Complementos:
> `docs/RESUME_2026-07-07.md` (recetas operativas + pendientes),
> `docs/OPTIMIZACIONES.md` (perf con números, negativos incluidos).
> Dueño: Isaac (club de voleibol "Las Chispas", Chihuahua; escribe en
> español — responde SIEMPRE en español).
> Sustituye a `HANDOFF_IA_2026-07-07.md` (que nació stale a los 23 minutos;
> por eso el §4 de este trae sello de caducidad).

## 1. Qué son los sistemas

**CLARA** (`C:\Users\isaac\CLARA`, GitHub isaac09-ux/CLARA) — visión por
computadora que convierte VIDEO de partido en DATOS estructurados:

    video → aduana HDR→SDR → YOLO26+ByteTrack (personas) → homografía de
    cancha (cal por líneas de color / MIRA manual) → zonas FIVB → VballNet
    (balón) → OCR dorsales (cascada PARSeq→GLM) → touch_machine (toques
    FIVB) → pose en toques (RTMPose) → scouting_data_enriched.json

**LUCIA** (`C:\Users\isaac\LUCIA`, GitHub isaac09-ux/Lucia) — memoria
longitudinal + razonamiento sobre esos datos:

    enriched.json → bandeja (inbox/watcher/bautizo UI) → lucia.db (SQLite)
    → motor determinista (compute_facts, METRIC_KINDS, portón Valeria)
    → agente tool-calling (query.py ask) con MiMo v2.5 CLOUD por default
    → guardrail numérico FAIL-CLOSED + reclamos anclados + juez

**FRONTERA DURA (no negociable):** Python calcula TODOS los números; el LLM
solo elige herramientas y narra citando. Cambios desde el handoff anterior
(todos mergeados, LUCIA PRs #27-#38): portón de exposición en el camino real,
narración fail-closed (número huérfano → rechazo), deltas pre-cocinados
autodescriptivos con registro de clase (`METRIC_KINDS`), proveniencia
estampada en cada narración, fallback cloud→local como opt-in explícito,
juez de reclamos con anclas legales calibrado con 10 fallos de Isaac.

## 2. Estado de los datos

`lucia.db`: torneo ISSSTE 2026-07-05 completo (5 videos, 4 oponentes: ABA
Tokio, ABA Kyoto ×2 —#2/#21 con trayectoria longitudinal—, Athenas,
GoldenCUU). Detalle y señales clave: tabla del §2 de
`HANDOFF_IA_2026-07-07.md` (sigue válida para el estado de datos).

Re-runs a imgsz 960 EXISTEN para los 4 videos (`out/scout_*_v2/`). La
comparativa medida de GoldenCUU vive en
`out/scout_113312_v2/comparativa_v1v2.json` y dejó una PREGUNTA ABIERTA
(§4.3). Entregable humano: `out/torneo_2026-07-05/` (REPORTE.md).

## 3. Cómo operar

```bash
# Consultas deterministas (sin LLM):
cd C:\Users\isaac\LUCIA
python query.py --db lucia.db rival "Athenas"        # dorsales
python query.py --db lucia.db rival "ABA Kyoto" 2    # trayectoria
python query.py --db lucia.db plan "ABA Kyoto"       # plan de partido (Minerva)
python query.py --db lucia.db salud                  # monitora (drift/snapshots)
# Agente (MiMo cloud si LUCIA_LLM_API_KEY está en el entorno; si no, local):
python query.py --db lucia.db ask "¿quién carga la ofensiva de X?"
# Nuevo video → run completo (CLARA, desacoplado, con palancas):
.\scratchpad\lanzar_run_optimizado.ps1 data/videos/<video>_sdr.mp4 out/scout_<id> [-TrackCourt]
# Ingesta: la bandeja la hace sola (watcher c/10 min + UI de bautizo en
# localhost:8765); manual:
python -c "from lucia.store import connect, ingest_rival_match; ingest_rival_match(connect('lucia.db'), '<enriched.json>', '<fecha>', '<Equipo>', our_side='B', video='<id>')"
```

Reglas de entorno: runs largos SIEMPRE desacoplados (el harness mata fondos
>3.5h); progreso en `out/<run>/progress.json`; no solapar post-proceso GLM
con el arranque de otro run (3 cargas GLM simultáneas mataron un run por
RAM); videos HDR10 → proxies `*_sdr.mp4`; NUNCA hardcodear API keys (van
por env: `LUCIA_LLM_API_KEY` etc.).

## 4. Qué sigue (priorizado)

> Verificado contra el repo el 2026-07-11. HEAD = b7a4f4a.
> Si `git rev-parse --short HEAD` ≠ ese hash, este §4 NO es confiable como
> lista de pendientes. Antes de proponer trabajo:
> `git log --oneline b7a4f4a..HEAD`.

1. **Confirmar con Isaac** la etiqueta "ABA Kyoto p2" del video 115746
   (evidencia: #2 y #21 repiten perfil; reversible con replace=True).

2. **OCR de dorsales: DOS palancas vivas, y se MULTIPLICAN** (no son
   alternativas). El motivo de fondo, medido en
   `out/scout_134010/ppocr_ab_test.json` (90 crops, 10 tracks): PARSeq
   acepta 5/90 a conf≥0.85 (5.6%; al umbral de producción 0.75 son 15/90)
   → ~94% de crops escalan a GLM, que a 2,634 ms/crop vs 49 ms de PARSeq
   carga ~98% del tiempo de OCR de esa muestra.

   **(a) GLM más barato por llamada** → Vulkan/GGUF en LM Studio
   (~3-5x estimado). Cero intentos hasta hoy.

   **(b) GLM llamado menos veces** → presupuesto de crops por track /
   regla de paro. Cero intentos. Estado REAL de producción
   (`src/jersey_id.py`): tope `max_obs_per_track=30` lecturas PARSeq y
   `max_strong_per_track=12` escaladas GLM por track; NO existe regla de
   paro — la urna solo cierra en `resolve()` al final. Lo que dice el dato
   (mismo JSON, offline, cero GPU):
   - t8 (9 crops GLM): la mayoría del '44' correcto (4/9) se alcanza
     hasta el crop 8-9, y los crops engañosos van AL INICIO con la conf
     más alta ('26' conf 1.00, '266' conf 0.98; los '44' corren
     0.753-0.998). **La confianza por crop de GLM NO es discriminador** —
     cualquier regla de paro tiene que ser por ACUERDO ENTRE CROPS.
   - Simulación de paro por k lecturas GLM consecutivas idénticas sobre
     los 10 tracks: k=2 ahorra 31% de llamadas pero VOLTEA 3/10
     veredictos (t8 caería en '266'); k=3 ahorra 7% con 0 veredictos
     cambiados. El paro seguro existe pero su ahorro es marginal en esta
     muestra: la ganancia real de (b) está en presupuestar/ordenar los
     crops por legibilidad antes de gastar GLM, no en cortar la cola.

3. **PREGUNTA ABIERTA — regresión de identidad a 960** (no investigada a
   propósito, registrada en `docs/RESUME_2026-07-07.md` §Pregunta abierta):
   GoldenCUU (113312) a 960 sube balón 27.6→32.3 y cobertura 4.0→4.7 pero
   n_dorsales BAJA 8→6 (`out/scout_113312_v2/comparativa_v1v2.json`).
   Hipótesis puente con el 5.6% de PARSeq: legibilidad de crops
   (resolución/blur/oclusión) como causa común, no calidad del motor OCR.

4. **Toques suaves**: el detector por aceleración está SESGADO a contactos
   duros (colocadas invisibles — hallazgo techo VANESA 4%→16%); destaparlo
   pide fusión de audio (golpes) o deflexión de trayectoria del balón.

5. **Conectar la biomecánica verificada** (pose en toques + aduana de
   identidad OSNet) como anclas legales de LUCIA (hoy el vocabulario del
   juez es el que el motor deriva sin pose).

6. **Careo formal por % de reclamos causales anclados** entre proveedores
   (MiMo / NVIDIA Nemotron Ultra / Nemotron local) — la métrica ya existe
   (`lucia/reclamos.py`), falta correr el careo.

## 5. Trampas conocidas (no re-aprender con sangre)

- `pip install -r requirements.txt` ROMPE onnxruntime-directml (receta de
  reinstalación en el propio requirements.txt).
- El gate de calibración es tautológico con 4 puntos; QC VISUAL con zoom
  obligatorio. Cancha ISSSTE: vóley=AMARILLO, la central blanca bajo la red
  es el ancla; cuerda tensora y reflejos engañan.
- imgsz 640 solo con bbox mediana >220px; tilt alto → 960 (pero ver §4.3:
  960 puede costar dorsales).
- Solape de dorsales con kits iguales NO es evidencia de identidad (el
  etiquetado 094531 casi se va a Kyoto siendo Athenas).
- Consolas Windows cp1252 revientan con emoji/acentos en prints
  (`PYTHONIOENCODING=utf-8`).
- `setx` no llega a shells ya vivas: env inline en el comando o shell nueva.
- Los tests de LUCIA NO deben tocar los ledgers reales (conftest los manda
  a tmp) ni llamar LLMs reales (`LUCIA_JUEZ=off`, backend local en tests).
- Filosofía de perf: hardware chico = MICROSCOPIO — medir antes/después y
  documentar también los negativos en OPTIMIZACIONES.md.
- Seguridad: PC formateada por RAT ~2026-06 — no confiar en credenciales
  viejas; token HF pendiente de revocar; 3 API keys de prueba pasaron por
  chat y son ROTABLES (Ollama cloud, MiMo, NVIDIA) — futuras keys por
  `setx`, jamás por chat ni hardcodeadas.
