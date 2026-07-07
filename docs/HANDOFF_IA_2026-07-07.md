# HANDOFF — CLARA + LUCIA para análisis o continuación por otra IA

> Documento autocontenido (2026-07-07). Si eres una IA retomando este
> proyecto: lee esto completo antes de tocar nada. Complementos:
> `docs/RESUME_2026-07-07.md` (recetas operativas) y `docs/OPTIMIZACIONES.md`
> (perf con números). Dueño: Isaac (club de voleibol "Las Chispas",
> Chihuahua; escribe en español — responde SIEMPRE en español).

## 1. Qué son los sistemas

**CLARA** (`C:\Users\isaac\CLARA`, GitHub isaac09-ux/CLARA) — visión por
computadora que convierte VIDEO de partido en DATOS estructurados:

    video → aduana HDR→SDR → YOLO26+ByteTrack (personas) → homografía de
    cancha (cal por líneas de color / MIRA manual) → zonas FIVB → VballNet
    (balón) → OCR dorsales (PARSeq→GLM) → touch_machine (toques FIVB) →
    scouting_data_enriched.json

**LUCIA** (`C:\Users\isaac\LUCIA`, GitHub isaac09-ux/Lucia) — memoria
longitudinal + razonamiento sobre esos datos:

    scouting_data_enriched.json → ingest_rival_match → lucia.db (SQLite) →
    motor determinista (compute_facts) → agente tool-calling (query.py ask)
    sobre LM Studio local

**FRONTERA DURA (no negociable):** Python calcula TODOS los números; el LLM
solo elige herramientas y narra. Las recetas multi-paso van como herramientas
compuestas (p.ej. `perfil_equipo_rival`) porque los LLMs chicos no encadenan.

## 2. Estado de los datos (2026-07-07)

`lucia.db` contiene el torneo ISSSTE 2026-07-05 completo (5 videos, 4
oponentes, our_side='B' = ningún equipo propio en cancha):

| Oponente | Partidos | Dorsales | Señales clave |
|---|---|---|---|
| ABA Tokio (★fuerte) | 1 | 1,4,5,9,16,99 | #99 dominancia 1.00; identidad con cobertura PARCIAL (pase offline) |
| ABA Kyoto | **2** | 11 dorsales | #2 y #21 con TRAYECTORIA de 2 partidos (primera longitudinal del sistema); p2 etiquetado por evidencia, veto de Isaac pendiente |
| Athenas | 1 | 9 dorsales | **#10 = eje total: 115 toques, 3.4 km** (triple que el resto junto) |
| GoldenCUU | 1 | 8 dorsales | carga repartida #4/#1; zonas 5 y 3 frías |

Cada rival tiene: minutos, distancia, velocidad, zonas dominantes, toques con
desglose FIVB (migrate_v3), crudo lossless. Entregable humano:
`CLARA/out/torneo_2026-07-05/` (REPORTE.md = hallazgos de coach).

## 3. Cómo operar

```bash
# Consultas deterministas (sin LLM):
cd C:\Users\isaac\LUCIA
python query.py --db lucia.db rival "Athenas"        # dorsales
python query.py --db lucia.db rival "ABA Kyoto" 2    # trayectoria
# Agente (requiere LM Studio en localhost:1234 con Nemotron cargado):
python query.py --db lucia.db ask "¿quién carga la ofensiva de X?"
# Nuevo video → run completo (CLARA, desacoplado, con palancas):
.\scratchpad\lanzar_run_optimizado.ps1 data/videos/<video>_sdr.mp4 out/scout_<id> [-TrackCourt]
# Ingesta del resultado:
python -c "from lucia.store import connect, ingest_rival_match; ingest_rival_match(connect('lucia.db'), '<enriched.json>', '<fecha>', '<Equipo>', our_side='B', video='<id>')"
```

Reglas de entorno: runs largos SIEMPRE desacoplados (el harness mata fondos
>3.5h); progreso en `out/<run>/progress.json`; UN modelo a la vez en LM
Studio (Nemotron=agente, Gemma=juez visual — avisar a Isaac para cargarla);
videos HDR10 → usar los proxies `*_sdr.mp4` (la aduana lo hace sola).

## 4. Qué sigue (priorizado)

1. **Confirmar con Isaac** la etiqueta "ABA Kyoto p2" del video 115746
   (evidencia: #2 y #21 repiten perfil; reversible con replace=True).
2. **Re-runs de mejora** con `lanzar_run_optimizado.ps1`: Tokio y Kyoto-p1
   (identificación en línea, hoy cobertura parcial de toques por dorsal) y
   Athenas/GoldenCUU a imgsz 960 (cobertura 5.0/4.0 de 6 jugadoras — regla:
   bbox mediana <220px → 960).
3. **PR #67 abierto**: correr `scratchpad/test_ppocr_vs_cascade.py` con CPU
   libre — si PP-OCRv5 es consistente por track, puede reemplazar la cascada
   (GLM hoy carga el 95% del costo OCR).
4. **GLM→Vulkan/GGUF** en LM Studio (con Isaac): la palanca grande del OCR.
5. Careo formal Nemotron vs Gemma con preguntas de coach reales.
6. Análisis pendientes con los datos ya existentes: mapas de calor por
   jugadora clave (#10 Athenas, #99 Tokio), patrones de rally
   (touch_rallies), audio (golpes/silbatos — NO sirve para ASR).

## 5. Trampas conocidas (no re-aprender con sangre)

- `pip install -r requirements.txt` ROMPE onnxruntime-directml (receta de
  reinstalación en el propio requirements.txt).
- El gate de calibración es tautológico con 4 puntos; el QC VISUAL con zoom
  es obligatorio. Cancha ISSSTE: vóley=AMARILLO, basket=blanco, la central
  blanca bajo la red es el ancla, la cuerda tensora y los reflejos engañan.
- imgsz 640 solo con jugadoras grandes en frame (>220px de bbox mediana).
- Nemotron 4B: no pedir cadenas de 2+ herramientas con 2 argumentos; darle
  herramientas compuestas.
- Consolas Windows cp1252 revientan con emoji en prints.
- Filosofía de perf: el hardware chico es el MICROSCOPIO — medir antes/
  después, documentar también los hallazgos negativos en OPTIMIZACIONES.md.
- Seguridad: PC formateada por RAT ~2026-06 — no confiar en credenciales
  viejas; hay un token HF pendiente de revocar por Isaac.
