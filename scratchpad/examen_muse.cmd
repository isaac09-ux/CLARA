@echo off
REM Examen R2 de muse-spark-1.2 (Meta Model API, key directa de Isaac).
REM Primer candidato VIDEO+AUDIO; hoy se examina en FRAMES como todos
REM (mismas 22+ ventanas humanas, mismo contrato v3hd) para que la
REM comparacion con la tabla vigente sea pareja. El careo con AUDIO
REM viene despues, solo si gana silla aqui.
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set CAREO_BASE_URL=https://api.meta.ai/v1
set CAREO_API_KEY=%META_API_KEY%
set CAREO_V3=1
set CAREO_N_FRAMES=12
set CAREO_SCALE=960
set CAREO_FRAMES_DIR=frames_careo_v2
set CAREO_TAG=v3hd
set LOG=scratchpad\examen_muse.log
echo === EXAMEN MUSE %date% %time% === >> %LOG%
".venv\Scripts\python.exe" scratchpad\careo_grok_frames.py muse-spark-1.2 >> %LOG% 2>&1
".venv\Scripts\python.exe" scratchpad\verdad_final_y_rescore.py v3hd >> %LOG% 2>&1
echo === FIN %date% %time% === >> %LOG%
