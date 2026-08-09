@echo off
REM Examen por FRAMES sobre la bateria congelada de 22, via el Token Plan
REM de Aliyun (cuota fija, costo marginal $0). Misma config v3hd que el
REM resto del establo (12 frames @ 960, frames_careo_v2) para que los
REM careo_frames_*_v3hd.json salgan COMPARABLES.
REM   arg 1 = model id (p.ej. qwen3.7-plus | deepseek-v4-flash-0731)
REM   arg 2 = slug de log
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set CAREO_BASE_URL=https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
set CAREO_API_KEY=%QWEN_API_KEY%
set CAREO_V3=1
set CAREO_N_FRAMES=12
set CAREO_SCALE=960
set CAREO_FRAMES_DIR=frames_careo_v2
set CAREO_TAG=v3hd
set CAREO_TIMEOUT=300
set LOG=scratchpad\examen_tp_%2.log
echo === EXAMEN TOKENPLAN %1 %date% %time% === >> %LOG%
".venv\Scripts\python.exe" scratchpad\careo_grok_frames.py %1 >> %LOG% 2>&1
echo === FIN %date% %time% === >> %LOG%
