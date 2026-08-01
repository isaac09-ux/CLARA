@echo off
cd /d C:\Users\isaac\CLARA
set CAREO_API_KEY=lmstudio
set CAREO_BASE_URL=http://localhost:1234/v1
set CAREO_V3=1
set CAREO_TAG=local1056
set CAREO_FRAMES_DIR=frames_careo_1056
set CAREO_TEMP=1.0
set CAREO_TIMEOUT=1800
echo === BATERIA LOCAL %date% %time% === >> scratchpad\bateria_local.log
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\careo_grok_frames.py "qwen3-vl-8b-instruct-ud" >> scratchpad\bateria_local.log 2>&1
echo === BATERIA COMPLETA %date% %time% === >> scratchpad\bateria_local.log
