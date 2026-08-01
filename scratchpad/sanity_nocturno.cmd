@echo off
cd /d C:\Users\isaac\CLARA
echo === SANITY NOCTURNO %date% %time% === >> scratchpad\sanity_nocturno.log
rem a prueba de reinicio: levantar el server de LM Studio si esta caido
"%USERPROFILE%\.lmstudio\bin\lms.exe" server start >> scratchpad\sanity_nocturno.log 2>&1
timeout /t 20 /nobreak > nul
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py "qwen3-vl-8b-instruct-ud" >> scratchpad\sanity_nocturno.log 2>&1
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py "gemma-4-12b-it-qat-ud" >> scratchpad\sanity_nocturno.log 2>&1
rem head-to-head: bateria de 22 @1056 sobre qwen local (vs 12/22 de 26b API)
set CAREO_API_KEY=lmstudio
set CAREO_BASE_URL=http://localhost:1234/v1
set CAREO_V3=1
set CAREO_TAG=local1056
set CAREO_FRAMES_DIR=frames_careo_1056
set CAREO_TEMP=1.0
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\careo_grok_frames.py "qwen3-vl-8b-instruct-ud" >> scratchpad\sanity_nocturno.log 2>&1
echo === SANITY COMPLETO %date% %time% === >> scratchpad\sanity_nocturno.log
