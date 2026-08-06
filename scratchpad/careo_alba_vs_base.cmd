@echo off
REM ¿El fine-tune sirvio? Alba v1 contra SU PROPIO base, mismas ventanas,
REM mismo GGUF, mismo llama-server, mismo prompt. Lo UNICO que cambia
REM entre los dos brazos es la bandera --lora. No hay careo mas limpio.
REM
REM 100 ventanas de la vara grande a ~185 s = ~5 h por brazo. Corre de
REM noche, en serie (no caben dos modelos de 7 GB en 15 GB de RAM).
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set SANITY_URL=http://localhost:1235/v1/chat/completions
set SANITY_SEMILLAS=semillas_acuerdo_v2.jsonl
set SANITY_MAXTOK=2000
set N=100
set LOG=scratchpad\careo_alba.log

echo === BRAZO ALBA (con LoRA) %date% %time% === >> %LOG%
start "" /b cmd /c scratchpad\servir_alba.cmd
REM el modelo tarda ~2 min en cargar desde disco
ping -n 150 127.0.0.1 > nul
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py "alba-v1" --limit %N% >> %LOG% 2>&1
taskkill /f /im llama-server.exe > nul 2>&1
ping -n 20 127.0.0.1 > nul

echo === BRAZO BASE (sin LoRA) %date% %time% === >> %LOG%
start "" /b cmd /c scratchpad\servir_alba.cmd base
ping -n 150 127.0.0.1 > nul
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py "base-v1" --limit %N% >> %LOG% 2>&1
taskkill /f /im llama-server.exe > nul 2>&1

echo === CAREO TERMINADO %date% %time% === >> %LOG%
