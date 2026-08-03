@echo off
rem Cosecha de frames de las 870 ventanas rescatadas (vista "detras").
rem Manifiesto y destino APARTE del corpus congelado de la ola.
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set COSECHA_MANIFIESTO=C:\Users\isaac\CLARA\scratchpad\manifiesto_cosecha.jsonl
set COSECHA_DESTINO=C:\Users\isaac\CLARA\dataset_gemma\frames_cosecha
echo === COSECHA RESCATE %date% %time% === >> scratchpad\cosecha_rescate.log
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\cosecha_frames.py >> scratchpad\cosecha_rescate.log 2>&1
echo === COSECHA FIN %date% %time% === >> scratchpad\cosecha_rescate.log
