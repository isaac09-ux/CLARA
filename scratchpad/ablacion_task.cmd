@echo off
cd /d C:\Users\isaac\CLARA
echo === ABLACION %date% %time% === >> scratchpad\ablacion.log
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\ablacion_corrupciones.py >> scratchpad\ablacion.log 2>&1
echo === ABLACION FIN %date% %time% === >> scratchpad\ablacion.log
