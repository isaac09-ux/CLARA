@echo off
cd /d C:\Users\isaac\CLARA
echo === EXPORT ALBA %date% %time% === >> scratchpad\export_alba.log
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\exportar_colab_alba.py >> scratchpad\export_alba.log 2>&1
echo === EXPORT FIN %date% %time% === >> scratchpad\export_alba.log
