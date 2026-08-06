@echo off
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
echo === SANITY QWEN3.5 %date% %time% === >> scratchpad\sanity_qwen35.log
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py "qwen3.5-9b-ud" >> scratchpad\sanity_qwen35.log 2>&1
echo === SANITY FIN %date% %time% === >> scratchpad\sanity_qwen35.log
