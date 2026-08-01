@echo off
cd /d C:\Users\isaac\CLARA
echo === SONDA TOPK CEL %date% %time% === >> scratchpad\sonda_topk.log
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\sonda_topk_cel.py >> scratchpad\sonda_topk.log 2>&1
echo === SONDA COMPLETA %date% %time% === >> scratchpad\sonda_topk.log
