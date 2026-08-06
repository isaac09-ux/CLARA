@echo off
REM El TITULAR (gemma-4-12b-qat, base actual de Alba) sobre la vara
REM grande. A ~183 s por ventana son ~15 h: corre de noche, BelowNormal.
REM Es el numero mas decisivo que falta: en la vara chica dio F1 0.48 con
REM solo 12 ventanas play, y eso pudo ser ruido de muestra.
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set SANITY_SEMILLAS=semillas_acuerdo_v2.jsonl
set SANITY_MAXTOK=2000
echo === VARA2 LOCAL %1 %date% %time% === >> scratchpad\vara2_local.log
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py %1 >> scratchpad\vara2_local.log 2>&1
echo === FIN %date% %time% === >> scratchpad\vara2_local.log
