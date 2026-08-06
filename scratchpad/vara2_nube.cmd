@echo off
REM Careo de bases sobre la VARA GRANDE (301 ventanas, 83 play).
REM Arg 1 = model id, arg 2 = slug de log.
REM Solo candidatos DESPLEGABLES: un 31B denso puntua bonito pero toca
REM 17 GB por token -> ~1 tok/s aun con doble canal. No es candidato.
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set SANITY_URL=https://openrouter.ai/api/v1/chat/completions
set SANITY_KEY=$OPENROUTER_API_KEY
set SANITY_SEMILLAS=semillas_acuerdo_v2.jsonl
set SANITY_MAXTOK=2000
set LOG=scratchpad\vara2_%2.log
echo === VARA2 %1 %date% %time% === >> %LOG%
".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py %1 >> %LOG% 2>&1
echo === FIN %date% %time% === >> %LOG%
