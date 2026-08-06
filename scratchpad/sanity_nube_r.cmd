@echo off
REM Sanity Empleo A por la nube CON pensamiento extendido. Arg 1 = model id,
REM arg 2 = slug de log. El careo amordazado (sanity_nube.cmd) mostro que
REM apagar el razonamiento le cuesta a qwen3.5-9b 0.37 puntos de F1: los
REM MoE hay que juzgarlos pensando o no se les esta midiendo lo que son.
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set SANITY_URL=https://openrouter.ai/api/v1/chat/completions
set SANITY_KEY=$OPENROUTER_API_KEY
set SANITY_RAZONA=1
set SANITY_MAXTOK=12000
set LOG=scratchpad\sanity_nube_%2_r.log
echo === SANITY NUBE-RAZONA %1 %date% %time% === >> %LOG%
".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py %1 >> %LOG% 2>&1
echo === FIN %date% %time% === >> %LOG%
