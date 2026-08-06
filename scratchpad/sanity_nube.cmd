@echo off
REM Sanity Empleo A por la NUBE (OpenRouter). Arg 1 = model id.
REM La local (LM Studio, Q4) sigue corriendo en paralelo: correr ambas
REM mide cuanto cuesta la cuantizacion Q4 en este mismo examen.
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set SANITY_URL=https://openrouter.ai/api/v1/chat/completions
set SANITY_KEY=$OPENROUTER_API_KEY
REM 8000: qwen3.5-9b gasta ~1700-2500 tokens PENSANDO antes de contestar.
REM Se cobra lo consumido, no el techo: subirlo no cuesta, asfixiarlo si.
set SANITY_MAXTOK=8000
set LOG=scratchpad\sanity_nube_%2.log
echo === SANITY NUBE %1 %date% %time% === >> %LOG%
".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py %1 >> %LOG% 2>&1
echo === FIN %date% %time% === >> %LOG%
