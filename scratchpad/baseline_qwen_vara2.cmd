@echo off
REM BASELINE de la nueva base de Alba: qwen3.5-9b contestando DIRECTO
REM (sin pensamiento) sobre la vara grande, 301 ventanas con 83 play.
REM
REM Por que amordazado y no razonando: Alba tiene que ser un FILTRO que
REM pasa miles de ventanas. Razonando, qwen tarda 346 s -> 29 h para la
REM vara entera y 83 h para la cosecha. El numero honesto contra el que
REM se juzga el fine-tune es el que se puede desplegar, no el mejor.
REM
REM Referencia en la vara chica: razonando F1 0.79 / amordazado 0.44.
REM El trabajo de Alba v3 es meter en los pesos lo que hoy saca pensando.
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set SANITY_SEMILLAS=semillas_acuerdo_v2.jsonl
set SANITY_MAXTOK=600
echo === BASELINE qwen3.5-9b DIRECTO %date% %time% === >> scratchpad\baseline_qwen.log
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py "qwen3.5-9b-ud" >> scratchpad\baseline_qwen.log 2>&1
echo === FIN %date% %time% === >> scratchpad\baseline_qwen.log
