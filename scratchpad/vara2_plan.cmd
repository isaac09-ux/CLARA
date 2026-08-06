@echo off
REM Examen sobre la vara grande usando el PLAN QUE ISAAC YA PAGA (Aliyun,
REM cuota fija). Costo marginal cero. Arg 1 = model id, arg 2 = slug.
REM
REM SANITY_RAZONA=1 a proposito: NO para que piense, sino para que el
REM script no inyecte campos extra (chat_template_kwargs / reasoning) que
REM el compatible-mode de Aliyun podria rechazar. deepseek-v4-flash
REM contesta directo de todos modos (8.6 s medidos).
cd /d C:\Users\isaac\CLARA
set PYTHONIOENCODING=utf-8
set SANITY_URL=https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/chat/completions
set SANITY_KEY=$QWEN_API_KEY
set SANITY_SEMILLAS=semillas_acuerdo_v2.jsonl
set SANITY_MAXTOK=4000
set SANITY_RAZONA=1
set LOG=scratchpad\vara2_%2.log
echo === VARA2 PLAN %1 %date% %time% === >> %LOG%
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py %1 >> %LOG% 2>&1
echo === FIN %date% %time% === >> %LOG%

