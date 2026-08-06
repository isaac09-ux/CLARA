@echo off
cd /d C:\Users\isaac\CLARA
echo === DESCARGA BASE %date% %time% === >> scratchpad\descarga_base.log
.venv\Scripts\hf.exe download unsloth/gemma-4-12B-it-qat-q4_0-unquantized --local-dir modelos\gemma-4-12b-base-bf16 >> scratchpad\descarga_base.log 2>&1
echo === DESCARGA FIN %date% %time% === >> scratchpad\descarga_base.log
