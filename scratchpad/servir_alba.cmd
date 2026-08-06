@echo off
REM Sirve ALBA v1 = gemma-4-12b-qat-Q4_0 + el LoRA entrenado en Colab,
REM via el llama-server que ya trae LM Studio. Puerto 1235 para no
REM pelearse con LM Studio (1234).
REM
REM El adapter_config dice base 'gemma-4-12B-it-qat-q4_0-unquantized' y
REM el GGUF que usamos es el QAT-Q4_0: misma cuantizacion, que es lo mas
REM cerca que se puede estar sin rehacer el merge en bf16 (24 GB, no
REM caben en esta lap).
set LM=C:\Users\isaac\.lmstudio
set SRV=%LM%\extensions\backends\llama.cpp-win-x86_64-avx2-2.23.1\llama-server.exe
set MDL=%LM%\models\lmstudio-community\gemma-4-12B-it-QAT-GGUF\gemma-4-12B-it-QAT-Q4_0.gguf
set MMP=%LM%\models\lmstudio-community\gemma-4-12B-it-QAT-GGUF\mmproj-gemma-4-12B-it-QAT-BF16.gguf
set LORA=C:\Users\isaac\CLARA\modelos\alba_v1_lora_f16.gguf
set LOG=C:\Users\isaac\CLARA\scratchpad\alba_server.log
REM sin --lora = el BASE por el mismo camino (control pareado honesto)
if "%1"=="base" (
  set LORA_ARG=
  set ALIAS=base-v1
  set LOG=C:\Users\isaac\CLARA\scratchpad\base_server.log
) else (
  set LORA_ARG=--lora "%LORA%"
  set ALIAS=alba-v1
)
echo === %ALIAS% %date% %time% === > "%LOG%"
"%SRV%" -m "%MDL%" --mmproj "%MMP%" %LORA_ARG% --port 1235 -c 8192 --alias %ALIAS% -t 5 >> "%LOG%" 2>&1
