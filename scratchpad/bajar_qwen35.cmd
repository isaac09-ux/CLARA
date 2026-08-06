@echo off
rem QWEN3.5-9B por curl: el backend xet de hf.exe da 0.02 MB/s en esta
rem maquina (medido 2026-08-02); curl da 3-10 MB/s. -C - reanuda.
cd /d C:\Users\isaac\CLARA
if not exist modelos\qwen35-9b mkdir modelos\qwen35-9b
echo === CURL QWEN3.5 %date% %time% === >> scratchpad\qwen35.log
curl -sL -C - --retry 8 --retry-delay 15 -o modelos\qwen35-9b\Qwen3.5-9B-UD-Q4_K_XL.gguf "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-UD-Q4_K_XL.gguf"
echo modelo listo %date% %time% >> scratchpad\qwen35.log
curl -sL -C - --retry 8 --retry-delay 15 -o modelos\qwen35-9b\mmproj-BF16.gguf "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/mmproj-BF16.gguf"
echo === DESCARGA FIN %date% %time% === >> scratchpad\qwen35.log
