@echo off
rem === COLA NOCTURNA 2026-08-03 ===
rem 1) rescate de segA y segB con cal permisiva (cosecha en pixeles)
rem 2) sanity Empleo A de Qwen3.5-9B (93 ventanas de consenso)
rem Todo BelowNormal y secuencial para no pelearse la CPU.
cd /d C:\Users\isaac\CLARA
set OMP_NUM_THREADS=8
set MKL_NUM_THREADS=8
set CLARA_CPU_THREADS=8
set PYTHONIOENCODING=utf-8

echo === COLA NOCTURNA %date% %time% === >> scratchpad\cola_noche.log

echo --- segA (cosecha) %time% --- >> scratchpad\cola_noche.log
start "" /b /wait /belownormal ".venv\Scripts\python.exe" src\clara.py "data\videos\20260721_kioto_vs_hormigas_RAW_segA_kioto-vs-hormigas_estab.mp4" --calibration "scratchpad\cal_cosecha_segA.json" --out "out\cosecha_h_segA" --ball-detector vballnet --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512_fp16.onnx --vballnet-stride 2 --imgsz 640 >> scratchpad\cola_noche.log 2>&1
echo --- segA FIN %time% --- >> scratchpad\cola_noche.log

echo --- segB (cosecha) %time% --- >> scratchpad\cola_noche.log
start "" /b /wait /belownormal ".venv\Scripts\python.exe" src\clara.py "data\videos\20260721_kioto_vs_hormigas_RAW_segB_kioto-vs-hormigas_estab.mp4" --calibration "scratchpad\cal_cosecha_segB.json" --out "out\cosecha_h_segB" --ball-detector vballnet --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512_fp16.onnx --vballnet-stride 2 --imgsz 640 >> scratchpad\cola_noche.log 2>&1
echo --- segB FIN %time% --- >> scratchpad\cola_noche.log

echo --- sanity qwen3.5 %time% --- >> scratchpad\cola_noche.log
start "" /b /wait /belownormal ".venv\Scripts\python.exe" scratchpad\sanity_empleo_a.py "qwen3.5-9b-ud" >> scratchpad\cola_noche.log 2>&1

echo === COLA COMPLETA %date% %time% === >> scratchpad\cola_noche.log
