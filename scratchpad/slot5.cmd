@echo off
cd /d C:\Users\isaac\CLARA
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\cosecha_frames.py 20260721_kioto_vs_hormigas_RAW_segC_kioto-vs-hormigas_estab.mp4 >> scratchpad\cosecha_slot5.log 2>&1
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\cosecha_frames.py 20260705_113312_sdr.mp4 >> scratchpad\cosecha_slot5.log 2>&1
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\cosecha_frames.py 20260722_tokio_vs_bizutec_SET1_RAW_s1e_tokio-vs-bizutec_estab.mp4 >> scratchpad\cosecha_slot5.log 2>&1
