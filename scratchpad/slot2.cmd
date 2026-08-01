@echo off
cd /d C:\Users\isaac\CLARA
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\cosecha_frames.py 20260712_p1_kioto-izq_ensalada-der_clara.mp4 >> scratchpad\cosecha_slot2.log 2>&1
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\cosecha_frames.py ensayo_113312_clip_sdr.mp4 >> scratchpad\cosecha_slot2.log 2>&1
