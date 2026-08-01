@echo off
cd /d C:\Users\isaac\CLARA
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\cosecha_frames.py 20260720_seg1_kioto-cerca_halcones-lejos_estab.mp4 >> scratchpad\cosecha_slot4.log 2>&1
start "" /b /wait /belownormal "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" scratchpad\cosecha_frames.py 20260712_p2_kioto-izq_ensalada-der_clara.mp4 >> scratchpad\cosecha_slot4.log 2>&1
