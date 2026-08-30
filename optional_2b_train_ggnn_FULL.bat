@echo off
REM Optional: FULL training of the ORIGINAL GGNN baseline (for comparison).
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set TORCH_THREADS=%NUMBER_OF_PROCESSORS%
echo Starting FULL GGNN baseline training (200,000 iterations) ...
python main.py base.mode=train encoder.gnn_type=ggnn base.datetime=full-ggnn
pause
