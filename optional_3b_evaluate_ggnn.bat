@echo off
REM Optional: evaluate the ORIGINAL GGNN baseline.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set TORCH_THREADS=%NUMBER_OF_PROCESSORS%
python main.py base.mode=test encoder.gnn_type=ggnn base.datetime=full-ggnn
python eval_mll.py ggnn model 5 full-ggnn
python eval_mll.py ggnn ema 5 full-ggnn
pause
