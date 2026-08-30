@echo off
REM ============================================================
REM  STEP 2 : FULL training of the Transformer encoder.
REM  Uses the paper's setting: 200,000 iterations (config default).
REM  Checkpoints are saved every 50,000 iterations.
REM ============================================================
cd /d "%~dp0"
call .venv\Scripts\activate.bat
REM Use all CPU cores for a faster run (ignored automatically if a GPU is used).
set TORCH_THREADS=%NUMBER_OF_PROCESSORS%
echo ============================================================
echo  Starting FULL Transformer training (200,000 iterations).
echo  - On a GPU this is usually 1-3 hours.
echo  - On CPU it can take many hours; leaving it overnight is fine.
echo  - Do NOT close this window until it says "finished".
echo  - Progress + metrics are written to the results\... \final.log file.
echo ============================================================
python main.py base.mode=train encoder.gnn_type=transformer base.datetime=full-transformer
echo.
echo Training finished. Next: double-click  3_evaluate_transformer.bat
pause
