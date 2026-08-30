@echo off
REM ============================================================
REM  STEP 3 : evaluate the trained Transformer model.
REM  Runs the paper-style marginal-likelihood evaluation
REM  (K=1000). On CPU this can take ~1 hour; faster on GPU.
REM ============================================================
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set TORCH_THREADS=%NUMBER_OF_PROCESSORS%
echo Running full evaluation (base.mode=test) ...
python main.py base.mode=test encoder.gnn_type=transformer base.datetime=full-transformer
echo.
echo Quick per-checkpoint check (5 passes each):
python eval_mll.py transformer model 5 full-transformer
python eval_mll.py transformer ema 5 full-transformer
echo.
echo Done. See results\tde\DS1\rep_1\..._transformer_sum_full-transformer\final.log
pause
