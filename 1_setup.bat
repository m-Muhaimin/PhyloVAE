@echo off
REM ============================================================
REM  STEP 1 : one-time setup. Double-click this first.
REM  Creates a local Python environment and installs everything.
REM ============================================================
cd /d "%~dp0"
echo Creating virtual environment (.venv) ...
python -m venv .venv
if errorlevel 1 (
  echo.
  echo [ERROR] Could not run "python". Install Python 3.12 from python.org
  echo         and tick "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo.
echo Installing packages. This downloads PyTorch and may take several minutes ...
pip install torch numpy omegaconf tqdm psutil ema-pytorch tensorboard biopython ete3 six matplotlib
REM ete3 needs the old "cgi" module on Python 3.13+; add a backport only if needed.
python -c "import ete3" 2>NUL || pip install legacy-cgi
echo.
echo ============================================================
echo  Setup complete.
echo  Next: double-click  2_train_transformer_FULL.bat
echo ============================================================
pause
