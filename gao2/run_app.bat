@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if /i "%~1"=="--check" goto check
"%PYTHON%" -m gao2.app
goto done

:check
"%PYTHON%" -m unittest discover -s gao2/tests -v

:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo Check Python 3.11 and Tk. See gao2\README.md or gao2\README_CN.md.
    echo To install the basic packages run "%PYTHON%" -m pip install -r gao2\requirements.txt
    if /i not "%~1"=="--check" pause
)
popd
exit /b %RC%
