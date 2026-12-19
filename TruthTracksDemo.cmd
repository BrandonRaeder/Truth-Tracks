@echo off
rem Double-click launcher for the interactive demo (scenery only). Pass a scene name to open it:
rem   TruthTracksDemo.cmd denver_demo
rem Full options: .venv\Scripts\truthtracks demo --help
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\truthtracks.exe" (
  echo Install first: see README.md ^(python -m venv .venv, pip install -r requirements.txt, pip install -e .^)
  pause
  exit /b 1
)
if "%~1"=="" (
  ".venv\Scripts\truthtracks.exe" demo --static
) else (
  ".venv\Scripts\truthtracks.exe" demo --static --scene %1
)
