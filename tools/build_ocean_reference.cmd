@echo off
call "C:\Program Files\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.50 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
if not exist "artifacts\tests" mkdir "artifacts\tests"
cl /nologo /std:c++20 /EHsc /W4 /WX /O2 tests\ocean_spectrum.cpp /Fo:artifacts\tests\ocean_spectrum.obj /Fe:artifacts\tests\ocean_spectrum.exe
if errorlevel 1 exit /b 1
cl /nologo /std:c++20 /EHsc /W4 /WX /O2 tools\ocean_surface.cpp /Fo:artifacts\tests\ocean_surface.obj /Fe:artifacts\tests\ocean_surface.exe
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" tools\record_ocean_reference_build.py
exit /b %errorlevel%
