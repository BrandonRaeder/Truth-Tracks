@echo off
call "C:\Program Files\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.50 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
if not exist "artifacts\tests" mkdir "artifacts\tests"
cl /nologo /std:c++20 /EHsc /W4 /WX /O2 /LD tools\ocean_fluid.cpp /Fo:artifacts\tests\ocean_fluid.obj /Fe:artifacts\tests\truth_ocean_fluid.dll /link /IMPLIB:artifacts\tests\truth_ocean_fluid.lib
if errorlevel 1 exit /b 1
cl /nologo /std:c++20 /EHsc /W4 /WX /O2 tests\ocean_fluid.cpp /Fo:artifacts\tests\ocean_fluid_test.obj /Fe:artifacts\tests\ocean_fluid_test.exe
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" tools\record_ocean_fluid_build.py
exit /b %errorlevel%
