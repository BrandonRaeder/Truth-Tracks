@echo off
call "C:\Program Files\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.50 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
if not exist "artifacts\tests" mkdir "artifacts\tests"
cl /nologo /std:c++20 /EHsc /W4 /WX /O2 tests\ground_vehicle_support.cpp /Fo:artifacts\tests\ground_vehicle_support.obj /Fe:artifacts\tests\ground_vehicle_support.exe
if errorlevel 1 exit /b 1
artifacts\tests\ground_vehicle_support.exe
