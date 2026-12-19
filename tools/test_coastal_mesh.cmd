@echo off
call "C:\Program Files\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.50 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
cl /nologo /std:c++20 /EHsc /W4 /WX /O2 tests\coastal_mesh.cpp /Fo:artifacts\tests\coastal_mesh.obj /Fe:artifacts\tests\coastal_mesh.exe
if errorlevel 1 exit /b 1
artifacts\tests\coastal_mesh.exe
