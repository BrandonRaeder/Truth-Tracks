@echo off
call "C:\Program Files\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.50 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
cl /nologo /std:c++20 /EHsc /W4 /WX /O2 tests\lake_mesh.cpp /Fo:artifacts\tests\lake_mesh.obj /Fe:artifacts\tests\lake_mesh.exe
if errorlevel 1 exit /b 1
artifacts\tests\lake_mesh.exe
