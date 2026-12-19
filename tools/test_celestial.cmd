@echo off
call "C:\Program Files\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.50 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
if not exist "artifacts\tests" mkdir "artifacts\tests"
cl /nologo /std:c++20 /EHsc /W3 /O2 /DTRUTHASTRONOMY_STANDALONE /DTRUTHASTRONOMY_API= /ISource\TruthAstronomy\Public tests\celestial_light.cpp Source\TruthAstronomy\Private\CelestialLight.cpp /Fo:artifacts\tests\ /Fe:artifacts\tests\celestial_light.exe
if errorlevel 1 exit /b 1
artifacts\tests\celestial_light.exe
