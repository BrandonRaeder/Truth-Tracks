@echo off
rem Build the native C++ helper libraries and reference executables that the Python tools call
rem (ocean fluid / ocean reference used by the ship seakeeping and SAR ocean pipelines, cloud settings, storm math).
rem Output: artifacts\tests\ (git-ignored). Needs Visual Studio Build Tools with MSVC 14.50 (the Unreal toolchain).
setlocal
cd /d "%~dp0.."
for %%T in (build_ocean_fluid build_ocean_reference build_cloud_settings build_storm_math) do (
  echo == %%T
  call "tools\%%T.cmd"
  if errorlevel 1 ( echo %%T FAILED & exit /b 1 )
)
echo native helpers built in artifacts\tests
