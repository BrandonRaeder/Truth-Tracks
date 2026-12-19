param([string]$Target = 'TruthTracksEditor', [string]$EngineRoot = $(if ($env:TT_UE_ROOT) { $env:TT_UE_ROOT } else { 'C:\Program Files\Epic Games\UE_5.8' }))
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path $PSScriptRoot -Parent
& "$EngineRoot\Engine\Build\BatchFiles\Build.bat" $Target Win64 Development "-Project=$ProjectRoot\TruthTracks.uproject" -WaitMutex -NoHotReloadFromIDE -NoXGE
exit $LASTEXITCODE
