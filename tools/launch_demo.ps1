# Launch the interactive Demo (runtime map, UI panel, fly camera, Random location / Update scene here).
#   powershell -ExecutionPolicy Bypass -File tools/launch_demo.ps1 [-Scene data/scenes/<name>.json] [-Width 1920 -Height 1080] [-Extra '-TTExploreSelfTest'] [-ParkedCars]
# Holds the UE job lock (tools/ue_lock.py) while the game is open, so other Unreal jobs queue behind it.
param([string]$Scene = 'data/scenes/ecology_denver_classes_v3_lanes_v1.json', [int]$Width = 1920, [int]$Height = 1080,
      [string]$Extra = '', [string]$Log = '', [string]$EngineRoot = 'C:\Program Files\Epic Games\UE_5.8', [switch]$ParkedCars, [double]$DemoDuration = 180)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
if (-not [IO.Path]::IsPathRooted($Scene)) { $Scene = Join-Path $Root $Scene }
if (-not $Log) { $Log = Join-Path $Root ('Saved\Logs\demo_' + (Get-Date -Format 'yyyyMMddTHHmmss') + '.log') }
$UeArgs = @("$Root\tools\ue_lock.py", '--label', 'demo', '--', "$EngineRoot\Engine\Binaries\Win64\UnrealEditor.exe", "$Root\TruthTracks.uproject",
          '/Game/Maps/TruthTracks', '-game', '-windowed', '-WinX=0', '-WinY=0', "-ResX=$Width", "-ResY=$Height", '-nosplash', "-TTScene=$Scene", "-abslog=$Log",
          # the engine's Epic texture scalability caps the streaming pool at 1000 MB ("TEXTURE STREAMING POOL OVER" on big scenes)
          '-ExecCmds=r.Streaming.PoolSize 8000',
          # the demo simulation loops (TruthSimulation.cpp) every -DemoDuration s, or sooner when the scene's prepared
          # lane-traffic schedule is shorter (most scenes: 150 s; demo_alki_far_t180: 180 s)
          "-TTDemoDuration=$DemoDuration")
# Static (not animated) parked cars are off in the demo by default (-TTNoParkedCars); -ParkedCars brings them back.
# Dataset / B-roll renders do not pass the flag and keep them.
if (-not $ParkedCars) { $UeArgs += '-TTNoParkedCars' }
if ($Extra) { $UeArgs += $Extra.Split(' ', [StringSplitOptions]::RemoveEmptyEntries) }
& "$Root\.venv\Scripts\python.exe" @UeArgs
exit $LASTEXITCODE
