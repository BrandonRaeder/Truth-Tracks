"""MIT. Ask an open interactive demo (tools/launch_demo.ps1) to quit cleanly: writes Saved/demo_quit.request, which the game
polls about once a second (ATruthSimulation::Tick) and answers with a normal engine exit. Waits until no demo is running.

usage: quit_demo.py [--timeout 60]   exit 0 = no demo running afterwards, 1 = still running (older build without the hook)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUEST = ROOT / 'Saved' / 'demo_quit.request'


def demo_running():
    out = subprocess.run(['powershell', '-NoProfile', '-Command',
                          # @(...): Windows PowerShell 5.1 gives a single CimInstance no .Count (one open demo read as none)
                          "@(Get-CimInstance Win32_Process -Filter \"Name='UnrealEditor.exe'\" | Where-Object { $_.CommandLine -match ' -game ' -and $_.CommandLine -notmatch 'TTVisualTest|TTDatasetTest|TTTest' }).Count"],
                         capture_output=True, text=True)
    return (out.stdout.strip() or '0') != '0'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--timeout', type=float, default=60.0); args = a.parse_args()
    if not demo_running():
        REQUEST.unlink(missing_ok=True); print('no demo running'); return 0
    REQUEST.parent.mkdir(parents=True, exist_ok=True); REQUEST.write_text('quit\n')
    end = time.time() + args.timeout
    while time.time() < end:
        if not demo_running():
            print('demo closed'); return 0
        time.sleep(1.0)
    REQUEST.unlink(missing_ok=True)
    print('demo still running (build without the quit hook?)'); return 1


if __name__ == '__main__':
    sys.exit(main())
