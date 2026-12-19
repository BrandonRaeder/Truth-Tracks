"""Four sequential, matched native/runtime RGB controls with actual readbacks."""
import json
import subprocess
import sys
import time
from pathlib import Path
from validate_image_dataset import validate

ROOT = Path(__file__).resolve().parents[1]


def processes():
    script = "Get-CimInstance Win32_Process | Where-Object { @('UnrealEditor.exe','UnrealEditor-Cmd.exe','ShaderCompileWorker.exe') -contains $_.Name } | Select-Object Name,ProcessId,ParentProcessId | ConvertTo-Json -Compress"
    output = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", script], text=True).strip()
    value = json.loads(output) if output else []
    return value if isinstance(value, list) else [value]


def reap_owned_workers(parent):
    for attempt in range(5):
        live = processes()
        assert not any(p["Name"].startswith("UnrealEditor") for p in live), "An Unreal process is still live"
        if not live:return
        assert all(p["Name"] == "ShaderCompileWorker.exe" and p["ParentProcessId"] == parent for p in live), "Unrelated worker must be preserved"
        time.sleep(1)
    for process in live:
        pid = int(process["ProcessId"])
        script = f"$taskWorker = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; if ($taskWorker -and $taskWorker.Name -eq 'ShaderCompileWorker.exe' -and $taskWorker.ParentProcessId -eq {int(parent)}) {{ Stop-Process -Id {pid} -ErrorAction Stop }}"
        subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=True)
    assert not processes()


def main():
    assert not processes(), "Finish existing Unreal work before starting matched controls"
    common = ["--scene", "online_alki", "--duration", ".4", "--count", "0", "--width", "1280", "--height", "720",
              "--fps", "10", "--samples", "8", "--exposure", str(1/120), "--iso", "100", "--aperture", "16",
              "--camera-path", "data/validation/camera_coordinated_uav.json", "--utc", "2026-06-20T16:18:00Z",
              "--fleet", "Saved/Diagnostics/fleet_coordinated_uav/manifest.json", "--ships", "0", "--large-ships", "0",
              "--aircraft", "1", "--aircraft-model", "NASA_GlobalHawk", "--coastal-optical-audit"]
    results = []
    for kind in ["runtime", "native"]:
        for control in [False, True]:
            name = kind + ("_macro_off" if control else "_baseline")
            report = ROOT / "reports" / ("coastal_optical_" + name + "_rgb.json")
            command = [sys.executable, str(ROOT / "tools/run_dataset_export.py"), *common, "--report", str(report)]
            if kind == "runtime":command.append("--runtime")
            if control:command.append("--coastal-macro-slopes-off")
            print("START " + name, flush=True)
            subprocess.run(command, cwd=ROOT, check=True, timeout=660, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            export = json.loads(report.read_bytes())
            assert export["passed"] and export["coastal_optical_audit"]["passed"]
            expected = {"context_runtime", "core_runtime" if kind == "runtime" else "core_native"}
            assert set(export["coastal_optical_audit"]["materials"]) == expected
            assert export["coastal_optical_audit"]["macro_slope_scale"] == (0 if control else 1)
            checks = [validate(Path(run)) for run in export["runs"]]
            reap_owned_workers(export["process_id"])
            results.append(dict(case=name, report=report.relative_to(ROOT).as_posix(), checks=checks,
                                sample_readbacks=export["coastal_optical_audit"]))
            (ROOT / "reports/coastal_optical_pipeline.json").write_text(json.dumps(dict(passed=True, complete=len(results) == 4, results=results), indent=2) + "\n", encoding="utf-8")
            print("PASS " + name, flush=True)


if __name__ == "__main__":main()
