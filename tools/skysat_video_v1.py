"""MIT. Compatibility wrapper: the SkySat video implementation is tools/satellite_video_v1.py (orbit + range-scaled proxy
camera, PAN sensor model with NIR from semantic classes, 11-bit raw DN, satellite track products / frame index).

    .venv/Scripts/python.exe tools/skysat_video_v1.py <run> [--camera-path <clip camera_path.json>] [--seed 0]
  == .venv/Scripts/python.exe tools/satellite_video_v1.py post --run <run> [--camera-path ...] [--seed 0]

Outputs (in the run): images/pan (8-bit display video), images/pan_raw (16-bit PNG holding the 11-bit DN),
satellite_video.json (per-frame satellite state + PAN model record), tracks_v1/ (pov 'satellite').
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import satellite_video_v1 as SV  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run'); ap.add_argument('--camera-path'); ap.add_argument('--plan'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); run = Path(a.run)
    SV.post(SV.load_json(Path(a.plan)) if a.plan else SV.plan_from_run(run, a.camera_path), run, a.seed)
