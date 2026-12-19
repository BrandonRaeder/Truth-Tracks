"""MIT. Background cache warm-up around the demo's current place, so the next "Update scene here" / nearby build finds
its downloads (DRAPP strips, NAIP / COG tiles, distant-ring rasters, context imagery) already cached.

    python tools/demo_prefetch_v1.py --latitude LAT --longitude LON [--radius 400] [--utc T] [--ring-km 1.0]

After a demo build, tools/demo_location_v1.py starts this detached (start()); the next build stops it first (stop()), so
a real build never competes with it. It runs the demo's own location build command with --prefetch-only (network-bound
steps only, below-normal priority, no scene published) for the points of a ring around the place: the four
cardinal points first, then the diagonals. DRAPP is read as full blocks here (TT_SPARSE_OFF=1) so any later window over
the same tiles - not just this exact one - reuses them. Overpass queries go through the shared limiter / local extract.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
PID = ROOT / 'data/preparation/demo_prefetch.pid'
STATUS = ROOT / 'data/preparation/demo_prefetch.status.json'


def start(lat, lon, radius=400, utc=None):
    stop()
    flags = getattr(subprocess, 'DETACHED_PROCESS', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    cmd = [sys.executable, str(Path(__file__).resolve()), '--latitude', repr(lat), '--longitude', repr(lon), '--radius', str(radius)]
    if utc:
        cmd += ['--utc', utc]
    log = open(ROOT / 'data/preparation/demo_prefetch.log', 'ab')
    p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags, close_fds=True)
    PID.write_text(str(p.pid))


def stop():
    """End a running warm-up (and every process it started) before a real build."""
    if not PID.exists():
        return
    try:
        import psutil
        pid = int(PID.read_text().strip() or 0)
        if pid and psutil.pid_exists(pid):
            root = psutil.Process(pid)
            procs = root.children(recursive=True) + [root]
            for proc in procs:
                try:
                    proc.kill()
                except psutil.Error:
                    pass
            psutil.wait_procs(procs, timeout=10)
    except Exception:
        pass
    PID.unlink(missing_ok=True)


def ring(lat, lon, km):
    out = []
    for bearing in (0, 90, 180, 270, 45, 135, 225, 315):
        dy = km * 1000 * math.cos(math.radians(bearing)) / 111000
        dx = km * 1000 * math.sin(math.radians(bearing)) / (111000 * math.cos(math.radians(lat)))
        out.append((bearing, lat + dy, lon + dx))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--latitude', type=float, required=True); a.add_argument('--longitude', type=float, required=True)
    a.add_argument('--radius', type=float, default=400); a.add_argument('--utc'); a.add_argument('--ring-km', type=float, default=1.0)
    a.add_argument('--points', default='', help='only these bearings (comma separated), e.g. 0,90')
    args = a.parse_args()
    import datetime as dt
    sys.path.insert(0, str(TOOLS))
    from demo_location_v1 import location_command
    utc = args.utc or dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    env = dict(os.environ, TT_SPARSE_OFF='1')
    env.pop('TT_SPEEDLOG', None)
    done = []
    pts = ring(args.latitude, args.longitude, args.ring_km)
    if args.points:
        keep = {int(b) for b in args.points.split(',')}
        pts = [p for p in pts if p[0] in keep]
    for bearing, lat, lon in pts:
        name = 'prefetch_%d' % bearing
        STATUS.write_text(json.dumps({'state': 'running', 'around': [args.latitude, args.longitude], 'point': [lat, lon], 'done': done,
                                      'updated_unix_s': time.time()}), encoding='utf-8')
        t0 = time.time()
        r = subprocess.run([sys.executable, *location_command(name, lat, lon, args.radius, 10, utc), '--prefetch-only'], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        done.append({'bearing': bearing, 'latitude': lat, 'longitude': lon, 'exit': r.returncode, 'seconds': round(time.time() - t0, 1)})
    STATUS.write_text(json.dumps({'state': 'complete', 'around': [args.latitude, args.longitude], 'done': done, 'updated_unix_s': time.time()}),
                      encoding='utf-8')
    PID.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
