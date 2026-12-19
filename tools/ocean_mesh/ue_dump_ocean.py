"""MIT. G2: dump the Unreal GPU ocean field (UTruthOceanField, the field the water material samples) at given times, for the radar
sea and for the comparison against the CPU sampler used by the ship-motion model. Needs a real RHI (no -nullrhi).

    UnrealEditor-Cmd.exe TruthTracks.uproject -run=pythonscript -script=tools/ocean_mesh/ue_dump_ocean.py -unattended
Env TT_OCEAN_JOBS = JSON list of {name, u10, fetch_m, wind_from_deg, seed, grid, times:[...]}; files go to
Saved/RadarOcean/<name>/t<time>.bin (TTOSGPU1 format, see UTruthOceanField::SaveGpuReferenceDump).
"""
import json
import os

import unreal

JOBS = json.loads(os.environ.get('TT_OCEAN_JOBS', '[]'))
saved = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir())
done = []
for j in JOBS:
    f = unreal.new_object(unreal.TruthOceanField)
    ok = f.initialize(int(j.get('grid', 128)), float(j['u10']), float(j['fetch_m']), float(j['wind_from_deg']), int(j['seed']))
    if not ok:
        unreal.log_error('[ue_dump_ocean] initialize failed %s' % j['name'])
        continue
    for t in j['times']:
        path = os.path.join(saved, 'RadarOcean', j['name'], 't%010.4f.bin' % float(t)).replace('\\', '/')
        r = f.save_gpu_reference_dump(path, float(t), False)
        done.append(dict(name=j['name'], t=float(t), path=path, ok=bool(r)))
    unreal.log('[ue_dump_ocean] %s Hs expected %.3f realized %.3f' % (j['name'], f.get_expected_significant_height(), f.get_realized_significant_height()))
out = os.path.join(saved, 'RadarOcean', 'dump_index.json')
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w') as fh:
    json.dump(done, fh, indent=1)
unreal.log('[ue_dump_ocean] wrote %d dumps' % sum(d['ok'] for d in done))
