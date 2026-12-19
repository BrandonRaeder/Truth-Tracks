"""MIT. Landing gear v1 for prepared aircraft whose source meshes have none (airliners, regional, business jets).

    .venv/Scripts/python.exe tools/aircraft_gear_v1.py      # -> data/assets/vehicles/aircraft_gear_v1.json (+ Saved/AssetReview/aircraft_gear_v1/)

The prepared bodies (cruise configuration, gear bays closed) are unchanged. For each model a simple gear set is laid out
from published type-level arrangement figures (wheelbase, main-gear track, wheels per leg, tyre size; approximate,
documented below) and the body's own underside: Blender casts rays up through the Body FBX along the main-gear track
and the centreline; the main legs sit at 65 % of the local wing chord, the nose leg one wheelbase ahead, each strut runs
from the wheel axle up into the first underside surface. Ground = lowest body point minus the airport-ops category gear
clearance (data/airport_ops/airport_ops_v1.json), i.e. exactly where tools/prepare_airport_ops_v1.py places the body.

Output: per model a list of primitives in the body FLU frame (metres; +X nose, +Y left, +Z up): tyres (cylinders, axis
FLU Y) and struts / bogie beams (cylinders, axis Z or X). TruthFleet.cpp adds them as parts of the aircraft (same label
owner / track id as the body) and shows them while the aircraft is near the ground during airport operations.
"""
from tt_paths import BLENDER  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/vehicles/aircraft_gear_v1.json'
WORK = ROOT / 'Saved/AssetReview/aircraft_gear_v1'
BLENDER = str(BLENDER)
# type-level arrangement priors (approximate public planning figures; not certified data):
#   wheelbase_m, main track_m, wheels per main leg, main tyre radius, nose wheels, nose tyre radius, extra body legs track
SPECS = {
    'BlendSwap_A320_Indigo': dict(wheelbase=12.64, track=7.59, main_wheels=2, main_r=.585, nose_wheels=2, nose_r=.38,
                                  basis='A320 family: wheelbase 12.64 m, track 7.59 m, 46x17R20 main / 30x8.8R15 nose tyres'),
    'BlendSwap_B777_Longbody': dict(wheelbase=31.22, track=10.97, main_wheels=6, main_r=.66, nose_wheels=2, nose_r=.55,
                                    basis='777-300: wheelbase 31.2 m, track 11.0 m, six-wheel main bogies, 52x21R22 main tyres'),
    'BlendSwap_B7478': dict(wheelbase=29.7, track=11.0, main_wheels=4, main_r=.62, nose_wheels=2, nose_r=.62, body_track=3.84,
                            basis='747-8: wing-gear wheelbase ~29.7 m, wing-gear track 11.0 m, body-gear track 3.84 m, four-wheel bogies, 52x21R22 tyres'),
    'BlendSwap_Dash8_400': dict(wheelbase=13.94, track=8.80, main_wheels=2, main_r=.43, nose_wheels=2, nose_r=.28,
                                basis='Q400: wheelbase 13.94 m, track 8.8 m (gear in the engine nacelles)'),
    'BlendSwap_Learjet75': dict(wheelbase=6.3, track=2.84, main_wheels=2, main_r=.30, nose_wheels=2, nose_r=.20,
                                basis='Learjet 40/45/75: wheelbase ~6.3 m, track ~2.8 m'),
    'BlendSwap_Falcon50_Cruise': dict(wheelbase=7.3, track=5.0, main_wheels=2, main_r=.33, nose_wheels=2, nose_r=.21,
                                      basis='Falcon 50: wheelbase ~7.3 m, track ~5.0 m (approximate)'),
}
CATEGORY_OF = {'BlendSwap_A320_Indigo': 'airliner', 'BlendSwap_B777_Longbody': 'airliner', 'BlendSwap_B7478': 'airliner',
               'BlendSwap_Dash8_400': 'regional', 'BlendSwap_Learjet75': 'business', 'BlendSwap_Falcon50_Cruise': 'business'}


def underside(prof, x0, dx, x):
    k = int(round((x - x0) / dx))
    vals = [v for v in prof[max(0, k - 2):k + 3] if v is not None]
    return min(vals) if vals else None


def chord(prof, x0, dx, zmax):
    """leading / trailing x of the wing along a station: the longest contiguous run of hits below zmax (wing underside;
    the tailplane, fin and nacelles form separate shorter runs) whose centre lies in the middle 60 % of the body."""
    runs, cur = [], []
    for k, v in enumerate(prof):
        if v is not None and v < zmax:
            cur.append(x0 + k * dx)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    span = -2 * x0
    runs = [r for r in runs if abs((r[0] + r[-1]) / 2) < .3 * span] or runs
    if not runs:
        return None, None
    best = max(runs, key=len)
    return best[-1], best[0]


def legs(spec, data, clearance):
    lo, x0, dx = data['lo'], data['x0'], data['dx']
    ground = lo[2] - clearance
    prims = []
    y = spec['track'] / 2
    le, te = chord(data['profiles'][str(round(y, 3))], x0, dx, 0.0)
    if le is None:
        raise ValueError('no wing at the main-gear track')
    main_x = te + .35 * (le - te)   # 65 % of the local chord behind the leading edge

    def leg(x, ly, wheels, r, prof_key):
        z_hit = underside(data['profiles'][prof_key], x0, dx, x)
        axle_z = ground + r
        top = (z_hit if z_hit is not None else axle_z + 1.5) + .15
        width = .37 * 2 * r
        axles = 1 if wheels <= 2 else wheels // 2
        pitch = 2 * r + .25
        xs = [x + (i - (axles - 1) / 2) * pitch for i in range(axles)]
        per = 2 if wheels >= 2 else 1
        for ax in xs:
            for j in range(per):
                wy = ly + ((j - .5) * (width + .14) if per == 2 else 0)
                prims.append(dict(kind='tyre', centre=[ax, wy, axle_z], axis='y', diameter=2 * r, length=width))
                prims.append(dict(kind='hub', centre=[ax, wy, axle_z], axis='y', diameter=1.15 * r, length=width + .02))
            prims.append(dict(kind='strut', centre=[ax, ly, axle_z], axis='y', diameter=.18 * r + .05, length=(width + .14) if per == 2 else width + .1))
        if axles > 1:
            prims.append(dict(kind='strut', centre=[x, ly, axle_z + .2 * r], axis='x', diameter=.28 * r, length=(axles - 1) * pitch + .4))
        strut_bottom = axle_z + (.2 * r if axles > 1 else 0)
        prims.append(dict(kind='strut', centre=[x, ly, (strut_bottom + top) / 2], axis='z', diameter=.42 * r, length=max(.2, top - strut_bottom)))
        return z_hit

    hits = {}
    for side in (1, -1):
        hits[f'main_{side}'] = leg(main_x, side * y, spec['main_wheels'], spec['main_r'], str(round(y, 3)))
    if spec.get('body_track'):
        by = spec['body_track'] / 2
        for side in (1, -1):
            hits[f'body_{side}'] = leg(main_x - 2.0, side * by, spec['main_wheels'], spec['main_r'], str(round(by, 3)))
    hits['nose'] = leg(main_x + spec['wheelbase'], 0.0, spec['nose_wheels'], spec['nose_r'], '0.0')
    return prims, dict(main_x=main_x, wing_le=le, wing_te=te, ground_z=ground, underside_hits=hits)


def main():
    fleet = json.loads((ROOT / 'data/assets/vehicles/fleet_catalog.json').read_text())['models']
    ops = json.loads((ROOT / 'data/airport_ops/airport_ops_v1.json').read_text())['categories']
    WORK.mkdir(parents=True, exist_ok=True)
    job = dict(models={})
    for mid, s in SPECS.items():
        r = fleet[mid]
        st = [0.0, round(s['track'] / 2, 3)] + ([round(s['body_track'] / 2, 3)] if s.get('body_track') else [])
        job['models'][mid] = dict(fbx=str(ROOT / r['parts']['Body']['file']), bounds_flu_m=r['geometry_reference']['bounds_flu_m'], stations_y=st)
    (WORK / 'job.json').write_text(json.dumps(job, indent=1))
    res = WORK / 'profiles.json'
    with (WORK / 'blender.log').open('w') as log:
        code = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(ROOT / 'tools/aircraft_gear_v1_blender.py'), '--',
                               str(WORK / 'job.json'), str(res)], stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
    if code:
        raise SystemExit('blender failed, see ' + str(WORK / 'blender.log'))
    prof = json.loads(res.read_text())
    out = dict(schema='truthtracks_aircraft_gear_v1', frame='body FLU metres (+X nose, +Y left, +Z up) about the catalogue body origin',
               source=__doc__.strip().split('\n')[0], materials=dict(tyre=[.018, .018, .02, .9, 0.], hub=[.55, .56, .58, .35, 1.], strut=[.62, .63, .65, .3, 1.]),
               materials_format='linear rgb, roughness, metallic', visibility=dict(operations=['landing', 'departure', 'taxi', 'pushback', 'parked'],
               max_height_above_clip_ground_m=dict(landing=1e9, departure=60., default=1e9)), models={})
    for mid, s in SPECS.items():
        d = prof[mid]
        if d['bounds_check_error_m'] > .05:
            raise SystemExit(f'{mid}: FBX bounds do not match the catalogue ({d["bounds_check_error_m"]:.3f} m)')
        clearance = ops[CATEGORY_OF[mid]]['gear_clearance_m']
        prims, info = legs(s, d, clearance)
        out['models'][mid] = dict(basis=s['basis'], category=CATEGORY_OF[mid], gear_clearance_m=clearance, layout=info, primitives=prims)
        print(mid, 'main_x', round(info['main_x'], 2), 'wing', info['wing_le'] and round(info['wing_le'], 2), info['wing_te'] and round(info['wing_te'], 2),
              'hits', {k: (v if v is None else round(v, 2)) for k, v in info['underside_hits'].items()}, 'ground', round(info['ground_z'], 2), len(prims))
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
