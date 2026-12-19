"""MIT. Build data/assets/vehicles/ground_catalog_v2.json (traffic v2 region-aware ground vehicle catalog).

    .venv/Scripts/python.exe tools/build_ground_catalog_v2.py [--v3]   (--v3: ground_catalog_v3.json incl. V3_* rows)

Same top-level schema as ground_catalog.json (which is never modified: legacy scenes are hash-locked to it).
Rows = every legacy row (copied unchanged, so prepared lanes_v1 populations still resolve) + the traffic v2 rows
prepared by tools/prepare_vehicles_v2.py and imported by tools/run_import_vehicles_v2.py. Every row gains the
taxonomy fields documented in SCOPE below; only v2 rows carry 'rig', 'wheels' and 'lights'.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / 'data/assets/vehicles/ground_catalog.json'
OUT = ROOT / 'data/assets/vehicles/ground_catalog_v2.json'
OUT_V3 = ROOT / 'data/assets/vehicles/ground_catalog_v3.json'
OUT_V4 = ROOT / 'data/assets/vehicles/ground_catalog_v4.json'
SCOPE_V4 = (
    ' Vehicles v4 (ground_catalog_v4.json, opt-in via tools/prepare_traffic_v3.py --vehicles-v4): adds V4_* rows (service vehicles: '
    'body_type police|ambulance|fire_truck|garbage_truck|school_bus|tow_truck, kei cars, dated sedans / wagons / hatchbacks / vans), era '
    'from the recipe, lights.beacon_slots (emergency light bar lamp slots, LampLeft/LampRight alternate when on call) and marks legacy '
    'rows that the vehicles v4 line-up audit found visually broken as regional_mix_eligible=false (rows kept so v2/v3 populations still '
    'resolve; see docs/VEHICLES_V4.md).')
# vehicles v4 audit (tools/vehicle_lineup_v1.py): untextured / white or opaque-black windows, floating sheets, near-hypercar rarity
V4_MIX_DROP = {
    'Ground_MercedesAMGGLS': 'untextured white body and white opaque windows', 'Ground_HyundaiGetz': 'untextured white body, white wheels',
    'Ground_CrownVictoriaTaxi': 'stray floating sheet above the roof', 'Ground_VWPassat': 'all-black body and windows (no materials)',
    'Ground_NissanSkylineLegacy': 'white opaque windows, tuned body kit', 'Ground_BentleyContinentalGT': 'luxury grand tourer: unrealistic as common traffic',
    'Ground_PorscheGT3': 'track-focused sports car: unrealistic as common traffic; white opaque windows',
    'Ground_HummerH2': 'red tuning rims, opaque windows', 'Ground_LancerEvoVII': 'rally-replica spoiler, opaque windows',
    'Ground_SkylineR34': 'tuned sports coupe: unrealistic as common traffic'}
STAGE = ROOT / 'Saved/AssetStaging/vehicles_v2'

SCOPE = (
    'Traffic v2 hash-bound ground visual inventory. Legacy rows are copied unchanged from ground_catalog.json (source appearance '
    'default, combined meshes). Added per-row fields: body_type (sedan|hatchback|suv|pickup|van|minibus|bus|truck|taxi|auto_rickshaw|'
    'motorcycle|bicycle|military|special), vehicle_class (native classes car|van|truck|bus; taxi and auto_rickshaw -> car, minibus -> van), '
    'market {steering: LHD|RHD|either (from a modelled steering wheel; either = no visible steering wheel), regions: coarse design-origin '
    'priors}, era (modern|dated|vintage|military|special) and regional_mix_eligible (false for vintage, military and special machinery; '
    'traffic_eligible keeps its legacy meaning so prepared lanes_v1 populations remain loadable). Rows with rig="vehicles_v2" add: '
    'wheels [{mesh_path, centre_m (mesh-local Unreal frame metres: X forward, Y right, Z up), radius_m, steer, mirror (Y-mirrored '
    'left template)}], wheelbase_m from wheel centres, lights {brake_slots, tail_slots, head_slots, indicator_slots, reverse_slots} = body '
    'material slot indices of emissive lamp instances (LampRadiance), paint_slots instance_of_source=true (PaintColor/PaintAmount on a '
    'dynamic instance of the slot paint instance with its texel paint mask). dimensions_m/bounds_m are the assembled body + wheels '
    'bounds (native check 2.5 cm).')
SCOPE_V3 = (
    ' Traffic v3 (ground_catalog_v3.json) adds two-wheeler rows (V3_*: vehicle_class motorcycle, body_type scooter|motorcycle, two '
    'separated non-steering wheels, rider {kind scooter|motorcycle, anchors_flu_m seat/left_grip/right_grip/left_foot/right_foot, '
    'torso_lean_deg} for the native seated rider); lamp masters take LampLeft/LampRight (per-side indicator) besides LampRadiance.')

# Legacy row taxonomy (from titles/scale bases in ground_catalog.json).
LEGACY = {
    'Ground_Mustang1968': ('sedan', 'vintage', ['north_america']), 'Ground_ChevyS10': ('pickup', 'dated', ['north_america', 'latin_america']),
    'Ground_LancerEvoVII': ('sedan', 'dated', ['east_asia', 'global']), 'Ground_Camaro1969': ('sedan', 'vintage', ['north_america']),
    'Ground_CATForklift': ('special', 'special', ['global']), 'Ground_HummerH2': ('suv', 'dated', ['north_america', 'middle_east']),
    'Ground_GolfMK4': ('hatchback', 'dated', ['europe', 'global']), 'Ground_CRF450R2014': ('motorcycle', 'special', ['global']),
    'Ground_PorscheGT3': ('sedan', 'modern', ['europe', 'north_america']), 'Ground_HEMTTTractor': ('military', 'military', []),
    'Ground_OshkoshM1070': ('military', 'military', []), 'Ground_SU122': ('military', 'military', []), 'Ground_Generic8WheelAPC': ('military', 'military', []),
    'Ground_MahindraMPVI': ('military', 'military', []), 'Ground_M1A1Abrams': ('military', 'military', []),
    'Ground_Tatra8157Tanker': ('truck', 'modern', ['europe']), 'Ground_JeepCherokee': ('suv', 'dated', ['north_america', 'global']),
    'Ground_CrownVictoriaTaxi': ('taxi', 'dated', ['north_america']), 'Ground_DAFXf105Combination': ('truck', 'modern', ['europe']),
    'Ground_Cadillac1980s': ('sedan', 'vintage', ['north_america']), 'Ground_HondaVFR800': ('motorcycle', 'dated', ['global']),
    'Ground_BMWE36': ('sedan', 'dated', ['europe', 'global']), 'Ground_PontiacGTO1967': ('sedan', 'vintage', ['north_america']),
    'Ground_SkylineR34': ('sedan', 'dated', ['east_asia']), 'Ground_Humvee': ('military', 'military', []), 'Ground_MilitaryJeep': ('military', 'military', []),
    'Ground_Challenger1970': ('sedan', 'vintage', ['north_america']), 'Ground_HyundaiGetz': ('hatchback', 'dated', ['global']),
    'Ground_BlueWhiteMuscleCar': ('sedan', 'vintage', ['north_america']), 'Ground_WabiLightningSE': ('bicycle', 'modern', ['global']),
    'Ground_ClassicCityBus': ('bus', 'vintage', ['global']), 'Ground_ChevroletCrewPickup': ('pickup', 'dated', ['north_america', 'latin_america']),
    'Ground_CommerWalkThru': ('van', 'vintage', ['europe']), 'Ground_GenericExcavator': ('special', 'special', ['global']),
    'Ground_FordThamesTrader': ('truck', 'vintage', ['europe']), 'Ground_IZH2715': ('van', 'vintage', ['europe']),
    'Ground_Fiat241InspiredTruck': ('truck', 'vintage', ['europe']), 'Ground_TransitBusSingleDoor': ('bus', 'modern', ['north_america', 'global']),
    'Ground_VolkswagenT1Camper': ('van', 'vintage', ['europe']), 'Ground_ConventionalSleeperTractor': ('truck', 'modern', ['north_america']),
    'Ground_BoxSemiTrailer': ('special', 'special', ['north_america']), 'Ground_VWPassat': ('sedan', 'modern', ['europe', 'global']),
    'Ground_NissanSkylineLegacy': ('sedan', 'dated', ['east_asia']), 'Ground_BMW5GT': ('hatchback', 'modern', ['europe', 'global']),
    'Ground_SkodaSuperb': ('sedan', 'modern', ['europe', 'global']), 'Ground_MercedesAMGGLS': ('suv', 'modern', ['europe', 'north_america', 'middle_east']),
    'Ground_BentleyContinentalGT': ('sedan', 'modern', ['europe', 'north_america']),
}
LAMP_KEYS = {'brake': 'brake_slots', 'tail': 'tail_slots', 'head': 'head_slots', 'indicator': 'indicator_slots', 'reverse': 'reverse_slots',
             'beacon_red': 'beacon_slots', 'beacon_blue': 'beacon_slots'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def v2_row(folder):
    m = json.loads((folder / 'manifest.json').read_bytes())
    u = json.loads((folder / 'unreal_import.json').read_bytes())
    assert u['passed'] and u['manifest_sha256'] == sha(folder / 'manifest.json'), folder
    body = u['parts']['Body']; assert body['sha256'] == m['parts']['Body']['sha256']
    lo, hi = m['geometry']['bounds_flu_m']
    bounds = [[lo[0], -hi[1], lo[2]], [hi[0], -lo[1], hi[2]]]
    slot_index = {r['imported_material_slot_name']: r['index'] for r in body['static_material_readback']}
    mats = {r['slot_name']: r for r in u['materials']}
    lights = {v: [] for v in LAMP_KEYS.values()}
    paint = []
    for name, sl in m['body_slots'].items():
        idx = slot_index[name]
        if sl['role'] in LAMP_KEYS:
            lights[LAMP_KEYS[sl['role']]].append(idx)
        if sl['role'] == 'paint' and mats[name]['kind'] == 'Paint':
            parent = mats[name]['parent']
            paint.append(dict(slot=idx, source_material=next(r['material'] for r in body['static_material_readback'] if r['index'] == idx),
                              template=parent, metallic=float(min(1, max(0, sl['spec'].get('metallic', 0)))), roughness=float(min(1, max(.04, sl['spec'].get('roughness', .5)))),
                              specular=.5, two_sided=mats[name]['two_sided'], instance_of_source=True,
                              paint_reference_linear=mats[name]['paint_reference_linear'], paint_mask=mats[name]['paint_mask']))
    if not lights['brake_slots']:
        lights['brake_slots'] = list(lights['tail_slots'])  # combined stop/tail lamps
    if not lights['tail_slots']:
        lights['tail_slots'] = list(lights['brake_slots'])  # stop lamps double as dim tail lamps at night
    lights = {k: sorted(v) for k, v in lights.items() if v or k != 'beacon_slots'}
    wheels = []
    for w in m['wheels']:
        c = w['centre_flu_m']
        wheels.append(dict(mesh_path=u['parts']['Wheel' + w['template']]['path'], centre_m=[c[0], -c[1], c[2]], radius_m=w['radius_m'], steer=w['steer'], mirror=w['mirror']))
    front = [w['template'] == 'Front' for w in m['wheels']]   # two-wheelers do not steer their wheel mesh (fork is body)
    xs_front = [w['centre_m'][0] for w, f in zip(wheels, front) if f]; xs_rear = [w['centre_m'][0] for w, f in zip(wheels, front) if not f]
    wheelbase = (sum(xs_front) / len(xs_front)) - (sum(xs_rear) / len(xs_rear))
    dims = m['geometry']['dimensions_flu_m']
    return m['id'], dict(
        id=m['id'], title=m['title'], vehicle_class=m['vehicle_class'], body_type=m['body_type'],
        market=dict(steering=m['steering']['side'], steering_basis=m['steering']['basis'], regions=m['market_regions']),
        era=m.get('era', 'modern'), regional_mix_eligible=True, rig='vehicles_v2', mesh_path=body['path'], bounds_m=bounds, dimensions_m=dims,
        wheelbase_m=round(wheelbase, 4), wheelbase_basis='Mean front (steered) minus mean rear wheel-centre x of the separated wheels.',
        wheels=wheels, lights=lights, paint_slots=paint,
        preparation_manifest=rel(folder / 'manifest.json'), preparation_sha256=sha(folder / 'manifest.json'),
        import_report=rel(folder / 'unreal_import.json'), import_sha256=sha(folder / 'unreal_import.json'),
        runtime_ready=True, traffic_eligible=True, traffic_exclusion_reason='',
        scale_basis=dict(kind='class_or_manufacturer_length_prior', description=m['geometry']['length_basis'], uniform_scale=m['geometry']['uniform_scale']),
        triangles=dict(body=m['geometry']['body_triangles'], wheels=m['geometry']['wheel_triangles']),
        credits=m['credits'], provenance=dict(source=m['source'], generator=m['generator']),
        **({'rider': dict(m['rider'], schema='truthtracks_rider_anchors_v3', coordinates='vehicle_flu_m (X forward, Y left, Z up; ground-centre origin)')}
           if m.get('rider') else {}),
        motion_scope='Rigid body on the sampled road-support plane; separate wheels spin by travelled distance and front wheels steer from '
                     'path curvature (visual bicycle model); lamp instances follow braking and night. No tyre, suspension or dynamics calibration.')


def main():
    v1 = json.loads(V1.read_bytes())
    models = {}
    for k, row in v1['models'].items():
        bt, era, regions = LEGACY[k]
        r = dict(row)
        r.update(body_type=bt, era=era, regional_mix_eligible=bool(row.get('traffic_eligible', True)) and era in ('modern', 'dated') and bt not in ('military', 'special', 'motorcycle', 'bicycle'),
                 market=dict(steering='either', steering_basis='Legacy combined mesh; steering side not audited.', regions=regions))
        models[k] = r
    v4 = '--v4' in sys.argv     # vehicles v4 catalogue (+ V4_* rows); v2 / v3 files stay byte-stable for their scenes
    v3 = '--v3' in sys.argv or v4     # traffic v3 catalogue (+ V3_* two-wheelers); the v2 file stays byte-stable for v2 scenes
    if v4:
        for k, why in V4_MIX_DROP.items():
            models[k] = dict(models[k], regional_mix_eligible=False, mix_exclusion_reason='vehicles v4 audit: ' + why)
    for folder in sorted(list(STAGE.glob('V2_*')) + (list(STAGE.glob('V3_*')) if v3 else []) + (list(STAGE.glob('V4_*')) if v4 else [])):
        if (folder / 'unreal_import.json').exists():
            k, row = v2_row(folder); models[k] = row
    out = dict(schema_version=1, passed=True, runtime_ready=all(m['runtime_ready'] for m in models.values()), paint_templates=v1['paint_templates'],
               scope=SCOPE + (SCOPE_V3 if v3 else '') + (SCOPE_V4 if v4 else ''), source_catalog=dict(file=rel(V1), sha256=sha(V1)), models=models)
    dest = OUT_V4 if v4 else OUT_V3 if v3 else OUT
    dest.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(file=rel(dest), models=len(models), v2=sum(1 for m in models.values() if m.get('rig') == 'vehicles_v2'), sha256=sha(dest), bytes=dest.stat().st_size)))


if __name__ == '__main__':
    main()
