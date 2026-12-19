"""MIT. Traffic v2 vehicle preparation: curated CC-BY / CC0 Sketchfab glTF vehicles -> normalized, hash-bound FBX parts.

    .venv/Scripts/python.exe tools/prepare_vehicles_v2.py [--only Id,Id] [--sheet-only]

Per recipe (RECIPES below; sources fetched only through tools/fetch_sketchfab.py, licence re-checked there):
  1. glTF material table -> default roles (alpha BLEND without a colour texture = glass), KHR_texture_transform.
  2. Blender headless (tools/vehicles_v2_blender.py): selection (pack member), forward -> +X, wheel separation
     (front/rear left template meshes, every wheel centre/radius/steer/mirror), uniform scale to the documented
     real-world length, ground-centre origin, lamp/paint/glass material roles, FBX export (catalog axis convention).
  3. Material specs per FBX slot (factors, textures copied by sha256), paint reference colour and paint mask
     (texels near the area-dominant panel colour; 'full' for dedicated paint materials).
  4. Saved/AssetStaging/vehicles_v2/<Id>/manifest.json (hash-bound; the native catalog checks its sha256),
     then tools/import_vehicles_v2_unreal.py imports into /Game/Vehicles/Shared/<Id>/ and writes unreal_import.json,
     then tools/build_ground_catalog_v2.py writes data/assets/vehicles/ground_catalog_v2.json.
  5. Contact sheet reports/screenshots/progress/traffic2_vehicles_blender_sheet.png (Blender previews, 1 m grid).

Dimension references are class priors for generic designs (documented per recipe), manufacturer figures where the
source names a real model. Steering side is recorded only where a steering wheel is modelled ('either' otherwise).
"""
from tt_paths import BLENDER  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/assets/sketchfab_v1'
STAGE = ROOT / 'Saved/AssetStaging/vehicles_v2'
BLENDER = Path(str(BLENDER))
SHOTS = ROOT / 'reports/screenshots/progress'

COMRADE_CARS = '20f9af9b8a404d5cb022ac6fe87f21f5'
COMRADE_CIVIL = '8ff2a13f30914932a70c7950cfa58465'
COMRADE_ROLES = [[r'\|Body(_\d+)?$', 'paint'], [r'\|Optics', 'light_mixed'], [r'\|Glass', 'glass']]
CIVIL_ROLES = [[r'optics', 'light_mixed'], [r'glass_0$|glass_tex_0$', 'opaque'], [r'glass', 'glass']]
UCB_ROLES = [[r'Brakelights', 'brake'], [r'Taillights_UCB|Taillight_UCB', 'tail'], [r'Headlights_UCB', 'head'], [r'Blinkers', 'indicator'],
             [r'Reverse', 'reverse'], [r'Glass|Windshield', 'glass'], [r'\|.*Bodymat', 'paint']]

# id: source, member selection, forward, reference length, taxonomy, market, roles, paint mask, credits title.
RECIPES = {
    'V2_GenericCompactHatch': dict(uid=COMRADE_CARS, body=r'^Compact Body', wheels=r'^Wheel', frame=r'^Compact Body_Body', forward='-Y',
                                   length_m=3.95, length_basis='Class prior: B-segment 5-door hatchback, 3.9-4.1 m (generic design, no real model).',
                                   title='Generic compact hatchback', body_type='hatchback', vehicle_class='car', roles=COMRADE_ROLES, paint_mask='colour'),
    'V2_GenericHatchback': dict(uid=COMRADE_CARS, body=r'^Hatchback Body', wheels=r'^Wheel', frame=r'^Hatchback Body_Body', forward='-Y',
                                length_m=4.25, length_basis='Class prior: C-segment 5-door hatchback, 4.2-4.35 m (generic design).',
                                title='Generic hatchback', body_type='hatchback', vehicle_class='car', roles=COMRADE_ROLES, paint_mask='colour'),
    'V2_GenericSedan': dict(uid=COMRADE_CARS, body=r'^Sedan Body', wheels=r'^Wheel', frame=r'^Sedan Body_Body', forward='-Y',
                            length_m=4.70, length_basis='Class prior: D-segment saloon, 4.6-4.85 m (generic design).',
                            title='Generic sedan', body_type='sedan', vehicle_class='car', roles=COMRADE_ROLES, paint_mask='colour'),
    'V2_GenericWagon': dict(uid=COMRADE_CARS, body=r'^Wagon Body', wheels=r'^Wheel', frame=r'^Wagon Body_Body', forward='-Y',
                            length_m=4.75, length_basis='Class prior: D-segment estate, 4.65-4.9 m (generic design).',
                            title='Generic estate car', body_type='sedan', vehicle_class='car', roles=COMRADE_ROLES, paint_mask='colour'),
    'V2_GenericSUV': dict(uid=COMRADE_CARS, body=r'^SUV Body', wheels=r'^Wheel', frame=r'^SUV Body_Body', forward='-Y',
                          length_m=5.10, length_basis='Class prior: full-size body-on-frame SUV, 5.0-5.2 m (generic design).',
                          title='Generic full-size SUV', body_type='suv', vehicle_class='car', roles=COMRADE_ROLES, paint_mask='colour'),
    'V2_GenericPickup': dict(uid=COMRADE_CARS, body=r'^Pickup Body', wheels=r'^Wheel', frame=r'^Pickup Body_Body', forward='-Y',
                             length_m=5.85, length_basis='Class prior: full-size crew-cab short-bed pickup, 5.8-5.9 m (generic design).',
                             title='Generic full-size crew-cab pickup', body_type='pickup', vehicle_class='car', roles=COMRADE_ROLES, paint_mask='colour'),
    'V2_GenericTaxiSedan': dict(uid=COMRADE_CIVIL, body=r'^taxi_', wheel_loose=r'^taxi_taxi_0', frame=r'^taxi_taxi_0', forward='-Y',
                                length_m=5.30, length_basis='Class prior: large North-American body-on-frame sedan used as taxi, 5.2-5.4 m (generic design).',
                                title='Generic taxi sedan', body_type='taxi', vehicle_class='car', roles=[[r'\|taxi$', 'paint']] + CIVIL_ROLES, paint_mask='colour'),
    'V2_GenericCityBus': dict(uid=COMRADE_CIVIL, body=r'^citybus_', wheel_loose=r'^citybus_citybus_0', frame=r'^citybus_citybus_0', forward='-Y',
                              length_m=12.0, length_basis='Class prior: standard rigid two-axle city bus, 12.0 m.',
                              title='Generic city bus', body_type='bus', vehicle_class='bus', roles=CIVIL_ROLES),
    'V2_GenericCargoVan': dict(uid=COMRADE_CIVIL, body=r'^postvan_', wheel_loose=r'^postvan_postvan_0', frame=r'^postvan_postvan_0', forward='-Y',
                               length_m=5.69, length_basis='Class prior: full-size North-American cargo van, regular wheelbase, 5.6-5.8 m (generic design).',
                               title='Generic full-size cargo van', body_type='van', vehicle_class='van',
                               roles=[[r'postvan_decal', 'drop'], [r'\|postvan$', 'paint']] + CIVIL_ROLES, paint_mask='colour'),
    'V2_Ace11Hatch': dict(uid='055ff8a21b8d4d279debca089e2fafcd', body=r'.', wheels=r'WheelStock', exclude=r'Numberplate', forward='+X', length_m=4.04,
                          length_basis='Class prior: 2010s B-segment hatchback, 4.0-4.1 m (fictional design inspired by that class).',
                          title="Ace '11 hatchback", body_type='hatchback', vehicle_class='car', roles=UCB_ROLES, paint_mask='full', steering_from=r'Steering_Wheel'),
    'V2_LCT3000Truck': dict(uid='3be03b6a43aa41898c9ca806b8787052', body=r'.', wheels=r'WheelStock', exclude=r'Numberplate', forward='+X', length_m=6.0,
                            length_basis='Class prior: Japanese-built 3.5-7.5 t cab-over light truck with box body, 5.9-6.2 m (fictional design).',
                            title="LCT 3000 '07 cab-over box truck", body_type='truck', vehicle_class='truck', roles=UCB_ROLES, paint_mask='full',
                            steering_from=r'Steering_Wheel'),
    'V2_CoupeSUV': dict(uid='edc994ad28ed438cb365c0e0389ac177', body=r'.', wheels=r'^Wheel_', exclude=r'^Shadow', forward='-Y', length_m=4.75,
                        length_basis='Class prior: compact coupe-style crossover SUV, 4.7-4.8 m (generic design).',
                        title='Generic coupe-style crossover SUV', body_type='suv', vehicle_class='car', roles=[[r'\|Body$', 'paint'], [r'\|Glass', 'glass']],
                        paint_mask='colour', lamp_scan=['Texture']),
    'V2_BoxTruck': dict(uid='b0e8788b6b774fe3a18eda1895a2b8fe', body=r'.', wheel_loose=r'^Truck_TruckMt', forward='-Y', length_m=7.0,
                        length_basis='Class prior: class 4-5 low-cab-forward truck with 16 ft box body, 6.9-7.3 m (generic design).',
                        title='Box truck', body_type='truck', vehicle_class='truck', roles=[[r'glassmt', 'glass']], lamp_scan=['TruckMt']),
    'V2_AutoRickshaw': dict(uid='0bdfdf97a0f248008806840f7188367c', body=r'.', wheels=r'^Rin', wheel_loose=r'^Rin', forward='-Y', length_m=2.635,
                            length_basis='Manufacturer class reference: Bajaj RE three-wheeler, 2635 mm overall length.',
                            title='Auto-rickshaw (tuk-tuk)', body_type='auto_rickshaw', vehicle_class='car', roles=[[r'\|Glass', 'glass']],
                            lamp_scan=['Body_01']),
    'V2_HiAceMinibus': dict(uid='f83b4ed4d8534efb81def77b6c1b642d', body=r'.', wheels=r'wheel', forward='-Y', length_m=4.695,
                            length_basis='Manufacturer reference: Toyota HiAce (H200) standard-body van, 4695 mm overall length.',
                            title='2013 Toyota HiAce van (low poly)', body_type='minibus', vehicle_class='van', paint_mask='full',
                            roles=[[r'\|base$', 'paint'], [r'\|brake_lights|third_brake', 'brake'], [r'\|tail_light_glass$', 'tail'],
                                   [r'tail_light_glass_white|reverse_lights', 'reverse'], [r'\|headlight', 'head'], [r'indicator_light', 'indicator'],
                                   [r'\|glass', 'glass']]),
    'V2_DailyMinibus': dict(uid='3f7d73f4cddf40ef8c00d2d35513baa7', body=r'.', wheels=r'(?<!steering)_wheel', exclude=r'shadow', forward='+Y', length_m=6.65, steering_from=r'steering_wheel',
                            length_basis='Class prior: long-wheelbase high-roof 3.5-5 t minibus (Iveco Daily 2nd generation class), 6.4-6.9 m.',
                            title='Iveco Daily 2nd gen minibus', body_type='minibus', vehicle_class='van', paint_mask='full',
                            roles=[[r'\|base_color', 'paint'], [r'red_glass', 'tail'], [r'orange_glass', 'indicator'], [r'^body_lamps', 'light_mixed'],
                                   [r'shadow', 'drop']]),
}
# traffic v3 two-wheelers (CC-BY-4.0, original uploads; two 'Traffic Rider' game-model uploads were rejected for unclear
# authorship). Two separated wheels (no steering yaw: the fork/handlebar is part of the body), rider contact anchors.
TWO_WHEEL = dict(min_wheels=2, front_steer=False, vehicle_class='motorcycle', min_tyre_ratio=.6)
RECIPES.update({
    'V3_ScooterVario': dict(uid='6c67aa3f3c60455ba12780f442c65a81', body=r'.', wheels=r'^wheel\.vario', forward='-Y', length_m=1.919,
                            length_basis='Manufacturer class reference: Honda Vario 125/150 automatic scooter, 1919 mm overall length (fan-made style model).',
                            title='Automatic scooter (Vario style)', body_type='scooter', roles=[[r'^body\.vario', 'paint']], paint_mask='colour',
                            lamp_scan=['material'], unsteer=dict(objects=r'^stang|^wheel\.vario_var', wheel=r'^wheel\.vario_var', rake_deg=26.),
                            rider=dict(kind='scooter', seat_from_front_m=.22, torso_lean_deg=6.), **TWO_WHEEL),
    'V3_ScooterVino': dict(uid='46780b20bca2462e95d314227623ae66', body=r'.', wheel_mats=r'^wheeltxt$|^WheelSilver$', forward='-Y', length_m=1.675,
                           length_basis='Manufacturer reference: Yamaha Vino 50 (XC50, 2004), 1675 mm overall length.',
                           title='Retro 50 cc scooter (Yamaha Vino 50)', body_type='scooter',
                           roles=[[r'^Object_50\|', 'opaque'], [r'^Object_17\|', 'head'], [r'\|LightRed', 'brake'], [r'\|LightOrange\.00[34]$', 'opaque'],
                                  [r'\|LightOrange', 'indicator'], [r'\|MainBodyBeigeWhite', 'paint']], paint_mask='full',
                           rider=dict(kind='scooter', seat_from_front_m=.2, torso_lean_deg=4.), **TWO_WHEEL),
    'V3_ScooterXmax': dict(uid='b91a844ea42740f8a298574975806445', body=r'.', wheels=r'^Pneu', wheel_loose=r'^Pneu', weld=.0005, forward='-Y', length_m=2.185,
                           length_basis='Manufacturer class reference: Yamaha XMAX 300 maxi-scooter, 2185 mm overall length.',
                           title='Maxi-scooter (Yamaha XMAX)', body_type='scooter', roles=[[r'^Chassis', 'paint']], paint_mask='colour',
                           lamp_scan=['Material'], rider=dict(kind='scooter', seat_x=-.22, torso_lean_deg=6., overrides={'left_foot': [.22, .17, .40], 'right_foot': [.22, -.17, .40]}), **TWO_WHEEL),
    'V3_MotorcycleFZ16': dict(uid='c522b1bae9c2425db12d435ecb5e8783', body=r'.', exclude=r'^Cube', wheel_mats=r'^(Rubber|CastIronBlack|RedPaint)$',
                              wheel_loose=r'^Wheel_', forward='+X', length_m=1.975,
                              length_basis='Manufacturer reference: Yamaha FZ16 (FZ-S) 150 cc street motorcycle, 1975 mm overall length.',
                              title='150 cc street motorcycle (Yamaha FZ16)', body_type='motorcycle',
                              roles=[[r'\|RedGlass', 'brake'], [r'\|OranjeGlass', 'indicator'], [r'\|Glass$', 'head'], [r'\|BodyPaint', 'paint']],
                              paint_mask='full', rider=dict(kind='motorcycle', seat_from_front_m=.15, seat_max_frac=.42, torso_lean_deg=14.), **TWO_WHEEL),
})

# vehicles v4 (docs/VEHICLES_V4.md): more body types and service vehicles. CC-BY-4.0 original uploads only (the uploaders'
# own designs: Daniel Zhabotinsky's fictional 'UCB' series, Comrade1280's generic civil service pack, mk2design, ahadika).
# Source number plates are dropped (tools/vehicle_plates_v1.py adds generated region plates natively).
RECIPES.update({
    'V4_FairheavenWagon': dict(uid='aa0becb6e854422596cac6b21bf79787', body=r'.', wheels=r'WheelStock', exclude=r'Numberplate', forward='+X', length_m=4.95,
                               length_basis='Class prior: early-1980s North-American mid-size station wagon, 4.9-5.0 m (fictional design).',
                               title="Fairheaven SW '84 station wagon", body_type='sedan', vehicle_class='car', roles=[[r'Headlights\d*_UCB', 'head']] + UCB_ROLES, paint_mask='full',
                               steering_from=r'Steering_Wheel', era='dated'),
    'V4_Kiri86Sedan': dict(uid='5c17c582ef9549798f694b660feea42a', body=r'.', wheels=r'_Wheel_', exclude=r'Numberplate', forward='+X', length_m=4.3,
                           length_basis='Class prior: 1980s Japanese compact saloon, 4.2-4.4 m (fictional design).',
                           title="Kiri '86 compact sedan", body_type='sedan', vehicle_class='car', roles=UCB_ROLES, paint_mask='full',
                           steering_from=r'Steering_Wheel', era='dated'),
    'V4_Milano95Hatch': dict(uid='122a22d210234596ad23623588d0d166', body=r'.', wheels=r'WheelStock', exclude=r'Numberplate', forward='+X', length_m=3.8,
                             length_basis='Class prior: mid-1990s European B-segment 3-door hatchback, 3.75-3.85 m (fictional design).',
                             title="Milano '95 compact hatchback", body_type='hatchback', vehicle_class='car', roles=UCB_ROLES, paint_mask='full',
                             steering_from=r'Steering_Wheel', era='dated'),
    'V4_Shvan92Van': dict(uid='09d718c9cf72401b8534d265a06a803f', body=r'.', wheels=r'WheelStock', exclude=r'Numberplate', forward='+X', length_m=5.3,
                          length_basis='Class prior: 1990s North-American full-size panel van, short wheelbase, 5.2-5.4 m (fictional design).',
                          title="Shvan '92 panel van", body_type='van', vehicle_class='van', roles=UCB_ROLES, paint_mask='full',
                          steering_from=r'Steering_Wheel', era='dated'),
    'V4_PoliceSUV': dict(uid='259fc16c23d548ba8d5802c563d8ebdc', body=r'.', wheels=r'^Wheel_', exclude=r'^Shadow', forward='-Y', length_m=5.05,
                         length_basis='Class prior: mid-size police utility SUV, 5.0-5.1 m (generic design).',
                         title='Generic police SUV', body_type='police', vehicle_class='car',
                         roles=[[r'Police_Glass_Red', 'beacon_red'], [r'Police_Glass_Blue', 'beacon_blue'], [r'\|Glass', 'glass']],
                         lamp_scan=['Texture'], era='modern'),
    'V4_KeiCar': dict(uid='6689ab2bf0f244808efcbe6baf31b7de', body=r'.', wheels=r'^Object_[78]', wheel_loose=r'^Object_[78]', forward='-Y', length_m=3.395,
                      length_basis='Regulation: Japanese kei car maximum overall length 3.40 m (generic tall-wagon design).',
                      title='Generic kei car (tall wagon)', body_type='kei', vehicle_class='car',
                      roles=[[r'\|body$', 'paint'], [r'\|glass$', 'glass'], [r'\|headlamp$', 'head'], [r'\|taillight$', 'tail']], paint_mask='full', era='modern'),
})
CIVIL_V4 = dict(uid=COMRADE_CIVIL, forward='-Y', roles=CIVIL_ROLES, era='modern')
for _id, _p, _first, _len, _basis, _title, _bt, _vc in (
        ('V4_CivilAmbulance', 'ambulance_', 'ambulance_ambulance_0', 6.6, 'Class prior: North-American Type III cutaway-van ambulance, 6.4-6.9 m (generic design).', 'Generic ambulance', 'ambulance', 'van'),
        ('V4_CivilPoliceSedan', 'police_sedan_', 'police_sedan_police_sedan_0', 5.1, 'Class prior: North-American full-size police sedan, 5.0-5.3 m (generic design).', 'Generic police sedan', 'police', 'car'),
        ('V4_CivilFireTruck', 'fire_truck_', 'fire_truck_firetruck_0', 9.5, 'Class prior: custom-cab fire engine (pumper), 9-10.5 m (generic design).', 'Generic fire engine', 'fire_truck', 'truck'),
        ('V4_CivilGarbageTruck', 'garbage_truck_', 'garbage_truck_garbagetruck_tex_0', 9.0, 'Class prior: rear-loader refuse truck on a heavy chassis, 8.5-9.5 m (generic design).', 'Generic refuse truck', 'garbage_truck', 'truck'),
        ('V4_CivilSchoolBus', 'school_bus_', 'school_bus_schoolbus_tex_0', 11.5, 'Class prior: North-American conventional (type C) school bus, 10.5-12 m (generic design).', 'Generic school bus', 'school_bus', 'bus'),
        ('V4_CivilTowTruck', 'towtruck_', 'towtruck_towtruck_0', 6.8, 'Class prior: medium-duty wheel-lift tow truck, 6.5-7.5 m (generic design).', 'Generic tow truck', 'tow_truck', 'truck')):
    RECIPES[_id] = dict(CIVIL_V4, body='^' + _p, wheel_loose='^' + _first, frame='^' + _first, length_m=_len, length_basis=_basis, title=_title,
                        body_type=_bt, vehicle_class=_vc)

# Coarse market tags: steering side is decided per row from the modelled steering wheel; regions are design-origin priors.
MARKETS = {
    'V2_GenericCompactHatch': ['global'], 'V2_GenericHatchback': ['global'], 'V2_GenericSedan': ['global'], 'V2_GenericWagon': ['europe', 'global'],
    'V2_GenericSUV': ['north_america', 'middle_east'], 'V2_GenericPickup': ['north_america', 'middle_east', 'latin_america', 'oceania'],
    'V2_GenericTaxiSedan': ['north_america'], 'V2_GenericCityBus': ['global'], 'V2_GenericCargoVan': ['north_america'],
    'V2_Ace11Hatch': ['global'], 'V2_LCT3000Truck': ['east_asia', 'south_asia', 'east_africa', 'southern_africa', 'oceania', 'latin_america', 'middle_east', 'europe'],
    'V2_CoupeSUV': ['europe', 'north_america', 'middle_east', 'east_asia'], 'V2_BoxTruck': ['north_america', 'latin_america', 'global'],
    'V2_AutoRickshaw': ['south_asia', 'east_africa', 'southeast_asia'], 'V2_HiAceMinibus': ['east_africa', 'southern_africa', 'east_asia', 'south_asia', 'southeast_asia', 'oceania', 'middle_east', 'latin_america'],
    'V2_DailyMinibus': ['europe', 'east_africa', 'southern_africa', 'middle_east', 'latin_america'],
    'V3_ScooterVario': ['southeast_asia', 'south_asia'], 'V3_ScooterXmax': ['europe', 'southeast_asia', 'east_asia', 'global'],
    'V3_ScooterVino': ['east_asia', 'europe', 'north_america', 'oceania', 'southeast_asia'],
    'V3_MotorcycleFZ16': ['south_asia', 'southeast_asia', 'latin_america', 'east_africa', 'africa', 'middle_east', 'global'],
    'V4_FairheavenWagon': ['north_america', 'latin_america', 'middle_east', 'africa', 'east_africa'],
    'V4_Kiri86Sedan': ['east_asia', 'southeast_asia', 'south_asia', 'africa', 'east_africa', 'southern_africa', 'latin_america', 'middle_east', 'oceania'],
    'V4_Milano95Hatch': ['europe', 'latin_america', 'africa', 'middle_east', 'southern_africa'],
    'V4_Shvan92Van': ['north_america', 'latin_america', 'middle_east'],
    'V4_PoliceSUV': ['north_america', 'europe', 'middle_east', 'oceania', 'global'],
    'V4_KeiCar': ['east_asia'],
    'V4_CivilAmbulance': ['north_america', 'latin_america', 'middle_east', 'global'], 'V4_CivilPoliceSedan': ['north_america', 'latin_america'],
    'V4_CivilFireTruck': ['north_america', 'latin_america', 'global'], 'V4_CivilGarbageTruck': ['north_america', 'latin_america', 'global'],
    'V4_CivilSchoolBus': ['north_america'], 'V4_CivilTowTruck': ['north_america', 'latin_america', 'global'],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def gltf_tables(folder):
    gltf = json.loads((folder / 'scene.gltf').read_text(encoding='utf-8'))
    defaults, uvt, mats = {}, {}, {}
    for m in gltf.get('materials', []):
        name = m.get('name') or 'material'
        p = m.get('pbrMetallicRoughness', {})
        defaults[name] = 'glass' if m.get('alphaMode') == 'BLEND' and 'baseColorTexture' not in p else 'opaque'
        t = (p.get('baseColorTexture') or {}).get('extensions', {}).get('KHR_texture_transform')
        if t:
            uvt[name] = [*(t.get('offset') or [0, 0]), *(t.get('scale') or [1, 1]), t.get('rotation', 0.)]
        mats[name] = m
    return gltf, defaults, uvt, mats


def image_path(gltf, folder, texinfo):
    if not texinfo:
        return None
    src = gltf['textures'][texinfo['index']]['source']
    return folder / gltf['images'][src]['uri'].replace('%20', ' ')


def copy_texture(path, out):
    digest = sha(path)
    target = out / 'textures' / (digest[:16] + path.suffix.lower())
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(path, target)
    return dict(file=rel(target), sha256=digest)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def paint_reference(texture, samples, mode, out, k):
    """Area-dominant panel colour of a textured paint slot and a texel mask of that colour (Lab-free chroma test)."""
    img = np.asarray(Image.open(texture).convert('RGB'), dtype=np.float64) / 255.
    h, w, _ = img.shape
    s = np.asarray(samples, dtype=np.float64)
    px = s[:, 5:8]  # texel sRGB sampled in Blender through the exported UV channel
    # Upward-facing upper panels (roof, bonnet, boot lid) carry the body colour; underbody/interior faces share atlases.
    upper = (s[:, 3] > .3) & (s[:, 4] > .5 * s[:, 4].max())
    area = s[:, 2] * (upper if upper.any() and s[upper, 2].sum() > .05 * s[:, 2].sum() else 1)
    dark = px.sum(1) < .15  # unlit gaps, tyre wells and interiors share atlases; a black car keeps >85 % dark area
    if area[~dark].sum() > .15 * area.sum():
        area = area * ~dark
    q = np.clip((px * 8).astype(int), 0, 7); key = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    hist = np.bincount(key, weights=area, minlength=512)
    best = hist.argmax(); sel = key == best
    ref = (px[sel] * area[sel, None]).sum(0) / area[sel].sum()
    share = float(hist[best] / area.sum())
    ref_lin = srgb_to_linear(ref); ref_lum = float(ref_lin @ [.2126, .7152, .0722])
    if mode == 'full':
        mask = None
    else:
        small = Image.fromarray((img * 255).astype(np.uint8))
        if max(w, h) > 1024:
            small = small.resize((min(w, 1024), min(h, 1024)), Image.BILINEAR)
        a = np.asarray(small, dtype=np.float64) / 255.
        lum_a = a.mean(-1) + 1e-4; lum_r = ref.mean() + 1e-4
        chroma = np.linalg.norm(a / lum_a[..., None] - ref / lum_r, axis=-1)
        ratio = lum_a / lum_r
        m = (chroma < .22) & (ratio > .45) & (ratio < 1.9)
        mask_img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1))
        path = out / 'textures' / f'paint_mask_{k:02d}.png'; mask_img.save(path)
        mask = dict(file=rel(path), sha256=sha(path), coverage=round(float(m.mean()), 4))
    return dict(reference_srgb=[round(float(x), 4) for x in ref], reference_linear=[round(float(x), 5) for x in ref_lin], reference_luminance=round(ref_lum, 5),
                dominant_area_share=round(share, 3), mask=mask)


def material_spec(gltf, folder, m, out):
    p = m.get('pbrMetallicRoughness', {}) if m else {}
    spec = dict(base_color=[float(x) for x in (p.get('baseColorFactor') or [1, 1, 1, 1])],
                metallic=float(p.get('metallicFactor', 1.0 if m else 0.)), roughness=float(p.get('roughnessFactor', 1.0 if m else .5)),
                alpha_mode=(m or {}).get('alphaMode', 'OPAQUE'), double_sided=bool((m or {}).get('doubleSided', False)))
    for key, info in (('base_color_texture', p.get('baseColorTexture')), ('metallic_roughness_texture', p.get('metallicRoughnessTexture')),
                      ('normal_texture', (m or {}).get('normalTexture')), ('emissive_texture', (m or {}).get('emissiveTexture'))):
        path = image_path(gltf, folder, info)
        if path and path.exists():
            spec[key] = copy_texture(path, out)
    if m and m.get('emissiveFactor'):
        spec['emissive_factor'] = m['emissiveFactor']
    return spec


def run(id_, r):
    folder = SRC / r['uid'] / 'extracted'
    out = STAGE / id_
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    gltf, defaults, uvt, mats = gltf_tables(folder)
    job = dict(gltf=str(folder / 'scene.gltf'), out_dir=str(out), id=id_, forward=r['forward'], length_m=r['length_m'],
               body=r['body'], wheels=r.get('wheels'), exclude=r.get('exclude'), wheel_loose=r.get('wheel_loose'), frame=r.get('frame'),
               roles=r.get('roles', []), steering_from=r.get('steering_from'), material_defaults=defaults, uv_transforms=uvt, lamp_scan=r.get('lamp_scan', []),
               **{k: r[k] for k in ('min_wheels', 'front_steer', 'wheel_mats', 'exclude_mats', 'unsteer', 'rider', 'weld', 'min_tyre_ratio') if k in r})
    (out / 'job.json').write_text(json.dumps(job, indent=1))
    log = out / 'blender.log'
    with log.open('w', encoding='utf-8') as stream:
        code = subprocess.run([str(BLENDER), '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(ROOT / 'tools/vehicles_v2_blender.py'), '--', str(out / 'job.json')],
                              stdout=stream, stderr=subprocess.STDOUT, timeout=1800).returncode
    if code:
        raise SystemExit(f'{id_}: Blender failed, see {log}')
    rep = json.loads((out / 'blender_report.json').read_text())
    prov = json.loads((SRC / r['uid'] / 'provenance.json').read_text(encoding='utf-8'))
    slots = {}
    for k, sl in enumerate(rep['body']['slots']):
        spec = material_spec(gltf, folder, mats.get(sl['source_material']), out)
        if sl['role'] == 'paint':
            tex = spec.get('base_color_texture')
            if tex and sl.get('paint_samples'):
                samples = json.loads((out / sl['paint_samples']).read_text())
                spec['paint'] = paint_reference(ROOT / tex['file'], samples, r.get('paint_mask', 'colour'), out, k)
            else:
                lin = spec['base_color'][:3]
                spec['paint'] = dict(reference_linear=lin, reference_luminance=round(float(np.dot(lin, [.2126, .7152, .0722])), 5), mask=None, dominant_area_share=1.)
            if spec['paint']['reference_luminance'] < .012:
                spec['paint']['disabled_reason'] = 'Near-black reference colour: a colour mask cannot separate paint from trim; source appearance kept.'
        slots[sl['name']] = dict(sl, spec=spec)
    wheel_slots = {}
    for role, wt in rep['wheel_templates'].items():
        for sl in wt['slots']:
            src = sl['source_material']
            # wheels cut from a body mesh carry the body's prepared slot name: inherit that slot's spec (atlas texture)
            spec = {k: v for k, v in slots[src]['spec'].items() if k != 'paint'} if src not in mats and src in slots else material_spec(gltf, folder, mats.get(src), out)
            wheel_slots[sl['name']] = dict(sl, spec=spec)
    parts = {}
    for name in ['Body'] + ['Wheel' + k for k in rep['wheel_templates']]:
        f = out / f'{id_}_{name}.fbx'
        b = rep['body']['bounds_local_m'] if name == 'Body' else rep['wheel_templates'][name[5:]]['bounds_local_m']
        parts[name] = dict(file=rel(f), sha256=sha(f), bytes=f.stat().st_size, bounds_local_m=b)
    lo, hi = rep['assembled_bounds_flu_m']
    manifest = dict(schema='truthtracks_vehicle_v2_preparation_v1', id=id_, passed=True, title=r['title'],
                    source=dict(file=rel(folder / 'scene.gltf'), sha256=sha(folder / 'scene.gltf'), archive_sha256=prov['archive_sha256'], sketchfab_uid=r['uid']),
                    recipe=dict({k: v for k, v in r.items() if k not in ('title',)}, job_sha256=sha(out / 'job.json')),
                    generator=dict(files={f: sha(ROOT / f) for f in ('tools/prepare_vehicles_v2.py', 'tools/vehicles_v2_blender.py')}),
                    geometry=dict(uniform_scale=rep['scale'], frame_yaw_deg=rep['frame_yaw_deg'], bounds_flu_m=[lo, hi], dimensions_flu_m=[hi[i] - lo[i] for i in range(3)],
                                  length_basis=r['length_basis'], origin='ground_center (assembled body + wheels bounds centred in X/Y, min Z = 0)',
                                  source_triangles=rep['source_tris'], body_triangles=rep['body']['tris'],
                                  wheel_triangles={k: v['tris'] for k, v in rep['wheel_templates'].items()}),
                    parts=parts, body_slots=slots, wheel_slots=wheel_slots, wheels=rep['wheels'], lamp_scan=rep.get('lamp_scan'), steering=rep['steering'], warnings=rep['warnings'],
                    credits=dict(asset_id=id_, title=r['title'], source_title=prov['name'], author=prov['author'], author_profile=prov.get('author_profile'),
                                 source_url=prov['source_url'], license_id=prov['license'],
                                 license_url={'CC-BY-4.0': 'https://creativecommons.org/licenses/by/4.0/', 'CC0-1.0': 'https://creativecommons.org/publicdomain/zero/1.0/'}[prov['license']],
                                 attribution=prov['attribution'],
                                 changes=['Selected one vehicle from the source scene' if r.get('frame') else 'Selected the vehicle meshes of the source scene',
                                          'Uniformly scaled to the documented reference length; origin moved to the ground centre; X-forward Z-up axes',
                                          'Wheels separated into front/rear template meshes with recorded centres; lamp, glass and paint material roles assigned',
                                          'Paint recolouring mask derived from the source texture; materials rebuilt as Unreal material instances']),
                    market_regions=MARKETS[id_], body_type=r['body_type'], vehicle_class=r['vehicle_class'], era=r.get('era', 'modern'),
                    **({'rider': rep['rider'], 'unsteer_deg': rep.get('unsteer_deg', 0.)} if rep.get('rider') else {}))
    if rep.get('unsteer_deg'):
        manifest['credits']['changes'].append(f"Handlebar/front wheel assembly rotated back to straight ahead about the raked steering axis ({rep['unsteer_deg']:+.1f} deg)")
    path = out / 'manifest.json'; path.write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(id=id_, wheels=len(rep['wheels']), dims=[round(x, 3) for x in manifest['geometry']['dimensions_flu_m']],
                          slots={s['role'] for s in slots.values()} and sorted({s['role'] for s in slots.values()}), lamp_scan=rep.get('lamp_scan'), warnings=rep['warnings'])))
    return manifest


def sheet(ids):
    SHOTS.mkdir(parents=True, exist_ok=True)
    W, H = 640, 400; cols = 4; rows = (len(ids) + cols - 1) // cols
    img = Image.new('RGB', (W * cols, H * rows), (40, 40, 44)); d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype('arial.ttf', 18)
    except OSError:
        font = None
    for i, id_ in enumerate(ids):
        p = STAGE / id_ / 'preview_0.png'
        m = json.loads((STAGE / id_ / 'manifest.json').read_text())
        if p.exists():
            img.paste(Image.open(p).convert('RGB'), ((i % cols) * W, (i // cols) * H))
        dims = m['geometry']['dimensions_flu_m']
        d.text(((i % cols) * W + 8, (i // cols) * H + 6), f"{id_}  {m['body_type']}  {dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f} m  wheels={len(m['wheels'])}",
               fill=(255, 255, 255), font=font)
    out = SHOTS / 'traffic2_vehicles_blender_sheet.png'; img.save(out); print('sheet', out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only'); ap.add_argument('--sheet-only', action='store_true'); a = ap.parse_args()
    ids = a.only.split(',') if a.only else list(RECIPES)
    if not a.sheet_only:
        for id_ in ids:
            run(id_, RECIPES[id_])
    sheet([i for i in RECIPES if (STAGE / i / 'manifest.json').exists()])


if __name__ == '__main__':
    main()
