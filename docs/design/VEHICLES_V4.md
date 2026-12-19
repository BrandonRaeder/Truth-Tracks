# Vehicles v4: road vehicle, two-wheeler and aircraft fidelity (2026-10-21)

Audit and upgrade of the vehicle / aircraft models in use. Everything is generic and catalogue-driven; nothing is
scene-specific. Previews: `$TT_WORK_ROOT\Saved\Runs\_previews\vehicle_lineup_v1_{before,after}_*.jpg`,
`vehicles_v4_*`.

## Line-up sheet (tools/vehicle_lineup_v1.py)

Native UE line-up of every traffic-eligible road vehicle / two-wheeler (ground catalogue) and every airport-operations
aircraft: unchanged assets on an 18 % grey deck 1000 m above the Alki scene, one dataset export with a version-2 camera
path holding each pose for two frames (side from the right, 3/4 front-right, top). Asset-default materials, i.e. the
assets themselves without the per-vehicle randomiser. Review fixture map `/Game/Maps/AssetReview/VehicleLineupV1`.

    .venv/Scripts/python.exe tools/vehicle_lineup_v1.py plan --tag after [--catalog data/assets/vehicles/ground_catalog_v4.json]
    .venv/Scripts/python.exe tools/ue_lock.py --label vehicles -- bash -c ".venv/Scripts/python.exe tools/vehicle_lineup_v1.py build --tag after && .venv/Scripts/python.exe tools/vehicle_lineup_v1.py render --tag after"
    .venv/Scripts/python.exe tools/vehicle_lineup_v1.py sheet --tag after

## Audit findings (before)

Line-up `vehicle_lineup_v1_before_01..06.jpg` (all traffic-eligible road vehicles, two-wheelers and airport aircraft):
* real-carrier branding on the A320 source (wordmark, flag, registration);
* white tyres on several traffic v2 / v3 rows whose separated wheels lost their source material;
* airliners / regional / business jets in cruise configuration (no landing gear) on the apron;
* no number plates on any rigged road vehicle;
* plain-white airframes (777, 747, Dash 8, Learjet 75, Falcon 50) with no livery at all;
* service vehicles and kei cars in the general mix of regions where they do not belong.

## Upgrades

* **Fictional liveries v1** (`tools/aircraft_livery_v1.py`): the A320 atlas repainted in a fictional palette,
  branding erased (same texture asset paths).
* **Fictional liveries v2** (`tools/aircraft_livery_v2.py`, 2026-10-25): a `LiveryV2` node on the 41 base materials of
  the 777 / 747 / Dash 8 / Learjet 75 / Falcon 50 bodies paints a tail fin, a cheatline and (70 %) a grey or carrier-
  colour belly on white paint only, zoned from the mesh's own local bounds and the catalogue length (fuselage diameter
  0.085-0.09 x length, belly clearance 0.03 x length + 0.3 m); 10 fictional schemes picked per instance
  (PerInstanceRandom; single actors scheme 0). Windows, doors, markings, wings, nacelles and stabilisers keep their
  colour. Preview `vehicle_lineup_v1_after2_06.jpg`.
* **Wheels** (`tools/vehicle_wheel_fix_v1.py`): wheel material instances of 6 rows re-bound to their body slot.
* **Landing gear** (`tools/aircraft_gear_v1.py`, sidecar `aircraft_gear_v1.json`): gear sets from type-level
  arrangement figures on the bodies' own underside.
* **Number plates** (`tools/vehicle_plates_v1.py`, sidecar `vehicle_plates_v1.json`): generated region-format plates
  (never real registrations) on rigged road vehicles and two-wheelers.
* **Paint** (`author_vehicle_materials_v3.py`): clear-coat layer, finer flakes; per-side lamp emission.
* **Regional fleets**: `prepare_traffic_v3.py --vehicles-v4` mixes from catalogue v4 with service vehicles, kei cars and
  the audited legacy rows removed from the general mix.
* **Instanced use** (`tools/fix_instanced_usage_v1.py`): every vehicle / aircraft / boat / rail base material carries
  the ISM usage, so HISM users (removed-object re-population) render the asset's materials.

## Asset paths / catalogue stability (for object placement and other users)

* No existing asset path, catalogue row or catalogue file changed. `ground_catalog_v2.json` / `v3.json` are byte-identical;
  prepared scenes keep their hash bindings. New rows live in `data/assets/vehicles/ground_catalog_v4.json`
  (all v3 rows + `V4_*`); new meshes under `/Game/Vehicles/Shared/V4_*`.
* In-place asset edits (same paths): the A320 livery textures (`T_deade5f98e3cad94_sRGB`, `T_ff38ec5a0f904e9e_sRGB` now hold
  the fictional livery), the wheel material instances of V2_BoxTruck / GenericCargoVan / GenericCityBus / GenericTaxiSedan /
  V3_MotorcycleFZ16 / V3_ScooterVino (body atlas texture restored), the v2 paint masters (finer flakes).
* Sidecars read natively, keyed by model id: `data/assets/vehicles/vehicle_plates_v1.json` (plates),
  `data/assets/vehicles/aircraft_gear_v1.json` (landing gear). `-TTNoPlates` disables plates.
* Opt-in traffic: `tools/prepare_traffic_v3.py <scene> --vehicles-v4` (vehicle mix from catalogue v4 with service vehicles,
  kei cars and the audited legacy rows removed from the mix). `vehicle_mix_v2.mix(..., traffic_v3='v4')` for other tools.
