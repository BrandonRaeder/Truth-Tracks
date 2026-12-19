"""MIT. Author /Game/Materials/M_TruthCloudsV4 (cloud density V4) inside UnrealEditor-Cmd -run=pythonscript.

Clones the accepted M_TruthClouds graph (bindings, textures, phase/storm parameters, Substrate cloud BSDF) into a NEW
versioned package, swaps the three Custom nodes to TruthCloudDensityV4.ush, adds CloudFiberDirection and the
atmosphere sun direction, and routes the density node's extra outputs (powder-like albedo, underside ambient
occlusion) into the BSDF. V1 and V2 packages/specs/textures stay byte-identical (asserted). Writes
data/assets/atmosphere/cloud_material_v4.json (runtime spec read by TruthClouds.cpp CloudAssets) and
reports/cloud_material_v4_author.json.

Run: ue_lock.py --label sky4 -- UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/author_cloud_materials_v4.py
"""
import hashlib
import json
from pathlib import Path
import sys

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve(); sys.path.insert(0, str(ROOT / 'tools'))
import cloud_material as v1  # noqa: E402
import cloud_material_v4 as v3  # noqa: E402

edit = unreal.MaterialEditingLibrary; assets = unreal.EditorAssetLibrary
PACKAGE = v3.MATERIAL_PATH.split('.')[0]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


protected = [ROOT / 'Content/Materials/M_TruthClouds.uasset', ROOT / 'data/assets/atmosphere/cloud_material.json',
             ROOT / 'Content/Materials/M_TruthCloudsV2.uasset', ROOT / 'data/assets/atmosphere/cloud_material_v2.json',
             ROOT / 'Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV2.ush',
             ROOT / 'Content/Materials/M_TruthCloudsV3.uasset', ROOT / 'data/assets/atmosphere/cloud_material_v3.json', ROOT / 'Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV3.ush'] + [ROOT / x['file'] for x in v1.TEXTURES.values()]
before = {p.relative_to(ROOT).as_posix(): sha(p) for p in protected}
if assets.does_asset_exist(PACKAGE):
    assert assets.delete_asset(PACKAGE), 'cannot replace previous V4 draft'
mat = assets.duplicate_asset(v1.MATERIAL_PATH.split('.')[0], PACKAGE); assert mat
nodes = list(edit.get_material_expressions(mat))
customs = [n for n in nodes if n.get_class().get_name() == 'MaterialExpressionCustom']; assert len(customs) == 3
by_code = {str(n.get_editor_property('code')): n for n in customs}
fiber = edit.create_material_expression(mat, unreal.MaterialExpressionScalarParameter); assert fiber
fiber.set_editor_property('parameter_name', 'CloudFiberDirection'); fiber.set_editor_property('default_value', 0.)
sun = edit.create_material_expression(mat, unreal.MaterialExpressionSkyAtmosphereLightDirection); assert sun
sun.set_editor_property('light_index', 0)
textures = {n.get_editor_property('parameter_name'): n for n in nodes if n.get_class().get_name() == 'MaterialExpressionTextureObjectParameter'}
shape_phase = [n for n in nodes if n.get_class().get_name() == 'MaterialExpressionVectorParameter' and str(n.get_editor_property('parameter_name')) == 'CloudShapePhase']
assert len(shape_phase) == 1 and 'CloudShapeNoise128' in [str(k) for k in textures]
# Emission inputs (V4.2 city glow): altitude from the conservative node's CloudSampleAttribute, the CloudBaseM parameter,
# and a new CloudGroundGlow vector parameter (default 0 = no glow).
cons_inputs = edit.get_inputs_for_material_expression(mat, by_code[v1.conservative_expression()[1]])
altitude_node = cons_inputs[v1.conservative_expression()[0].index('AltitudeCm')]; assert altitude_node.get_class().get_name() == 'MaterialExpressionCloudSampleAttribute'
base_node = cons_inputs[v1.conservative_expression()[0].index('CloudBaseM')]; assert str(base_node.get_editor_property('parameter_name')) == 'CloudBaseM'
glow = edit.create_material_expression(mat, unreal.MaterialExpressionVectorParameter); assert glow
glow.set_editor_property('parameter_name', 'CloudGroundGlow'); glow.set_editor_property('default_value', unreal.LinearColor(0, 0, 0, 0))
sources = {'AltitudeCm': (altitude_node, 'Altitude'), 'CloudBaseM': (base_node, ''), 'CloudGroundGlow': (glow, 'RGB'),
           'CloudFiberDirection': (fiber, ''), 'SunDirection': (sun, ''), 'CloudShapePhase': (shape_phase[0], 'RGBA'),
           'CloudShapeNoise128': ([v for k, v in textures.items() if str(k) == 'CloudShapeNoise128'][0], '')}
density_node = None
for old, new in [(v1.conservative_expression(), v3.conservative()), (v1.density_expression(), v3.density()), (v1.emission_expression(), v3.emission())]:
    node = by_code[old[1]]
    inputs = list(node.get_editor_property('inputs'))
    added = new[0][len(old[0]):]; assert new[0][:len(old[0])] == old[0]
    for name in added:
        entry = unreal.CustomInput(); entry.set_editor_property('input_name', name); inputs.append(entry)
    node.set_editor_property('inputs', inputs); node.set_editor_property('code', new[1])
    node.set_editor_property('include_file_paths', [v3.INCLUDE])
    for name in added:
        source, pin = sources[name]; assert edit.connect_material_expressions(source, pin, node, name), name
    assert [str(v.get_editor_property('input_name')) for v in node.get_editor_property('inputs')] == new[0]
    linked = edit.get_inputs_for_material_expression(mat, node); assert len(linked) == len(new[0]) and all(linked), new[1]
    if new is not None and 'TTC4Extinction(' in new[1]:
        density_node = node
outputs = []
for name, kind in v3.EXTRA_OUTPUTS:
    out = unreal.CustomOutput(); out.set_editor_property('output_name', name); out.set_editor_property('output_type', getattr(unreal.CustomMaterialOutputType, kind)); outputs.append(out)
density_node.set_editor_property('additional_outputs', outputs)
bsdf = [n for n in nodes if n.get_class().get_name() == 'MaterialExpressionSubstrateVolumetricFogCloudBSDF']; assert len(bsdf) == 1
assert edit.connect_material_expressions(density_node, 'AlbedoOut', bsdf[0], 'Albedo')
assert edit.connect_material_expressions(density_node, 'AmbientOcclusionOut', bsdf[0], 'AmbientOcclusion')
for n in nodes:  # the cloned constant albedo / AO nodes are now unused
    if n.get_class().get_name() in ('MaterialExpressionConstant3Vector', 'MaterialExpressionConstant'):
        edit.delete_material_expression(mat, n)
advanced = [n for n in nodes if n.get_class().get_name() == 'MaterialExpressionVolumetricAdvancedMaterialOutput']; assert len(advanced) == 1
for key, value in v3.ADVANCED.items():
    advanced[0].set_editor_property(key, value)
edit.layout_material_expressions(mat); edit.recompile_material(mat); assert assets.save_loaded_asset(mat)
after = {p.relative_to(ROOT).as_posix(): sha(p) for p in protected}
assert after == before, 'Accepted V1/V2/V3 cloud package/spec/texture/shader changed'

v1spec = json.loads((ROOT / 'data/assets/atmosphere/cloud_material.json').read_text())
package = ROOT / v3.MATERIAL_FILE
spec = dict(schema_version=1, passed=True, model='truthtracks_native_procedural_cloud_v4',
            material=dict(path=v3.MATERIAL_PATH, file=v3.MATERIAL_FILE, bytes=package.stat().st_size, sha256=sha(package)),
            textures=v1spec['textures'], defaults=v1spec['defaults'], phase_periods_m=v1spec['phase_periods_m'],
            storm_vector_defaults=v1spec['storm_vector_defaults'], advanced=v3.ADVANCED,
            albedo='TTC3Extinction AlbedoOut: 0.999 x (1 - powder), powder <= 0.32 within 120 m of the cloud surface, zero when viewing toward the sun',
            ambient_occlusion='TTC3Extinction AmbientOcclusionOut: 0.45 at cloud bases to 1 at local tops (stratiform: deck height)',
            extra_parameters=dict(CloudGroundGlow='float3 city glow on cloud bases: warm colour x upward city luminance (cd/m2) from the night module (TruthDemo ApplyEnvironment), zero by day',
                                  CloudFiberDirection='integer 0..7: cirrus fibre axis (1,0),(2,1),(1,1),(1,2),(0,1),(-1,2),(-1,1),(-2,1) in ENU uv, from cloud wind',
                                  SunDirection='SkyAtmosphereLightDirection light index 0 (engine view uniform)'),
            source_sha256={s: sha(ROOT / s) for s in v3.SOURCES},
            contract=dict(columns='vertically coherent 2D cell strength (Shape128 R/G on the 32768 m weather domain, small cells G on the 4096 m domain) thresholded by a baked quantile table: CloudCoverage = projected main-deck fraction',
                          towers='local top rises with cell strength (per-type exponent: many shallow small cells, few tall towers); flat bases; dome tops; anvil plate for type 3',
                          lobes='two 3D lobe octaves (Shape128 G/B 4096 m domain) and fine erosion (Erosion32 G/R 512 m domain) displace the column surface',
                          lod='surface ramp and fine detail follow the pixel footprint and the actual primary ray step (native shell interval and sample-count rule)',
                          cirrus='thin undulating sheet of long ridged fibres (aspect ~25:1), tufts, hooks, fall-streak shear, cirrocumulus ripples, cirrostratus veil; fixed 2e-3 /m peak extinction',
                          types='1 cumulus, 2 stratocumulus, 3 cumulonimbus (anvil), 4 cirrus sky (sparse humilis main deck), 5 fair-weather, 6 broken, 7 overcast stratus',
                          seams='All transforms are integer matrices on the native wrapped phase domains: phase wraps are seamless and motion is replayable from the native phase clock',
                          time='No shader Time, wall clock, history or frame random'),
            scope='Procedural optical cloud density and appearance terms (powder/AO are appearance approximations); not weather forecast, microphysics or calibrated radiometry.')
(ROOT / v3.SPEC).write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
(ROOT / 'reports/cloud_material_v4_author.json').write_text(json.dumps(dict(passed=True, material=v3.MATERIAL_PATH, spec=v3.SPEC,
    spec_sha256=sha(ROOT / v3.SPEC), protected_unchanged=before), indent=2) + '\n', encoding='utf-8')
unreal.log('TRUTHTRACKS_CLOUD_MATERIAL_V4_AUTHORED')
