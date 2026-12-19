"""MIT. UE (commandlet): apply data/assets/understory_v2_calibration.json in place to existing foliage materials listed
under `ue_materials` (tools/understory_calibration_v1.py), idempotent.

Base colour -> Desaturation(fraction) x factor (tagged 'CalibV1'; re-runs update the constants); the subsurface
(transmission) input is multiplied by the same factor x `sss` (tagged 'CalibV1 sss'). Materials whose own authoring
script is re-run lose the nodes: re-run this afterwards.
    ue_lock.py --label calib -- UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/calibrate_foliage_v1.py -NullRHI
"""
import json
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
MEL = unreal.MaterialEditingLibrary
TAG = 'CalibV1'


def out_name(mat, prop):
    try:
        return MEL.get_material_property_input_node_output_name(mat, prop)
    except Exception:
        return ''


def apply(mat, cal):
    f = unreal.LinearColor(*cal['factor'], 1.)
    base = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_BASE_COLOR)
    if isinstance(base, unreal.MaterialExpressionMultiply) and TAG == str(base.get_editor_property('desc')):
        for e in MEL.get_inputs_for_material_expression(mat, base):
            if isinstance(e, unreal.MaterialExpressionConstant3Vector):
                e.set_editor_property('constant', f)
        state = 'refreshed'
    else:
        bo = out_name(mat, unreal.MaterialProperty.MP_BASE_COLOR)
        des = MEL.create_material_expression(mat, unreal.MaterialExpressionDesaturation, -300, -400)
        assert MEL.connect_material_expressions(base, bo, des, '')
        fr = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -500, -300); fr.set_editor_property('r', float(cal['desaturation']))
        assert MEL.connect_material_expressions(fr, '', des, 'Fraction')
        k = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -300, -300); k.set_editor_property('constant', f)
        m = MEL.create_material_expression(mat, unreal.MaterialExpressionMultiply, -150, -400); m.set_editor_property('desc', TAG)
        assert MEL.connect_material_expressions(des, '', m, 'A') and MEL.connect_material_expressions(k, '', m, 'B')
        assert MEL.connect_material_property(m, '', unreal.MaterialProperty.MP_BASE_COLOR)
        state = 'authored'
    sss = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    sf = unreal.LinearColor(*[v * float(cal['sss']) for v in cal['factor']], 1.)
    if sss is not None:
        if isinstance(sss, unreal.MaterialExpressionMultiply) and str(sss.get_editor_property('desc')) == TAG + ' sss':
            for e in MEL.get_inputs_for_material_expression(mat, sss):
                if isinstance(e, unreal.MaterialExpressionConstant3Vector):
                    e.set_editor_property('constant', sf)
        else:
            so = out_name(mat, unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
            k2 = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -300, 600); k2.set_editor_property('constant', sf)
            m2 = MEL.create_material_expression(mat, unreal.MaterialExpressionMultiply, -150, 600); m2.set_editor_property('desc', TAG + ' sss')
            assert MEL.connect_material_expressions(sss, so, m2, 'A') and MEL.connect_material_expressions(k2, '', m2, 'B')
            assert MEL.connect_material_property(m2, '', unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    return state


def main():
    cal = json.loads((ROOT / 'data/assets/understory_v2_calibration.json').read_text())['materials']
    done = {}
    for name, c in cal.items():
        for path in c.get('ue_materials') or []:
            mat = unreal.load_asset(path)
            if not isinstance(mat, unreal.Material):
                done[path] = 'missing'; continue
            done[path] = apply(mat, c)
            MEL.recompile_material(mat); unreal.EditorAssetLibrary.save_loaded_asset(mat, only_if_is_dirty=False)
    (ROOT / 'reports/calibrate_foliage_v1.json').write_text(json.dumps(done, indent=1), encoding='utf-8')
    unreal.log(f'TRUTHTRACKS_CALIB_V1_DONE {json.dumps(done)}')


main()
