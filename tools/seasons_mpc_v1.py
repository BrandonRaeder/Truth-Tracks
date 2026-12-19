"""MIT. MPC_SeasonsV1 (UE editor Python): the seasons v1 material parameter collection shared by the tree foliage
(tools/author_seasons_v1.py) and GroundClassV3 (tools/ground_class_material.py). Defaults = no seasonal change."""
import unreal

MPC_PATH = '/Game/Materials/SeasonsV1/MPC_SeasonsV1'
MPC_VECTORS = [('SnTree', (-400., -390., 1000., 1010.)), ('SnTree2', (0., 0., 7., 1.)), ('SnTree3', (0., 0., 1., .25)),
               ('SnGrass', (0., 0., 0., 0.)), ('SnDormant', (.30, .24, .13, 0.)), ('SnGreen', (.075, .125, .035, 0.)),
               ('SnCropA', (0., 0., 0., 0.)), ('SnCropB', (0., 0., 0., 0.)), ('SnCropL', (1., 1., 0., 0.)), ('SnCanopy', (0., 0., 0., 0.)),
               ('SnFern', (0., 1., 0., 0.))]   # fern die-back 0..1, evergreen fern share (TruthSeasons.cpp)


def ensure_mpc():
    assets = unreal.EditorAssetLibrary
    mpc = assets.load_asset(MPC_PATH) if assets.does_asset_exist(MPC_PATH) else None
    if not mpc:
        folder, name = MPC_PATH.rsplit('/', 1)
        mpc = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, folder, unreal.MaterialParameterCollection,
                                                                       unreal.MaterialParameterCollectionFactoryNew())
    params = list(mpc.get_editor_property('vector_parameters'))
    have = {str(v.get_editor_property('parameter_name')) for v in params}
    missing = [(n, v) for n, v in MPC_VECTORS if n not in have]
    for name, value in missing:   # append only: existing parameters keep their GUIDs (materials stay bound)
        v = unreal.CollectionVectorParameter(); v.set_editor_property('parameter_name', name)
        v.set_editor_property('default_value', unreal.LinearColor(*value)); params.append(v)
    if missing:
        mpc.set_editor_property('vector_parameters', params)
        assert assets.save_loaded_asset(mpc)
    return mpc
