"""Import the prepared CC0 vegetation and build explicit PBR/foliage materials."""
from pathlib import Path
import json
import unreal

root=Path(unreal.Paths.project_dir())
assets=unreal.EditorAssetLibrary
tools=unreal.AssetToolsHelpers.get_asset_tools()
materials=unreal.MaterialEditingLibrary
base='/Game/Vegetation'
texture_cache={}

def import_texture(source,normal=False,linear=False,infill_transparent=False):
    key=(str(source),normal,linear,infill_transparent)
    if key in texture_cache:return texture_cache[key]
    task=unreal.AssetImportTask()
    task.filename=str(source);task.destination_path=base+'/Textures';task.destination_name='T_'+source.stem
    task.automated=True;task.replace_existing=True;task.save=True
    tools.import_asset_tasks([task])
    texture=assets.load_asset(task.imported_object_paths[0])
    assert texture
    texture.set_editor_property('srgb',not (normal or linear))
    settings=texture.get_editor_property('source_color_settings')
    settings.set_editor_property('encoding_override',unreal.TextureSourceEncoding.TSE_LINEAR if normal or linear else unreal.TextureSourceEncoding.TSE_S_RGB)
    texture.set_editor_property('source_color_settings',settings)
    if normal:
        texture.set_editor_property('compression_settings',unreal.TextureCompressionSettings.TC_NORMALMAP)
        texture.set_editor_property('flip_green_channel',True)
    elif linear:
        texture.set_editor_property('srgb',False)
    if infill_transparent:
        audit=Path(unreal.Paths.project_dir()).resolve()/'reports'/(source.stem+'_infill.json')
        assert unreal.TruthAuthoringLibrary.prepare_foliage_color_atlas(texture,str(audit))
    assets.save_loaded_asset(texture)
    texture_cache[key]=texture
    return texture

def surface(name,folder,prefix,foliage=False,uv_scale=(1,1),infill_transparent=False,uv_channel=0,reuse_textures=False):
    path=base+'/Materials/M_'+name
    mat=assets.load_asset(path) if assets.does_asset_exist(path) else tools.create_asset('M_'+name,base+'/Materials',unreal.Material,unreal.MaterialFactoryNew())
    while materials.get_num_material_expressions(mat):
        before=materials.get_num_material_expressions(mat)
        materials.delete_all_material_expressions(mat)
        assert materials.get_num_material_expressions(mat)<before
    mat.set_editor_property('two_sided',foliage)
    materials.set_material_usage(mat,unreal.MaterialUsage.MATUSAGE_NANITE)
    materials.set_material_usage(mat,unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
    if foliage:
        mat.set_editor_property('blend_mode',unreal.BlendMode.BLEND_MASKED)
        mat.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE)
    channels=[('diff',unreal.MaterialProperty.MP_BASE_COLOR),('nor_gl',unreal.MaterialProperty.MP_NORMAL),('rough',unreal.MaterialProperty.MP_ROUGHNESS)]
    if foliage:channels.append(('alpha',unreal.MaterialProperty.MP_OPACITY_MASK))
    uv=None
    if uv_scale!=(1,1) or uv_channel!=0:
        uv=materials.create_material_expression(mat,unreal.MaterialExpressionTextureCoordinate,-600,0)
        uv.set_editor_property('coordinate_index',uv_channel)
        uv.set_editor_property('u_tiling',uv_scale[0]);uv.set_editor_property('v_tiling',uv_scale[1])
        # FBX changes the V origin. Blender scale s*v becomes s*v_UE + 1-s.
        if uv_scale[1]!=1:
            offset=materials.create_material_expression(mat,unreal.MaterialExpressionConstant2Vector,-600,150)
            offset.set_editor_property('r',0);offset.set_editor_property('g',1-uv_scale[1])
            add=materials.create_material_expression(mat,unreal.MaterialExpressionAdd,-450,0)
            assert materials.connect_material_expressions(uv,'',add,'A')
            assert materials.connect_material_expressions(offset,'',add,'B')
            uv=add
    for index,(channel,property) in enumerate(channels):
        matches=list(folder.glob(prefix+'_'+channel+'_2k.*'))
        assert matches,f'Missing texture {prefix} {channel}'
        texture=assets.load_asset(base+'/Textures/T_'+matches[0].stem) if reuse_textures else import_texture(matches[0],normal=channel=='nor_gl',linear=channel in {'rough','alpha'},infill_transparent=infill_transparent and channel=='diff')
        assert texture
        expression=materials.create_material_expression(mat,unreal.MaterialExpressionTextureSample,-300,index*200)
        expression.set_editor_property('texture',texture)
        if uv:assert materials.connect_material_expressions(uv,'',expression,'UVs')
        if channel=='nor_gl':expression.set_editor_property('sampler_type',unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        elif channel in {'rough','alpha'}:expression.set_editor_property('sampler_type',unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        assert materials.connect_material_property(expression,'RGB' if channel in {'diff','nor_gl'} else 'R',property)
        if foliage and channel=='diff':
            multiply=materials.create_material_expression(mat,unreal.MaterialExpressionMultiply,0,700)
            multiply.set_editor_property('const_b',.35)
            assert materials.connect_material_expressions(expression,'RGB',multiply,'A')
            assert materials.connect_material_property(multiply,'',unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    materials.recompile_material(mat)
    assert assets.save_loaded_asset(mat)
    return mat

def main():
    catalog=[]
    for asset,names in {'fir_tree_01':{'fir_tree_01_a_LOD1':'SM_FirA','fir_tree_01_b_LOD1':'SM_FirB'},'tree_small_02':{'tree_small_02_LOD1':'SM_BroadleafA'}}.items():
        folder=root/'data/assets/polyhaven'/asset/'textures'
        if asset=='fir_tree_01':
            mapping={name:surface(name,folder,'fir_tree_01_'+suffix,foliage=suffix=='twig') for name,suffix in {'fir_tree_01_bark':'bark','fir_tree_01_dead_branches':'bark','fir_tree_01_trunk_a':'trunk_a','fir_tree_01_trunk_b':'trunk_b','fir_tree_01_twig':'twig'}.items()}
        else:
            mapping={name:surface(name,folder,prefix,foliage='leaves' in name,
                uv_channel=1 if name=='tree_small_02_branches' else 0,uv_scale=(3,.6) if name=='tree_small_02_branches' else (1,1))
                for name,prefix in {'tree_small_02_branches':'tree_small_02_branch','tree_small_02_leaves':'tree_small_02_leaves','tree_small_02_trunk':'tree_small_02'}.items()}
        manifest=json.loads((root/'data/assets/prepared'/asset/'manifest.json').read_text())
        for item in manifest['assets']:
            name=names[item['name']]
            task=unreal.AssetImportTask();task.filename=item['file'];task.destination_path=base+'/Meshes';task.destination_name=name
            task.automated=True;task.replace_existing=True;task.save=True
            options=unreal.FbxImportUI();options.import_mesh=True;options.import_materials=False;options.import_textures=False
            options.mesh_type_to_import=unreal.FBXImportType.FBXIT_STATIC_MESH
            options.static_mesh_import_data.combine_meshes=True
            options.static_mesh_import_data.generate_lightmap_u_vs=False
            task.options=options;tools.import_asset_tasks([task])
            mesh=assets.load_asset(base+'/Meshes/'+name)
            assert mesh
            for index,slot in enumerate(mesh.get_editor_property('static_materials')):
                original=str(slot.get_editor_property('imported_material_slot_name'))
                assert original in mapping,f'Unknown source material slot: {original}'
                mesh.set_material(index,mapping[original])
            if name=='SM_BroadleafA':
                settings=mesh.get_editor_property('nanite_settings');settings.set_editor_property('max_edge_length_factor',0.0);mesh.set_editor_property('nanite_settings',settings)
            assert unreal.TruthAuthoringLibrary.prepare_vegetation_mesh(mesh)
            assert assets.save_loaded_asset(mesh)
            bounds=mesh.get_bounds()
            height=bounds.box_extent.z*2
            assert abs(height-item['height_m']*100)<max(2,height*.01),f'Vegetation scale mismatch: {height}'
            catalog.append({'mesh':base+'/Meshes/'+name,'source_asset':asset,'source_variant':item['name'],'height_m':height/100,'license':'CC0-1.0','nanite':True})
    (root/'data/assets/vegetation_catalog.json').write_text(json.dumps(catalog,indent=2))
    unreal.log('TRUTHTRACKS_VEGETATION_IMPORTED '+str(len(catalog)))


if __name__ == "__main__":
    main()
