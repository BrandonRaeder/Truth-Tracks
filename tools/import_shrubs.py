"""Import CC0 shrub proxies with explicit simulation-clock wind, source UVs intact."""
import hashlib
import json
import sys
from pathlib import Path
import unreal
root=Path(unreal.Paths.project_dir()).resolve()
sys.path.insert(0,str(root/'tools'))
from import_vegetation import surface,assets,tools,materials,import_texture

def node(mat,kind,**properties):
    value=materials.create_material_expression(mat,getattr(unreal,'MaterialExpression'+kind))
    for key,data in properties.items():value.set_editor_property(key,data)
    return value

def link(a,b,pin,output=''):
    assert materials.connect_material_expressions(a,output,b,pin)

catalog=[]
for asset in ('shrub_02','shrub_04'):
    source=json.loads((root/'data/assets/prepared'/asset/'manifest.json').read_text())
    assert hashlib.sha256(Path(source['source']).read_bytes()).hexdigest()==source['source_sha256']
    folder=root/'data/assets/polyhaven'/asset/'textures'
    mat=surface(asset,folder,asset,foliage=True)
    mat.set_editor_property('max_world_position_offset_displacement',5.)
    world=node(mat,'WorldPosition')
    anchor=node(mat,'PerInstanceCustomData',data_index=2)
    seed=node(mat,'PerInstanceCustomData',data_index=0)
    height=node(mat,'PerInstanceCustomData',data_index=1)
    strength=node(mat,'ScalarParameter',parameter_name='ShrubWindStrength',default_value=1.)
    poses=[]
    for parameter in ('ShrubTime','ShrubPreviousTime'):
        clock=node(mat,'ScalarParameter',parameter_name=parameter,default_value=0.)
        wind=node(mat,'Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,
            code='float weight=saturate((World.z-Anchor)/max(1.,Height)); float phase=Seed*6.28318530718; float sway=.65*sin(Clock*2.3+phase)+.35*sin(Clock*4.7+phase*1.71); float a=min(5.,Height*.035)*weight*weight*sway*Strength; return float3(a*.9284767,a*.3713907,0);')
        inputs=[]
        for name in ('Seed','Clock','Height','World','Anchor','Strength'):
            item=unreal.CustomInput();item.set_editor_property('input_name',name);inputs.append(item)
        wind.set_editor_property('inputs',inputs)
        for value,pin in ((seed,'Seed'),(clock,'Clock'),(height,'Height'),(anchor,'Anchor'),(strength,'Strength')):link(value,wind,pin)
        link(world,wind,'World','XYZ')
        poses.append(wind)
    previous=node(mat,'PreviousFrameSwitch');link(poses[0],previous,'Current Frame');link(poses[1],previous,'Previous Frame')
    assert materials.connect_material_property(previous,'',unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
    # Source translucency mask prevents bark/stems from receiving leaf SSS.
    mask=node(mat,'TextureSample',texture=import_texture(folder/(asset+'_mask_2k.png'),linear=True),sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    color=node(mat,'TextureSample',texture=import_texture(folder/(asset+'_diff_2k.jpg')))
    product=node(mat,'Multiply');link(mask,product,'A','R');link(color,product,'B','RGB')
    amount=node(mat,'Multiply',const_b=.3 if asset=='shrub_02' else .5);link(product,amount,'A')
    assert materials.connect_material_property(amount,'',unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    materials.recompile_material(mat);assert assets.save_loaded_asset(mat)
    for item in source['assets']:
        name='SM_'+item['name'].replace('_LOD0','')
        task=unreal.AssetImportTask();task.filename=item['file'];task.destination_path='/Game/Vegetation/Meshes';task.destination_name=name
        task.automated=True;task.replace_existing=True;task.save=True
        options=unreal.FbxImportUI();options.import_mesh=True;options.import_materials=False;options.import_textures=False
        options.mesh_type_to_import=unreal.FBXImportType.FBXIT_STATIC_MESH
        options.static_mesh_import_data.combine_meshes=True;options.static_mesh_import_data.generate_lightmap_u_vs=False
        task.options=options;tools.import_asset_tasks([task])
        mesh=assets.load_asset('/Game/Vegetation/Meshes/'+name);assert mesh
        assert len(mesh.static_materials)==1
        mesh.set_material(0,mat);assert unreal.TruthAuthoringLibrary.prepare_vegetation_mesh(mesh)
        assert assets.save_loaded_asset(mesh)
        bounds=mesh.get_bounds();assert abs(bounds.box_extent.z*.02-item['height_m'])<.0001
        audit=root/'reports'/(name+'_uv.f32')
        assert unreal.TruthAuthoringLibrary.export_mesh_uv_audit(mesh,str(audit))
        catalog.append({'variant':len(catalog),'mesh':mesh.get_path_name(),'height_m':bounds.box_extent.z*.02,
            'footprint_radius_m':item['footprint_radius_m'],'source_asset':asset,'source_variant':item['name'],
            'source_sha256':source['source_sha256'],'source_uv_audit':item['uv_audit'],'uv_audit':str(audit),
            'license':'CC0-1.0','source_url':'https://polyhaven.com/a/'+asset})
(root/'data/assets/shrub_catalog.json').write_text(json.dumps(catalog,indent=2))
unreal.log('TRUTHTRACKS_SHRUBS_IMPORTED '+str(len(catalog)))
