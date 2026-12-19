"""Export selected botanical variants in metres, retaining source material slots.

Run Blender with --disable-autoexec. Original source blends are never saved over.
"""
import bpy
import json
import hashlib
import numpy as np
from pathlib import Path
from mathutils import Vector

root=Path(__file__).resolve().parents[1]
source=Path(bpy.data.filepath)
folder=root/'data/assets/prepared'/source.stem
folder.mkdir(parents=True,exist_ok=True)
names={'fir_tree_01':['fir_tree_01_a_LOD1','fir_tree_01_b_LOD1'], 'tree_small_02':['tree_small_02_LOD1'],
       'jacaranda_tree':['jacaranda_tree_LOD1'],
       'pine_tree_01':[f'pine_tree_01_{letter}_LOD1' for letter in 'abc'],
       'fir_sapling_medium':[f'fir_sapling_medium_{letter}_LOD0' for letter in 'abc'],
       'fern_02':[f'fern_02_{letter}' for letter in 'abcd'],
       **{s:[f'{s}_{letter}_LOD0' for letter in 'abcd'] for s in ('shrub_02','shrub_04')},
       # understory v2 (tools/import_understory_v2.py): forbs, nettles, flowering forbs, pine saplings
       'celandine_01':[f'celandine_01_{letter}_LOD0' for letter in 'abcde'],
       'nettle_plant':['nettle_plant_medium_a_LOD0','nettle_plant_medium_b_LOD0','nettle_plant_tall_a_LOD0','nettle_plant_tall_b_LOD0'],
       'shrub_01':[f'shrub_01_{letter}_LOD0' for letter in 'abch'],'shrub_03':[f'shrub_03_{letter}_LOD0' for letter in 'abcd'],
       'pine_sapling_small':[f'pine_sapling_small_{letter}' for letter in 'abc']}[source.stem]
for collection in bpy.data.collections:
    collection.hide_viewport=False
def unhide(layer):
    layer.exclude=False;layer.hide_viewport=False
    for child in layer.children:unhide(child)
unhide(bpy.context.view_layer.layer_collection)
manifest={'source':str(source),'license':'CC0-1.0','source_lod':0 if source.stem in ('fir_sapling_medium','shrub_02','shrub_04','fern_02','celandine_01','nettle_plant','shrub_01','shrub_03','pine_sapling_small') else 1,'assets':[]}
manifest['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
for name in names:
    obj=bpy.data.objects[name]
    if source.stem=='pine_tree_01':
        # LOD1 contains an unused empty slot. Remove it only after proving no
        # polygons reference it; preserve every real source material name.
        for slot in reversed(range(len(obj.data.materials))):
            if obj.data.materials[slot] is None:
                assert not any(p.material_index==slot for p in obj.data.polygons)
                obj.data.materials.pop(index=slot)
    # Some Poly Haven shaders use a named FLOAT_VECTOR corner attribute. FBX
    # exports UV layers, so explicitly preserve its XY coordinates before export.
    uv_origin='existing UV layer'
    if not obj.data.uv_layers:
        candidates={n.attribute_name for m in obj.data.materials if m and m.use_nodes
                    for n in m.node_tree.nodes if n.type=='ATTRIBUTE'
                    and n.attribute_name in obj.data.attributes
                    and obj.data.attributes[n.attribute_name].domain=='CORNER'
                    and obj.data.attributes[n.attribute_name].data_type=='FLOAT_VECTOR'}
        assert len(candidates)==1,f'Ambiguous or absent texture coordinates for {name}: {candidates}'
        attribute_name=candidates.pop();attribute=obj.data.attributes[attribute_name]
        values=np.empty(len(attribute.data)*3,dtype=np.float32);attribute.data.foreach_get('vector',values);values=values.reshape(-1,3)
        assert np.isfinite(values).all() and np.max(np.abs(values[:,2]))<1e-6,'Non-planar source texture coordinates'
        attribute.name=attribute_name+'_source_vector'
        uv=obj.data.uv_layers.new(name=attribute_name)
        uv.data.foreach_set('uv',values[:,:2].copy().ravel());uv.active_render=True
        uv_origin='named CORNER FLOAT_VECTOR '+attribute_name+' XY; source Z verified zero'
    uv=obj.data.uv_layers.active
    coords=np.empty(len(uv.data)*2,dtype=np.float32);uv.data.foreach_get('uv',coords);coords=coords.reshape(-1,2)
    assert np.isfinite(coords).all() and np.ptp(coords,axis=0).min()>.01,'Degenerate texture coordinates'
    uv_file=folder/(name+'_source_uv.f32');coords.astype('<f4').tofile(uv_file)
    extra={}
    if source.stem in ('jacaranda_tree','pine_tree_01'):
        # Carry the source's linear bark-mixture mask as a UV scalar, avoiding
        # FBX vertex-color gamma conversions. Source files remain untouched.
        color=obj.data.color_attributes['Col']
        assert color.domain in ('CORNER','POINT')
        rgba=np.empty(len(color.data)*4,np.float32);color.data.foreach_get('color',rgba);rgba=rgba.reshape(-1,4)
        if color.domain=='POINT':
            corner_vertices=np.empty(len(obj.data.loops),np.int32)
            obj.data.loops.foreach_get('vertex_index',corner_vertices)
            rgba=rgba[corner_vertices]
        assert len(rgba)==len(coords)
        assert np.isfinite(rgba).all() and 0<=rgba[:,0].min()<=rgba[:,0].max()<=1
        mask_coords=np.column_stack([rgba[:,0],np.zeros(len(coords),np.float32)]).astype('<f4')
        mask=obj.data.uv_layers.new(name='BarkBlend');mask.data.foreach_set('uv',mask_coords.ravel())
        uv.active_render=True;obj.data.uv_layers.active_index=0
        mask_file=folder/(name+'_source_bark_blend.f32');mask_coords.tofile(mask_file)
        extra={'bark_blend_uv_channel':1,'bark_blend_source':'Col linear R',
               'bark_blend_audit':str(mask_file),'bark_blend_sha256':hashlib.sha256(mask_file.read_bytes()).hexdigest()}
    if source.stem=='pine_tree_01':
        # Preserve object-space coordinates for the source's tiled-bark
        # projection before grounding/applying the object transform. These
        # data channels are not texture UVs: decode FBX's V flip on import.
        local=np.empty(len(obj.data.vertices)*3,np.float32)
        obj.data.vertices.foreach_get('co',local);local=local.reshape(-1,3)
        corner_indices=np.empty(len(obj.data.loops),np.int32)
        obj.data.loops.foreach_get('vertex_index',corner_indices)
        positions=local[corner_indices]
        for label,values in [('SourceObjectXY',positions[:,:2]),('SourceObjectZ',np.column_stack([positions[:,2],np.zeros(len(positions))]))]:
            layer=obj.data.uv_layers.new(name=label);layer.data.foreach_set('uv',np.asarray(values,np.float32).ravel())
        extra.update(source_object_xy_uv_channel=2,source_object_z_uv_channel=3,
                     source_object_coordinate_scope='Raw pre-transform Blender local metres packed in UV2/3; FBX V-flip must be inverted when decoding')
        uv.active_render=True;obj.data.uv_layers.active_index=0
    bpy.ops.object.select_all(action='DESELECT')
    obj.hide_set(False);obj.hide_viewport=False;obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    obj.location=(0,0,0)
    bpy.context.view_layer.update()
    minimum=min((obj.matrix_world@Vector(v)).z for v in obj.bound_box)
    obj.location.z-=minimum
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    xyz=np.array([tuple(v.co) for v in obj.data.vertices])
    footprint=float(np.linalg.norm(xyz[:,:2],axis=1).max())
    target=folder/(name+'.fbx')
    bpy.ops.export_scene.fbx(filepath=str(target),use_selection=True,object_types={'MESH'},apply_unit_scale=True,apply_scale_options='FBX_SCALE_UNITS',axis_forward='-Y',axis_up='Z',use_mesh_modifiers=True,mesh_smooth_type='FACE',add_leaf_bones=False,bake_anim=False,path_mode='STRIP',embed_textures=False)
    manifest['assets'].append({'name':name,'file':str(target),'height_m':obj.dimensions.z,'dimensions_m':list(obj.dimensions),'footprint_radius_m':footprint,'polygons':len(obj.data.polygons),'materials':[m.name for m in obj.data.materials if m],
        'uv_origin':uv_origin,'uv_layer':uv.name,'uv_corners':len(coords),'uv_min':coords.min(axis=0).tolist(),'uv_max':coords.max(axis=0).tolist(),'uv_audit':str(uv_file),'uv_sha256':hashlib.sha256(uv_file.read_bytes()).hexdigest(),**extra})
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('TRUTHTRACKS_VEGETATION_EXPORTED',str(folder))
