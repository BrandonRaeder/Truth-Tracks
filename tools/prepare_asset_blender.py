"""Original recipe-based static/rotor asset preparation. Run Blender --disable-autoexec.

Explicit object/material choices avoid heuristic deletion, source mutation and
silent procedural-shader loss. Output is staged; runtime admission is separate.
"""
import argparse,hashlib,json,re,shutil,sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix,Vector
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from asset_geometry import normalization
from asset_source_poses import source_poses,component_frame,vector as pose_vector
from asset_packs import credits,evaluate
from asset_materials import validate as validate_material,texture_fields
from aircraft_dispositions import require_not_excluded
from source_collections import require_member
from asset_surfaces_blender import prepare_render_surfaces

def checked(spec):
    p=(ROOT/spec['file']).resolve()
    if not p.is_relative_to(ROOT) or hashlib.sha256(p.read_bytes()).hexdigest()!=spec['sha256']:raise ValueError('Source receipt mismatch/outside workspace')
    return p

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--recipe',type=Path,required=True);parser.add_argument('--output-root',type=Path,default=ROOT/'Saved/AssetReview/prepared');a=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    recipe=json.loads(a.recipe.read_bytes());assert recipe['schema_version']==1 and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',recipe['id'])
    require_not_excluded(recipe)
    require_member(recipe)
    assert type(recipe.get('runtime_admission_allowed',True)) is bool,'Runtime admission flag must be boolean'
    decision=evaluate(recipe,recipe['profile']);assert decision['allowed'],decision['reasons']
    source=checked(recipe['source']);assert source.suffix=='.blend'
    for receipt in recipe['rights']['evidence']:checked(receipt)
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    bpy.ops.wm.read_factory_settings(use_empty=True)
    chosen=[name for part in recipe['components'] for name in part['objects']]
    assert chosen and len(chosen)==len(set(chosen)) and len(chosen)<=256
    poses,pose_checks=source_poses(recipe,chosen)
    with bpy.data.libraries.load(str(source),link=False) as (available,loaded):
        assert set(chosen)<=set(available.objects);loaded.objects=list(chosen)
    objects={o.name:o for o in loaded.objects};assert set(objects)==set(chosen),(list(objects),chosen)
    selection_checks=[]
    for obj in objects.values():
        assert obj.type=='MESH' and not obj.modifiers,'Modifiers need an explicit evaluated/baked recipe'
        # Freeze the selected source pose; do not execute publisher animations.
        selection_checks.append(dict(object=obj.name,source_hide_select=obj.hide_select,source_hide_viewport=obj.hide_viewport,source_hide_render=obj.hide_render))
        obj.animation_data_clear();bpy.context.scene.collection.objects.link(obj)
        # Explicit recipe selection overrides publisher viewport/select locks.
        # These flags can otherwise make join/export silently produce no mesh.
        obj.hide_select=False;obj.hide_viewport=False;obj.hide_render=False
    bpy.context.view_layer.update()
    for obj in objects.values():obj.hide_set(False)
    # Snapshot every world frame before baking any parented selected mesh.
    # No publisher animation,modifier or hierarchy-driven pose is evaluated.
    posed_world={name:Matrix(poses.get(name,np.eye(4)).tolist())@obj.matrix_world.copy() for name,obj in objects.items()} if poses else {}
    world=lambda name:posed_world[name] if poses else objects[name].matrix_world
    points=[list(world(name)@v.co) for name,o in objects.items() for v in o.data.vertices]
    assert 3<=len(points)<=5_000_000
    reference_points=None;reference_names=recipe['geometry'].get('dimension_reference_objects')
    if reference_names is not None:
        assert isinstance(reference_names,list) and reference_names and len(reference_names)==len(set(reference_names)) and set(reference_names)<=set(objects),'Reference dimensions require explicit selected mesh names'
        reference_points=[list(world(n)@v.co) for n in reference_names for v in objects[n].data.vertices]
    transform,geometry=normalization(points,recipe['geometry'],reference_points);transform=Matrix(transform.tolist())
    if reference_names is not None:geometry['dimension_reference_objects']=reference_names
    posed_frames={}
    if poses:
        for part in recipe['components']:
            source_pivot,source_axis=component_frame(part,poses)
            posed_frames[part['role']]=source_pivot
            if source_axis is not None:
                axis=np.array(transform)[:3,:3]@source_axis;axis/=np.linalg.norm(axis)
                declared=pose_vector(part.get('axis_flu'),'FLU rotor axis')
                assert declared.shape==(3,) and np.isfinite(declared).all() and np.allclose(axis,declared,rtol=0,atol=1e-6),'Posed rotor axis does not match the reviewed FLU axis'
    output_root=a.output_root.resolve();assert output_root.is_relative_to(ROOT/'Saved'),'Prepared assets must remain in private Saved staging'
    output=(output_root/recipe['id']).resolve();assert output.is_relative_to(output_root);output.mkdir(parents=True,exist_ok=True)
    materials={};textures=[];aliases={}
    overrides=recipe.get('object_material_overrides',{})
    assert set(overrides)<=set(objects),'Material overrides must name selected objects'
    names={overrides.get(obj.name,slot.name) for obj in objects.values() for slot in obj.data.materials if slot}
    assert names==set(recipe['materials']),'Every selected material requires an explicit PBR conversion recipe'
    for index,(name,spec) in enumerate(recipe['materials'].items()):
        validate_material(spec)
        aliases[name]=recipe['id']+'_M'+str(index)
        assert len(spec['base_color'])==3 and all(np.isfinite(v) and 0<=v<=1 for v in spec['base_color'])
        assert all(np.isfinite(spec[k]) and 0<=spec[k]<=1 for k in ['metallic','roughness'])
        mat=bpy.data.materials.new(aliases[name]);mat.use_nodes=True;shader=mat.node_tree.nodes['Principled BSDF']
        shader.inputs['Base Color'].default_value=(*spec['base_color'],1)
        shader.inputs['Metallic'].default_value=spec['metallic'];shader.inputs['Roughness'].default_value=spec['roughness']
        shader.inputs['Alpha'].default_value=spec.get('opacity',1.)
        if 'specular' in spec:shader.inputs['Specular IOR Level'].default_value=spec['specular']
        if 'emissive_color' in spec:
            shader.inputs['Emission Color'].default_value=(*spec['emissive_color'],1)
            shader.inputs['Emission Strength'].default_value=spec.get('emissive_strength',1.)
        texture=None
        if spec.get('base_color_texture'):
            src=checked(spec['base_color_texture']);texture=output/(spec['base_color_texture']['sha256'][:16]+src.suffix)
            shutil.copyfile(src,texture);image=bpy.data.images.load(str(texture),check_existing=False)
            image.colorspace_settings.name='sRGB' if spec.get('base_color_encoding','srgb')=='srgb' else 'Non-Color'
            node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=image;mat.node_tree.links.new(node.outputs['Color'],shader.inputs['Base Color'])
            textures.append(dict(file=texture.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(texture.read_bytes()).hexdigest()))
        if spec.get('normal_texture'):
            src=checked(spec['normal_texture']);texture=output/(spec['normal_texture']['sha256'][:16]+src.suffix)
            shutil.copyfile(src,texture);image=bpy.data.images.load(str(texture),check_existing=False);image.colorspace_settings.name='Non-Color'
            node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=image;terminal=node.outputs['Color']
            if spec['normal_convention']=='directx':
                multiply=mat.node_tree.nodes.new('ShaderNodeVectorMath');multiply.operation='MULTIPLY';multiply.inputs[1].default_value=(1,-1,1)
                mat.node_tree.links.new(terminal,multiply.inputs[0]);add=mat.node_tree.nodes.new('ShaderNodeVectorMath');add.operation='ADD';add.inputs[1].default_value=(0,1,0)
                mat.node_tree.links.new(multiply.outputs['Vector'],add.inputs[0]);terminal=add.outputs['Vector']
            normal=mat.node_tree.nodes.new('ShaderNodeNormalMap');normal.inputs['Strength'].default_value=spec.get('normal_strength',1.)
            mat.node_tree.links.new(terminal,normal.inputs['Color']);mat.node_tree.links.new(normal.outputs['Normal'],shader.inputs['Normal'])
            textures.append(dict(file=texture.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(texture.read_bytes()).hexdigest()))
        for role,socket in [('roughness','Roughness'),('metallic','Metallic')]:
            key=role+'_texture'
            if not spec.get(key):continue
            src=checked(spec[key]);texture=output/(spec[key]['sha256'][:16]+src.suffix);shutil.copyfile(src,texture)
            image=bpy.data.images.load(str(texture),check_existing=False);image.colorspace_settings.name='Non-Color';image.alpha_mode='CHANNEL_PACKED'
            node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=image
            channel=spec.get(role+'_channel','r')
            if channel=='a':terminal=node.outputs['Alpha']
            else:
                separate=mat.node_tree.nodes.new('ShaderNodeSeparateColor');separate.mode='RGB';mat.node_tree.links.new(node.outputs['Color'],separate.inputs['Color'])
                terminal=separate.outputs[{'r':'Red','g':'Green','b':'Blue'}[channel]]
            mat.node_tree.links.new(terminal,shader.inputs[socket]);textures.append(dict(file=texture.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(texture.read_bytes()).hexdigest()))
        materials[name]=mat
    parts={};all_expected=[];expected_corners={};surface_checks={}
    for component in recipe['components']:
        role=component['role'];assert re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,31}',role) and role not in parts
        pivot=transform@Vector(component.get('pivot_source',[0,0,0])) if component.get('pivot_source') else Vector((0,0,0))
        if poses:pivot=transform@Vector(posed_frames[role]) if posed_frames[role] is not None else Vector((0,0,0))
        assert component.get('motion','static') in ('static','rotor')
        if component.get('motion')=='rotor':assert 'pivot_source' in component and 'axis_flu' in component,'Rotor needs reviewed pivot and axis'
        bpy.ops.object.select_all(action='DESELECT')
        for name in component['objects']:
            obj=objects[name];old=list(obj.data.materials);material_names=[overrides.get(name,m.name) if m else None for m in old];obj.data=obj.data.copy();obj.data.transform(transform@world(name))
            # Per-material legacy UV names differ across objects. Copy the
            # declared face coordinates into a common first channel before join.
            if obj.data.polygons:
                unified=obj.data.uv_layers.new(name='TTUV0')
                for polygon in obj.data.polygons:
                    spec=recipe['materials'][material_names[polygon.material_index]]
                    if not texture_fields(spec):continue
                    uv_name=spec.get('uv_layer')
                    layer=obj.data.uv_layers.get(uv_name) if uv_name else obj.data.uv_layers[0]
                    assert layer and layer!=unified,('Declared material UV layer is missing',obj.name,material_names[polygon.material_index],uv_name,[u.name for u in obj.data.uv_layers])
                    for loop in polygon.loop_indices:unified.data[loop].uv=layer.data[loop].uv
                # Removing a layer can invalidate the other RNA handles,
                # including meshes reconstructed through BMesh. Resolve each
                # name again after every removal instead of caching handles.
                for uv_name in [layer.name for layer in obj.data.uv_layers if layer.name!='TTUV0']:
                    layer=obj.data.uv_layers.get(uv_name)
                    if layer is not None:obj.data.uv_layers.remove(layer)
            obj.parent=None;obj.matrix_world=Matrix.Identity(4);obj.data.transform(Matrix.Translation(-pivot))
            for index,material in enumerate(material_names):obj.data.materials[index]=materials[material]
            obj.select_set(True);bpy.context.view_layer.objects.active=obj
        bpy.ops.object.join();obj=bpy.context.view_layer.objects.active;obj.name=recipe['id']+'_'+role
        # Join may retain unused empty slots from source helper meshes.
        assert all(obj.data.materials[p.material_index] is not None for p in obj.data.polygons)
        for index in reversed(range(len(obj.data.materials))):
            if obj.data.materials[index] is None:
                obj.active_material_index=index;bpy.ops.object.material_slot_remove()
        # Blender source viewers generally render both sides. Unreal culls
        # backfaces unless sidedness is explicit, exposing legacy source sheets.
        surface=prepare_render_surfaces(obj.data);surface_checks[role]=surface
        for alias in surface['two_sided_material_aliases']:
            original=next(name for name,value in aliases.items() if value==alias)
            recipe['materials'][original]['two_sided']=True
        for alias in [m.name for m in obj.data.materials]:
            original=next(name for name,value in aliases.items() if value==alias)
            materials[original].use_backface_culling=not recipe['materials'][original].get('two_sided',False)
        bpy.context.scene.unit_settings.system='METRIC';bpy.context.scene.unit_settings.scale_length=1
        local=np.array([list(v.co) for v in obj.data.vertices]);assert np.isfinite(local).all()
        corners={}
        textured={aliases[name] for name,spec in recipe['materials'].items() if texture_fields(spec)}
        for polygon in obj.data.polygons:
            material=obj.data.materials[polygon.material_index].name
            if material not in textured:continue
            assert obj.data.uv_layers and obj.data.uv_layers[0].name=='TTUV0'
            for loop in polygon.loop_indices:
                vertex=obj.data.loops[loop].vertex_index
                corners.setdefault(material,[]).append((tuple(obj.data.vertices[vertex].co),tuple(obj.data.uv_layers[0].data[loop].uv)))
        expected_corners[role]=corners
        target=output/(obj.name+'.fbx')
        bpy.ops.export_scene.fbx(filepath=str(target),use_selection=True,object_types={'MESH'},apply_unit_scale=True,apply_scale_options='FBX_SCALE_UNITS',
                                 axis_forward='-Y',axis_up='Z',mesh_smooth_type='FACE',add_leaf_bones=False,bake_anim=False,path_mode='STRIP')
        parts[role]=dict(file=target.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),bytes=target.stat().st_size,
                         position_flu_m=list(pivot),bounds_local_m=[local.min(axis=0).tolist(),local.max(axis=0).tolist()],vertices=len(local),motion=component.get('motion','static'),axis_flu=component.get('axis_flu'))
        # FBX cannot encode our DirectX green inversion graph. Unreal rebuilds
        # normal materials from the checked manifest texture receipts instead.
        # UV corner checks below still cover every normal-only material.
        parts[role]['texture_basenames']=[t['sha256'][:16]+Path(t['file']).suffix for name,spec in recipe['materials'].items() if aliases[name] in [m.name for m in obj.data.materials] and (t:=spec.get('base_color_texture'))]
        parts[role]['manifest_normal_textures']=[spec['normal_texture'] for name,spec in recipe['materials'].items() if aliases[name] in [m.name for m in obj.data.materials] and spec.get('normal_texture')]
        all_expected.extend((local+np.array(pivot)).tolist())
    # Preserve the prepared appearance for a batch studio review. Component
    # placement here matches the manifest, while exported FBXs remain local.
    for role,part in parts.items():bpy.data.objects[recipe['id']+'_'+role].location=part['position_flu_m']
    prepared_blend=output/'prepared.blend';bpy.ops.wm.save_as_mainfile(filepath=str(prepared_blend),check_existing=False)
    # Independently reload each FBX; compare physical envelope and vertex count.
    maximum_error=0.;maximum_uv_error=0.;checked_corners=0
    for role,part in parts.items():
        bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.fbx(filepath=str(ROOT/part['file']),use_anim=False)
        points=np.array([list(o.matrix_world@v.co) for o in bpy.context.scene.objects if o.type=='MESH' for v in o.data.vertices])
        assert len(points)==part['vertices'];bounds=[points.min(axis=0),points.max(axis=0)]
        images=[Path(bpy.path.abspath(i.filepath)) for i in bpy.data.images if i.source=='FILE']
        assert set(part['texture_basenames'])<=set(i.name for i in images),'FBX roundtrip lost a texture binding'
        for image in images:assert image.is_file() and hashlib.sha256(image.read_bytes()).hexdigest() in {t['sha256'] for t in textures}
        actual={}
        for obj in bpy.context.scene.objects:
            if obj.type!='MESH':continue
            for polygon in obj.data.polygons:
                material=obj.data.materials[polygon.material_index].name
                if material not in expected_corners[role]:continue
                assert obj.data.uv_layers,'FBX lost the material UV channel'
                for loop in polygon.loop_indices:
                    vertex=obj.data.loops[loop].vertex_index
                    actual.setdefault(material,[]).append((tuple(obj.matrix_world@obj.data.vertices[vertex].co),tuple(obj.data.uv_layers[0].data[loop].uv)))
        assert set(actual)==set(expected_corners[role])
        for material,expected in expected_corners[role].items():
            # Bidirectional corner matching tolerates FBX triangulation while
            # checking the UV at each geometric corner, including seam splits.
            for reference,query in [(expected,actual[material]),(actual[material],expected)]:
                tree=KDTree(len(reference))
                for index,(position,uv) in enumerate(reference):tree.insert(position,index)
                tree.balance()
                for position,uv in query:
                    matches=tree.find_range(position,1e-4);assert matches,'FBX lost a textured geometric corner'
                    error=min(max(abs(uv[k]-reference[index][1][k]) for k in range(2)) for _,index,_ in matches)
                    assert error<1e-5,'FBX changed UV-to-geometry binding'
                    maximum_uv_error=max(maximum_uv_error,error);checked_corners+=1
        maximum_error=max(maximum_error,float(np.max(abs(np.array(bounds)-np.array(part['bounds_local_m'])))))
    assert maximum_error<1e-4 and checked(recipe['source'])==source
    manifest=dict(schema_version=1,id=recipe['id'],asset_class=recipe['asset_class'],source=recipe['source'],recipe_file=a.recipe.resolve().relative_to(ROOT).as_posix(),recipe_sha256=hashlib.sha256(a.recipe.read_bytes()).hexdigest(),
                  geometry=geometry,nanite=recipe.get('nanite',True),transform_source_to_flu=[list(row) for row in transform],parts=parts,textures=textures,surface_checks=surface_checks,selection_checks=selection_checks,
                  materials=recipe['materials'],material_aliases=aliases,rights=recipe['rights'],pack_decision=decision,credits=credits(recipe,['Explicit object selection; geometric SI scale/origin normalization; explicit PBR conversion; FBX export']+(['Explicit proper-rigid component source poses before SI normalization'] if poses else [])+recipe.get('changes',[])),
                  prepared_blend=dict(file=prepared_blend.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(prepared_blend.read_bytes()).hexdigest()),configuration=recipe.get('configuration'),
                  passed=True,roundtrip_bound_error_m=maximum_error,roundtrip_uv_error=maximum_uv_error,checked_textured_corners=checked_corners,runtime_admitted=False,runtime_admission_allowed=recipe.get('runtime_admission_allowed',True),
                  limitations=['Staged conversion; Unreal import, appearance at sensor distances and motion/profile checks remain required.',
                               'Explicit PBR parameters are appearance priors unless the recipe states otherwise; no automatic procedural shader baking.',
                               'Geometry scale/reference and rotor pivots are not aircraft CG, aerodynamic or mass-property identification.'])
    if poses:manifest['source_pose_checks']=pose_checks
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('TRUTHTRACKS_SHARED_ASSET_PREPARED '+recipe['id'])

if __name__=='__main__':main()
