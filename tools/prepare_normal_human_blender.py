"""Prepare a privately staged CC0 Mike_Freeman normal-human skeletal prototype.

Original minimal rig, scalar wardrobe materials and surface clothing shells.
Never save a source file; no Unreal launch or runtime/catalog admission.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from human_motion import Body, WalkPath, standing_pose, walking_pose

STAGE = ROOT / 'Saved/AssetStaging/humans_20261017'
OUT = STAGE / 'mike_normal_v3'
ROLES = ['Skin', 'Shirt', 'Trousers', 'Hair', 'Shoes']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def material(name, color):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    bsdf.inputs['Roughness'].default_value = .76 if name != 'Skin' else .58
    m.diffuse_color = (*color, 1)
    return m


def make_mesh(name, vertices, faces, slot):
    mesh = bpy.data.meshes.new(name); mesh.from_pydata(vertices, [], faces); mesh.update()
    obj = bpy.data.objects.new(name, mesh); bpy.context.collection.objects.link(obj)
    for m in MATERIALS: mesh.materials.append(m)
    for p in mesh.polygons: p.use_smooth = True; p.material_index = slot
    return obj


def normalized(point, scale, floor):
    # Source face points toward -Y. Convert to +X forward / +Y left / +Z up.
    return Vector((-point.y * scale, point.x * scale, (point.z - floor) * scale))


def make_rig():
    joints = dict(pelvis=(0, 0, .925), neck=(0, 0, 1.475), head=(0, 0, 1.615))
    for side, sign in (('left', 1), ('right', -1)):
        for key, value in dict(hip=(0, sign*.087, .905), knee=(.018, sign*.095, .485),
            ankle=(.008, sign*.092, .075), shoulder=(0, sign*.172, 1.425),
            elbow=(.012, sign*.405, 1.242), hand=(.018, sign*.602, 1.063)).items():
            joints[key+'_'+side] = value
    specs = [('root', (0,0,0), (0,0,.15), None, False, 'root'),
        ('pelvis', joints['pelvis'], (0,0,1.04), 'root', True, 'pelvis'),
        ('spine', joints['pelvis'], joints['neck'], 'pelvis', True, 'pelvis->neck'),
        ('neck', joints['neck'], joints['head'], 'spine', True, 'neck->head'),
        ('head', joints['head'], (0,0,1.745), 'neck', True, 'head+neck_direction')]
    for side, sign in (('left',1), ('right',-1)):
        specs.extend([
            ('clavicle_'+side, (0,0,1.425), joints['shoulder_'+side], 'spine', True, 'neck_offset->shoulder_'+side),
            ('upperarm_'+side, joints['shoulder_'+side], joints['elbow_'+side], 'clavicle_'+side, True, 'shoulder_'+side+'->elbow_'+side),
            ('forearm_'+side, joints['elbow_'+side], joints['hand_'+side], 'upperarm_'+side, True, 'elbow_'+side+'->hand_'+side),
            ('hand_'+side, joints['hand_'+side], (.018, sign*.66, 1.01), 'forearm_'+side, True, 'hand_'+side+'+forearm_direction'),
            ('thigh_'+side, joints['hip_'+side], joints['knee_'+side], 'pelvis', True, 'hip_'+side+'->knee_'+side),
            ('shin_'+side, joints['knee_'+side], joints['ankle_'+side], 'thigh_'+side, True, 'knee_'+side+'->ankle_'+side),
            ('foot_'+side, joints['ankle_'+side], (.14,sign*.092,.045), 'shin_'+side, True, 'ankle_'+side+'+sole_yaw')])
    armature = bpy.data.armatures.new('TruthHumanRig'); rig = bpy.data.objects.new('TruthHumanRig', armature)
    bpy.context.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig; rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for name, head, tail, parent, deform, mapping in specs:
        bone = armature.edit_bones.new(name); bone.head=head; bone.tail=tail
        bone.use_deform = deform; bone.inherit_scale='NONE'
        if parent: bone.parent=armature.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig, joints, specs


def segment_distance(p, a, b):
    a,b = Vector(a),Vector(b); d=b-a
    t=max(0.,min(1.,(p-a).dot(d)/d.length_squared))
    return (p-a-d*t).length, t


def clothing(body, rig):
    pieces = []
    # Geometry shells borrow the body topology and exact normalized skin weights.
    # Selection uses this base's explicit rest-space garment pattern, not scene data.
    for role in ('Shirt','Trousers','Shoes'):
        selected=[]
        for polygon in body.data.polygons:
            c=polygon.center
            torso=.86<c.z<1.45 and abs(c.y)<.22
            sleeve=False
            for sign in (-1,1):
                d,t=segment_distance(c,(0,sign*.172,1.425),(.012,sign*.405,1.242))
                sleeve |= d<.105 and t<.75 and c.z<1.49
            take=(torso or sleeve) if role=='Shirt' else (
                .105<c.z<.975 and abs(c.y)<.27 if role=='Trousers' else c.z<.125 and abs(c.y)<.23)
            if take: selected.append(polygon)
        indices=sorted({i for p in selected for i in p.vertices}); remap={i:n for n,i in enumerate(indices)}
        vertices=[]
        for index in indices:
            v=body.data.vertices[index]
            # Shirt lies outside the trousers at the waist; equal offsets on
            # overlapping source faces cause visible coplanar flicker.
            offset={'Shirt':.023,'Trousers':.011,'Shoes':.014}[role]
            p=v.co+v.normal*offset
            vertices.append(p)
        obj=make_mesh('Original_'+role,vertices,[[remap[i] for i in p.vertices] for p in selected],ROLES.index(role))
        for group in body.vertex_groups: obj.vertex_groups.new(name=group.name)
        for dst,src in enumerate(indices):
            for g in body.data.vertices[src].groups:
                obj.vertex_groups[g.group].add([dst],g.weight,'REPLACE')
        obj.parent=rig; mod=obj.modifiers.new('Armature','ARMATURE');mod.object=rig
        pieces.append(obj)
    return pieces


def normalize_weights(obj):
    deform={b.name for b in RIG.data.bones if b.use_deform}
    bad=[]; maximum=0; deviation=0.
    for vertex in obj.data.vertices:
        weights=[(obj.vertex_groups[g.group].name,g.weight) for g in vertex.groups
                 if obj.vertex_groups[g.group].name in deform and g.weight>1e-8]
        weights=sorted(weights,key=lambda x:x[1],reverse=True)[:4]
        total=sum(w for _,w in weights)
        if total<=1e-8: bad.append(vertex.index);continue
        for group in obj.vertex_groups: group.remove([vertex.index])
        for name,w in weights: obj.vertex_groups[name].add([vertex.index],w/total,'REPLACE')
        maximum=max(maximum,len(weights));deviation=max(deviation,abs(sum(w/total for _,w in weights)-1))
    if bad: raise ValueError('Unweighted body vertices: '+str(len(bad)))
    return dict(unweighted=0,max_influences=maximum,max_weight_sum_error=deviation)


def pose_targets(pose):
    j={k:Vector(v) for k,v in pose['joints_enu_m'].items()}
    up=(j['head']-j['neck']).normalized()
    targets={'root':(Vector((j['pelvis'].x,j['pelvis'].y,pose['feet']['left']['sole_enu_m'][2])),None),
             'pelvis':(j['pelvis'],j['pelvis']+up*.115),
             'spine':(j['pelvis'],j['neck']), 'neck':(j['neck'],j['head']),
             'head':(j['head'],j['head']+up*.13)}
    for side,index in (('left',0),('right',1)):
        targets['clavicle_'+side]=(j['neck']-up*.05,j['shoulder_'+side])
        targets['upperarm_'+side]=(j['shoulder_'+side],j['elbow_'+side])
        targets['forearm_'+side]=(j['elbow_'+side],j['hand_'+side])
        direction=(j['hand_'+side]-j['elbow_'+side]).normalized()
        targets['hand_'+side]=(j['hand_'+side],j['hand_'+side]+direction*.079)
        targets['thigh_'+side]=(j['hip_'+side],j['knee_'+side])
        targets['shin_'+side]=(j['knee_'+side],j['ankle_'+side])
        yaw=pose['feet'][side]['yaw_rad']; forward=Vector((math.cos(yaw),math.sin(yaw),0))
        targets['foot_'+side]=(j['ankle_'+side],j['ankle_'+side]+forward*.132-up*.03)
    return targets


def set_pose(pose):
    targets=pose_targets(pose)
    for bone in RIG.data.bones:
        head,tail=targets[bone.name]
        if tail is None:
            matrix=Matrix.Translation(head)
        else:
            rest_direction=(bone.tail_local-bone.head_local).normalized()
            direction=(tail-head).normalized()
            rotation=rest_direction.rotation_difference(direction).to_matrix().to_4x4() @ bone.matrix_local.to_quaternion().to_matrix().to_4x4()
            scale=Matrix.Diagonal((1.,(tail-head).length/bone.length,1.,1.))
            matrix=Matrix.Translation(head) @ rotation @ scale
        RIG.pose.bones[bone.name].matrix=matrix
        bpy.context.view_layer.update()


def render_preview(mesh):
    scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=20
    scene.render.threads_mode='FIXED';scene.render.threads=2
    scene.render.resolution_x=520;scene.render.resolution_y=640;scene.render.resolution_percentage=100
    scene.world=bpy.data.worlds.new('PreviewWorld');scene.world.use_nodes=True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.14,.17,.2,1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value=.5
    bpy.ops.object.camera_add(location=(3,-4,2.1));camera=bpy.context.object
    camera.rotation_euler=(Vector((0,0,.9))-camera.location).to_track_quat('-Z','Y').to_euler()
    camera.data.type='ORTHO';camera.data.ortho_scale=2.1;scene.camera=camera
    for location,energy in (((3,-4,5),600),((-2,3,4),400)):
        bpy.ops.object.light_add(type='AREA',location=location);light=bpy.context.object
        light.data.energy=energy;light.data.size=4
        light.rotation_euler=(Vector((0,0,.9))-light.location).to_track_quat('-Z','Y').to_euler()
    path=WalkPath([(-5,0),(5,0)])
    samples=[('standing',standing_pose((0,0),0,lambda x,y:0.,0,body=Body())),
             ('walking_0',walking_pose(path,5,lambda x,y:0.,Body())),
             ('walking_1',walking_pose(path,5.3,lambda x,y:0.,Body()))]
    validation=[]
    for name,pose in samples:
        set_pose(pose)
        evaluated=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get());data=evaluated.to_mesh()
        points=[mesh.matrix_world @ v.co for v in data.vertices]
        assert all(math.isfinite(c) for v in points for c in v)
        validation.append(dict(name=name,finite_vertices=len(points),
            min=[min(v[i] for v in points) for i in range(3)],max=[max(v[i] for v in points) for i in range(3)]))
        evaluated.to_mesh_clear()
        scene.render.image_settings.file_format='PNG';scene.render.filepath=str(OUT/(name+'.png'))
        bpy.ops.render.render(write_still=True)
    save_json('preview_landmarks.json',dict(samples=[dict(name=name,pose=pose) for name,pose in samples],
        scope='Three original explicit-distance landmark poses used for the actual CPU images, not continuous animation acceptance.'))
    return validation


def main():
    global MATERIALS,RIG
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    if OUT.exists(): raise ValueError('Preserve prior staged output; use a new version')
    OUT.mkdir(parents=True)
    inventory=json.loads((ROOT/'data/assets/source_catalogs/humans_20261017/inventory.json').read_bytes())
    row=next(r for r in inventory['results'] if r['download_name']=='Mike_Freeman human basemesh.zip')
    source=row['blend_files'][0];source_path=ROOT/source['file'];assert sha(source_path)==source['sha256']
    bpy.ops.wm.open_mainfile(filepath=str(source_path),load_ui=False,use_scripts=False)
    original=bpy.data.objects['Mike_Freeman']
    world_vertices=[original.matrix_world @ v.co for v in original.data.vertices]
    floor=min(v.z for v in world_vertices);height=max(v.z for v in world_vertices)-floor;scale=1.75/height
    vertices=[normalized(v,scale,floor) for v in world_vertices]
    faces=[list(p.vertices) for p in original.data.polygons]
    hair_source=bpy.data.objects.get('hair')
    hair_vertices=[normalized(hair_source.matrix_world@v.co,scale,floor) for v in hair_source.data.vertices]
    hair_faces=[list(p.vertices) for p in hair_source.data.polygons]
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    for text in list(bpy.data.texts): bpy.data.texts.remove(text)
    MATERIALS=[material(n,c) for n,c in zip(ROLES,[(.38,.20,.12),(.06,.19,.34),(.09,.11,.14),(.045,.022,.012),(.025,.027,.032)])]
    body=make_mesh('HumanBody',vertices,faces,0)
    RIG,joints,specs=make_rig()
    bpy.ops.object.select_all(action='DESELECT');body.select_set(True);RIG.select_set(True);bpy.context.view_layer.objects.active=RIG
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    weights=normalize_weights(body)
    pieces=clothing(body,RIG)
    hair=make_mesh('Hair',hair_vertices,hair_faces,3)
    bpy.ops.object.select_all(action='DESELECT');hair.select_set(True);bpy.context.view_layer.objects.active=hair
    decimate=hair.modifiers.new('BoundedHairSimplification','DECIMATE');decimate.ratio=.09
    bpy.ops.object.modifier_apply(modifier=decimate.name)
    hair.vertex_groups.new(name='head').add(list(range(len(hair.data.vertices))),1.,'REPLACE')
    hair.parent=RIG;hair.modifiers.new('Armature','ARMATURE').object=RIG
    bpy.ops.object.select_all(action='DESELECT')
    for obj in [body,*pieces,hair]:obj.select_set(True)
    bpy.context.view_layer.objects.active=body;bpy.ops.object.join();mesh=bpy.context.object;mesh.name='TruthHuman_Mike_Freeman'
    bpy.context.scene.unit_settings.system='METRIC';bpy.context.scene.unit_settings.scale_length=1.
    bones=[dict(name=b.name,parent=b.parent.name if b.parent else None,deform=b.use_deform,
        head_enu_m=list(b.head_local),tail_enu_m=list(b.tail_local),length_m=b.length,
        matrix_local=[list(r) for r in b.matrix_local],mapping=next(s[5] for s in specs if s[0]==b.name)) for b in RIG.data.bones]
    bpy.ops.object.select_all(action='DESELECT');mesh.select_set(True);RIG.select_set(True)
    fbx=OUT/'TruthHuman_Mike_Freeman.fbx'
    bpy.ops.export_scene.fbx(filepath=str(fbx),use_selection=True,object_types={'MESH','ARMATURE'},
        apply_unit_scale=True,apply_scale_options='FBX_SCALE_UNITS',axis_forward='-Y',axis_up='Z',
        mesh_smooth_type='FACE',add_leaf_bones=False,bake_anim=False,path_mode='STRIP',use_armature_deform_only=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'prepared.blend'),check_existing=False)
    report=dict(schema_version=1,passed=False,source=source,rights=row['rights'],
        source_creator_embedded='Péter Józsa Jr. (PixelPete); explicit Mike_Freeman_License.txt CC0 dedication',
        source_archive_sha256=row['archive']['sha256'],source_unchanged=sha(source_path)==source['sha256'],
        axes='Local SI metres: +X forward, +Y left, +Z up; source -Y forward rotated +90 degrees about Z.',
        normalization=dict(source_height=height,source_floor=floor,uniform_scale=scale,target_stature_m=1.75),
        skeletal_export=dict(file=fbx.relative_to(ROOT).as_posix(),sha256=sha(fbx),axis_forward='-Y',axis_up='Z',
            apply_unit_scale=True,apply_scale_options='FBX_SCALE_UNITS',add_leaf_bones=False,bake_anim=False),
        rig=dict(name=RIG.name,bones=bones,rest_landmarks_enu_m=joints),weight_validation=weights,
        mesh=dict(vertices=len(mesh.data.vertices),triangles=sum(len(p.vertices)-2 for p in mesh.data.polygons),
            materials=[m.name for m in mesh.data.materials]),
        modifications=['SI normalization and forward-axis conversion','Original19-bone minimal rig with Blender heatweights normalized to max4 influences',
            'Original offset surface shirt/trousers/shoes shells inheriting body weights','Existing hair reduced by decimation and rigidly weighted to head',
            'Original scalar Skin/Shirt/Trousers/Hair/Shoes material palette','Source scene extras, eyebrows, embedded texts and unused source materials omitted'],
        limits=['Prototype auto weights require actual movement image review','Clothing is a thin offset fitted shell, not cloth dynamics',
            'Landmark retargeting approximates proportions; no finger/facial animation','Neutral FBX has no baked animation; explicit-clock runtime drives bones',
            'Native imported ref skeleton/unit/bounds must be read back before acceptance'],
        generator=dict(file=Path(__file__).relative_to(ROOT).as_posix(),sha256=sha(Path(__file__))))
    save_json('preparation_report.json',report)
    report['preview_poses']=render_preview(mesh)
    report['passed']=True
    save_json('preparation_report.json',report)
    print('NORMAL_HUMAN_PREPARED',json.dumps(dict(fbx=str(fbx),triangles=report['mesh']['triangles'],bones=len(bones),weights=weights)),flush=True)


if __name__=='__main__': main()
