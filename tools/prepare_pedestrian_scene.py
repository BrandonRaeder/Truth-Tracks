"""Original MIT. Opt-in mapped pedestrian appearance with final cover regeneration.

Local retained source only. Rebuild core/context physical masks, recognized
inferred understory, forest grass and cached mapped paving after admitted
selected-terrain-supported footways; preserve physical geometry and every tree row.
"""
import argparse,copy,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import shapely
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
if str(ROOT/'tools') not in sys.path:sys.path.append(str(ROOT/'tools'))
import prepare_pedestrian_surfaces as p


def raw_ids(scene):
    spec=scene.get('surroundings',{}).get('features',{}).get('understory')
    if not spec:return {},None
    data=json.loads(p.path(spec['file']).read_bytes());need_sha=hashlib.sha256(p.path(spec['file']).read_bytes()).hexdigest();assert need_sha==spec['sha256']
    expected=hashlib.sha256((ROOT/'tools/prepare_understory.py').read_bytes()).hexdigest()
    assert data['generator_sha256']==expected,'Do not regenerate/prune an unrecognized historical understory model'
    rows={row[0] if data['schema_version']==3 else row['id']:row for row in data['instances']}
    return rows,p.receipt(spec['file'])


def mask_guard(scene):
    """Zero all bilinear contributors through a .55m grass footprint.

    A contributing pixel centre can be one full pixel diagonal away from a
    query. The existing source classifiers use centre rasterization. Record
    this discretization guard instead of accepting residual edge coverage.
    """
    from prepare_context_ground import mask_spacing
    t=scene['terrain'];spacing=1. if scene.get('vegetation_evidence',{}).get('status')=='ready' else 2.
    fields=[dict(role='core',width=math.ceil((t['east_m']-t['west_m'])/spacing),height=math.ceil((t['north_m']-t['south_m'])/spacing),west_m=t['west_m'],east_m=t['east_m'],south_m=t['south_m'],north_m=t['north_m'])]
    c=scene.get('surroundings',{});f=c.get('features')
    if f:
        radius=min(f['radius_m'],max(map(abs,c['core_bounds_m']))+600);spacing=mask_spacing(radius);size=math.ceil(2*radius/spacing)
        fields.append(dict(role='context',width=size,height=size,west_m=-radius,east_m=radius,south_m=-radius,north_m=radius))
    for f in fields:f['pixel_diagonal_m']=math.hypot((f['east_m']-f['west_m'])/f['width'],(f['north_m']-f['south_m'])/f['height'])
    margin=.55+max(f['pixel_diagonal_m'] for f in fields)+.0001
    assert .55<=margin<=4,'Physical masks too coarse for bounded path vegetation clearance'
    return margin,fields


def prepare(parent,folder,*,proposal_cache=None,terrain_mode='runtime',native_support=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);original=json.loads(p.path(parent).read_bytes());trees=copy.deepcopy(original.get('vegetation'));old_ids,old_ref=raw_ids(original)
    # Actual ribbons already exclude core shrub wind footprints. Preserve
    # rows and rebind natural masks only with explicit local eligibility proof.
    if proposal_cache is None:proposal=p.prepare(parent,folder/'geometry_proposal',regenerate_masks=True,terrain_mode=terrain_mode,native_support=native_support)
    else:
        proposal=json.loads(p.path(proposal_cache).read_bytes());assert proposal['passed'];assert p.receipt(proposal['payload']['file'])==proposal['payload']
        cached=json.loads(p.path(proposal['payload']['file']).read_bytes());assert cached['parent_scene']==p.receipt(parent) and cached['producer']==p.receipt(p.__file__),'Geometry cache source/code changed'
    geometry=json.loads(p.path(proposal['payload']['file']).read_bytes());triangles=[]
    assert geometry['support']['terrain_mode']==terrain_mode,'Cached actual terrain mode differs'
    if terrain_mode=='native':
        from native_footway_support import validate
        _,_,_,bound=validate(p.render_terrain(original),native_support)
        assert geometry['support']['native_landscape']==bound,'Cached native source/readback differs'
    else:assert native_support is None
    for mesh in geometry['meshes'].values():
        if mesh['triangles']:triangles.extend(shapely.polygons(np.asarray(mesh['vertices'])[np.asarray(mesh['triangles']).reshape(-1,3),:2]))
    # Snap only the exclusion envelope, never rendered triangles. A two-micron
    # outward guard joins numerical cracks between adjacent source-grid pieces.
    # Its actual containment is checked before any ground mask is rebuilt.
    exact_footprint=shapely.union_all(triangles)
    footprint=shapely.union_all(triangles,grid_size=1e-6).buffer(2e-6,join_style='mitre').simplify(1e-6,preserve_topology=True)
    assert exact_footprint.difference(footprint).area<1e-8,'Exclusion envelope misses rendered path'
    regions=[]
    for polygon in p.polygons(footprint):regions.append(dict(exterior=list(map(list,polygon.exterior.coords)),holes=[list(map(list,ring.coords)) for ring in polygon.interiors]))
    margin,mask_fields=mask_guard(original)
    exclusion=dict(schema_version=1,origin=original['origin'],regions=regions,vegetation_margin_m=margin,mask_footprint_guard=dict(grass_footprint_radius_m=.55,output_fields=mask_fields,model='maximum_output_pixel_diagonal_plus_grass_footprint_v1'),envelope_snap_m=1e-6,envelope_outward_guard_m=2e-6,exact_geometry_missed_area_m2=float(exact_footprint.difference(footprint).area),source=geometry['source'],geometry_proposal=p.receipt(proposal['payload']['file']),scope='Supported admitted footway footprint with recorded conservative physical-mask guard. The guard clears bilinear mask contributors and the existing .55m grass footprint; it is not a surveyed path/curb width. Trees are never removed.')
    data=p.canonical(exclusion)+b'\n';digest=hashlib.sha256(data).hexdigest();exfile=ROOT/'data/pedestrian_surfaces/exclusions'/ (digest[:24]+'.json');exfile.parent.mkdir(parents=True,exist_ok=True);exfile.write_bytes(data)
    scene=copy.deepcopy(original);scene['pedestrian_ground_exclusions']=dict(schema_version=1,terrain_mode=terrain_mode,file=exfile.relative_to(ROOT).as_posix(),sha256=digest)
    working=folder/'masked_parent.json';working.write_bytes(p.canonical(scene)+b'\n')
    import prepare_surface_mask,prepare_context_ground,prepare_understory,prepare_forest_grass,prepare_urban_ground
    print('MASK core '+str(folder.name),flush=True);prepare_surface_mask.prepare(working)
    scene=json.loads(working.read_bytes())
    print('MASK context '+str(folder.name),flush=True);scene=prepare_context_ground.prepare(scene)
    print('VEGETATION understory '+str(folder.name),flush=True);scene=prepare_understory.prepare(scene,spacing=2.,limit=300000,dense=True)
    print('VEGETATION forest grass '+str(folder.name),flush=True);scene=prepare_forest_grass.prepare(scene)
    assert scene.get('vegetation')==trees,'Mapped/unknown/core tree rows must remain untouched'
    new_ids,new_ref=raw_ids(scene);removed=sorted(set(old_ids)-set(new_ids));new=sorted(set(new_ids)-set(old_ids));assert not new,'Mask exclusions must not invent additional understory candidates'
    prune=dict(source_layer=old_ref,derived_layer=new_ref,removed=[dict(id=i,reason='inferred_understory_no_longer_supported_after_mapped_footway_physical_mask_regeneration') for i in removed],preserved_rows=len(new_ids),source_profile=geometry['source'],trees_unchanged=True,no_new_inferred_understory=True)
    for i in new_ids:assert new_ids[i]==old_ids[i],'Remaining inferred understory row changed outside removal'
    scene['pedestrian_vegetation_rebuild']=prune;working.write_bytes(p.canonical(scene)+b'\n')
    # The existing acquired same-origin paving source is explicitly reused.
    source_pack=folder/'paving_source_pack.json';source_pack.write_bytes(p.canonical({k:original[k] for k in ('ground_surface_areas','ground_surface_evidence')})+b'\n')
    print('MASK cached paving '+str(folder.name),flush=True);prepare_urban_ground.prepare(working,output_dir=folder/'paving',source_pack=source_pack,require_source=True)
    scene=json.loads(working.read_bytes());assert scene.get('vegetation')==trees
    from pedestrian_shrub_preservation import preserve as preserve_core_shrubs
    shrub_proof=preserve_core_shrubs(original,scene,exact_footprint,p.receipt(parent))
    from pedestrian_deadwood_rebuild import rebuild as rebuild_deadwood
    deadwood_proof=rebuild_deadwood(original,scene,p.receipt(parent))
    working.write_bytes(p.canonical(scene)+b'\n')
    # Geometry is reused only after an actual comparison of every physical
    # support/obstacle input; material masks/derived inferred ground cover differ.
    for key in ('terrain','terrain_bathymetry','inland_bathymetry','terrain_grading','road_surfaces','roads','buildings','coast','inland_water','water_surfaces'):
        assert original.get(key)==scene.get(key),'Physical geometry input changed: '+key
    assert original.get('surroundings',{}).get('features',{}).get('sha256')==scene.get('surroundings',{}).get('features',{}).get('sha256')
    geometry['geometry_source_scene']=geometry['parent_scene'];geometry['parent_scene']=p.receipt(working);geometry['final_producer']=p.receipt(__file__);geometry['vegetation_regeneration']=dict(mask_exclusions=scene['pedestrian_ground_exclusions'],pruned_inferred_understory_ids=removed,mapped_and_unknown_tree_rows_preserved=True,physical_support_and_obstacle_inputs_compared_unchanged=True)
    if shrub_proof:geometry['vegetation_regeneration']['core_shrubs']=shrub_proof
    if deadwood_proof:geometry['vegetation_regeneration']['deadwood']=deadwood_proof
    payload=p.canonical(geometry)+b'\n';h=hashlib.sha256(payload).hexdigest();destination=ROOT/'data/pedestrian_surfaces'/(h[:24]+'.json');destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(payload)
    scene['pedestrian_surfaces']=dict(schema_version=1,model=p.MODEL,terrain_mode=terrain_mode,file=destination.relative_to(ROOT).as_posix(),sha256=h,bytes=len(payload),ways=proposal['ways'],triangles=proposal['triangles'])
    output=folder/'scene.json';output.write_bytes(p.canonical(scene)+b'\n')
    import sys
    names=('prepare_pedestrian_scene','prepare_pedestrian_surfaces','pedestrian_surface_exclusions','prepare_surface_mask','prepare_context_ground','prepare_understory','prepare_forest_grass','prepare_urban_ground','pedestrian_shrub_preservation','pedestrian_deadwood_rebuild','prepare_deadwood')
    sources={name:p.receipt(sys.modules[name].__file__) for name in names if name in sys.modules}
    result=dict(passed=True,native_ready=True,scene=p.receipt(output),payload=p.receipt(destination),parent=p.receipt(working),original_parent=p.receipt(parent),ways=proposal['ways'],triangles=proposal['triangles'],removed_inferred_understory=len(removed),tree_rows_unchanged=True,exclusions=scene['pedestrian_ground_exclusions'],executed_modules=sources,geometry_cache=p.receipt(proposal_cache) if proposal_cache else None,scope='Explicit final selected-terrain mask and inferred-cover regeneration. Mapped and unknown trees remain unchanged. Appearance only: no drivable roads, crowd routes, surveyed widths or native/GPU acceptance.')
    (folder/'preparation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scene');parser.add_argument('--output-dir',required=True);parser.add_argument('--terrain-mode',choices=('runtime','native'),default='runtime');parser.add_argument('--native-support');a=parser.parse_args()
    print(json.dumps(prepare(a.scene,a.output_dir,terrain_mode=a.terrain_mode,native_support=a.native_support),indent=2))
