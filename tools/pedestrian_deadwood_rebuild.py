"""Original MIT. Rebuild recognized inferred deadwood after footway masks.

Never delete a layer to bypass native admission or relabel old source hashes.
Use its exact current generator, original spacing/budget and unchanged terrain /
tree/asset inputs. Record removed inferred IDs and preserve surviving rows.
"""
import copy,hashlib,json,math
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
def need(ok,message):
    if not ok:raise ValueError(message)
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(canonical(v)).hexdigest()
def receipt(file,expected=None,limit=256*1024**2):
    p=Path(file);p=p if p.is_absolute() else ROOT/p;p=p.resolve();need(p.is_relative_to(ROOT) and p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized deadwood source');b=p.read_bytes();h=hashlib.sha256(b).hexdigest();need(expected is None or h==expected,'Deadwood source SHA mismatch');return dict(file=p.relative_to(ROOT).as_posix(),sha256=h,bytes=len(b))
def rebuild(original,scene,source_scene):
    old=original.get('deadwood')
    if old is None:
        need('deadwood' not in scene,'Footways invented a deadwood layer');return None
    import prepare_deadwood as generator
    from grade_roads import render_terrain
    need(scene.get('deadwood')==old and old.get('schema_version')==1,'Unsupported/mutated existing deadwood layer')
    gen=receipt(generator.__file__,old.get('generator_sha256'));catalog=receipt('data/assets/deadwood_catalog.json',old['asset_catalog_sha256']);terrain=generator.terrain_digest(render_terrain(original))
    need(old['terrain_sha256']==terrain==generator.terrain_digest(render_terrain(scene)),'Deadwood terrain support changed')
    for key in ('origin','terrain','terrain_bathymetry','inland_bathymetry','terrain_grading','landcover_raster','vegetation','roads','road_surfaces','buildings','coast','inland_water','water_surfaces'):
        need(original.get(key)==scene.get(key),'Deadwood physical/source input changed: '+key)
    og,ng=original['ground_materials'],scene['ground_materials'];need(old['ground_sha256']==og['mask_sha256'] and old['source_landcover_sha256']==original['landcover_raster']['source']['sha256'],'Original deadwood mask/class source is stale')
    on=og.get('natural_surfaces');nn=ng.get('natural_surfaces');need(old.get('natural_sha256')==(on['sha256'] if on else None),'Original deadwood natural source is stale')
    old_mask=receipt(og['mask_file'],og['mask_sha256']);new_mask=receipt(ng['mask_file'],ng['mask_sha256']);old_natural=receipt(on['mask_file'],on['sha256']) if on else None;new_natural=receipt(nn['mask_file'],nn['sha256']) if nn else None
    budget=old['maximum_instances'];spacing=old['spacing_m'];need(type(budget) is int and 1<=budget<=2000 and isinstance(spacing,(int,float)) and math.isfinite(spacing) and 16<=spacing<=40 and old['candidate_probability']==.4,'Unrecognized deadwood candidate policy')
    before={r['id']:r for r in old['instances']};need(len(before)==len(old['instances']),'Duplicate original deadwood IDs')
    generated=generator.prepare(scene,limit=budget,spacing=spacing);new=generated['deadwood'];after={r['id']:r for r in new['instances']}
    need(len(after)==len(new['instances']) and not set(after)-set(before),'Deadwood rebuild invented new candidates; explicit policy needed before admitting more')
    for identity,row in after.items():need(row==before[identity],'Surviving deadwood pose/contact fit changed')
    need({k:v for k,v in generated.items() if k!='deadwood'}=={k:v for k,v in scene.items() if k!='deadwood'},'Deadwood generator changed another layer')
    need(new['ground_sha256']==ng['mask_sha256'] and new['natural_sha256']==(nn['sha256'] if nn else None) and new['terrain_sha256']==terrain and new['asset_catalog_sha256']==catalog['sha256'] and new['generator_sha256']==gen['sha256'],'Regenerated deadwood still has stale bindings')
    removed=sorted(set(before)-set(after));proof=dict(schema_version=1,model='footway_deadwood_rebuild_v1',source_scene=source_scene,old_layer_canonical_sha256=digest(old),new_layer_canonical_sha256=digest(new),old_instances=len(before),instances=len(after),retained_ids=sorted(after),retained_rows_unchanged=True,removed=[dict(id=i,reason='recognized_current_generator_rejected_after_conservative_footway_physical_mask_and_obstacle_regeneration') for i in removed],new_ids=[],generator=gen,asset_catalog=catalog,old_ground_mask=old_mask,new_ground_mask=new_mask,old_natural_mask=old_natural,new_natural_mask=new_natural,terrain_sha256=terrain,spacing_m=spacing,maximum_instances=budget,rejections=new['rejections'],producer=receipt(__file__),scope='Re-executed current recognized inferred-log placement policy on final physical masks/exclusions. Surviving rows/poses unchanged, no new candidates or source-height changes. Removed IDs are inferred props losing conservative support, not surveyed-tree deletions or a blanket layer drop.')
    scene['deadwood']=new;scene['pedestrian_deadwood_rebuild']=proof;return proof
