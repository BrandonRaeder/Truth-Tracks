"""Prepare bounded surrounding buildings/trees without changing the simulation core."""
import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import shapely
from shapely.geometry import Polygon,box
from context_features import ROOT,acquire,buildings,structure,SurfaceSampler,digest
from context_imagery import download as download_context_imagery
from prepare_scene import local_point,number
from context_vegetation import prepare_trees
from download_cache import DownloadCache
import context_budget_v1

# Display budget tier; prepare_context_features_v2.py --feature-budget city swaps in the opt-in city tier.
BUDGET=context_budget_v1.tier('standard')

def ambiguous_roof_clearance(record):
    tags=record['tags']
    return (tags.get('building')=='roof' or tags.get('building:part')=='roof') and number(tags.get('min_height'),number(tags.get('building:min_level'),0)*3.1)<=0


def overlaps_detailed_building(shape,existing):
    # Adjacent mapped terrace houses can share a boundary; that is not duplicate
    # rendered coverage. The 0.01 m2 tolerance absorbs small source-ring rounding only.
    return any(shape.intersection(existing.geometries[i]).area>.01
               for i in existing.query(shape,predicate='intersects'))



def prune_inferred_core_stems(scene,built):
    """Remove generated ground stems inside admitted solids, retaining holes."""
    vegetation=scene.get('vegetation',{});rows=vegetation.get('instances',[])
    known=vegetation.get('profile') in ('climate_conditioned_functional_v1','temperate_mixed_prototype') and 'inferred' in vegetation.get('placement_source','').lower()
    solids=[item for item in built if item['min_height_m']==0]
    shapes=[Polygon([p[:2] for p in item['wall_rings'][0]],[[p[:2] for p in ring] for ring in item['wall_rings'][1:]]) for item in solids]
    tree=shapely.STRtree(shapes);kept=[];removed=[]
    for row in rows:
        inferred=known and re.fullmatch(r'tree_[0-9a-f]{16}',row.get('id','')) is not None and not any(k in row for k in ('urban_canopy','source_id','osm_id','mapped_source','survey_id','mapped'))
        inferred=inferred and row.get('tags',{}).get('natural')!='tree'
        hit=tree.query(shapely.Point(row['position'][:2]),predicate='within') if inferred else []
        if len(hit):removed.append({'id':row['id'],'building_ids':sorted(solids[i]['id'] for i in hit),'reason':'Generated ground stem inside admitted mapped solid footprint'})
        else:kept.append(row)
    return kept,{'schema_version':1,'input_count':len(rows),'output_count':len(kept),'removed':removed,
        'scope':'Known procedural core-tree profiles and deterministic generated IDs only; mapped/unknown stems, courtyard holes, raised structures and nearby canopy overhangs retained.'}


def prepare(scene_path,output,radius=2000,spacing=12,cache_gib=2,fetch_only=False,building_diversity=False,building_seed=42):
    source_payload=Path(scene_path).read_bytes();input_sha=hashlib.sha256(source_payload).hexdigest()
    scene=json.loads(source_payload);del source_payload
    context=scene['surroundings'];building_prior=None
    if building_diversity:
        from building_height_priors import Prior
        proof=scene.get('building_diversity_generation',{})
        if proof.get('version')!=1 or proof.get('seed')!=building_seed:raise ValueError('Prepare core diversity first with the same seed')
        building_prior=Prior(scene,building_seed)
        if proof['mapped_core_support_sha256']!=building_prior.corpus_sha256:raise ValueError('Core/context mapped support differs')
    if not 1000<=radius<=5000 or radius>context['radius_m']-100 or not 8<=spacing<=30:raise ValueError('Feature radius must be 1â€“5 km within context; tree spacing 8â€“30 m')
    raw,source=acquire(scene,radius,cache_gib)
    raw_folder=ROOT/'data/context_features/raw';raw_folder.mkdir(parents=True,exist_ok=True)
    raw_path=raw_folder/(source['sha256']+'.json')
    # Preserve the original response bytes and hash, not a JSON reserialization.
    blob=ROOT/'data/cache/http/blobs'/source['sha256'];raw_path.write_bytes(blob.read_bytes())
    source={**source,'file':raw_path.relative_to(ROOT).as_posix()}
    if fetch_only:
        Path(output).write_text(json.dumps(source,indent=2),encoding='utf-8');print(json.dumps({'source':str(output),'elements':len(raw['elements'])}),flush=True);return
    records,omitted=buildings(raw,scene['origin']['latitude'],scene['origin']['longitude'])
    if len(records)>BUDGET['refuse_structures']:raise ValueError('More than %d structures: choose a smaller detail radius'%BUDGET['refuse_structures'])
    lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    existing_ids={b['id'] for b in scene['buildings']}
    existing=shapely.STRtree([Polygon([p[:2] for p in b['footprint']],[[p[:2] for p in hole] for hole in b.get('footprint_holes',[])]) for b in scene['buildings']])
    domain=box(-radius,-radius,radius,radius);sampler=SurfaceSampler(scene);built=[]
    for record in records:
        shape=record['geometry']
        if record['id'] in existing_ids or not domain.intersects(shape):continue
        if ambiguous_roof_clearance(record):
            omitted.append({'id':record['id'],'reason':'Roof lower clearance is unresolved; closed walls not inferred'});continue
        if overlaps_detailed_building(shape,existing):
            omitted.append({'id':record['id'],'reason':'Existing detailed building overlap'});continue
        for index,polygon in enumerate(shapely.get_parts(shape)):
            if not isinstance(polygon,Polygon) or polygon.area<2:continue
            if len(polygon.exterior.coords)>1500:omitted.append({'id':record['id'],'reason':'Footprint complexity exceeds display budget'});continue
            try:
                item=structure(record,polygon,sampler,building_prior=building_prior)
                if shape.geom_type=='MultiPolygon':item['id']+=f'/island_{index}'
                built.append(item)
            except (ValueError,shapely.errors.GEOSException) as error:omitted.append({'id':record['id'],'reason':str(error)})
    print('CONTEXT FEATURES buildings',len(built),flush=True)
    vertex_budget=sum(6*sum(len(ring) for ring in item['wall_rings'])+len(item['roof_triangles'])+len(item['underside_vertices']) for item in built)
    if vertex_budget>BUDGET['refuse_vertices']:raise ValueError('Surrounding building geometry exceeds %d vertices; choose a smaller detail radius'%BUDGET['refuse_vertices'])
    kept_stems,stem_pruning=prune_inferred_core_stems(scene,built)
    if 'vegetation' in scene:scene['vegetation']['instances']=kept_stems
    stem_pruning.update(input_scene_sha256=input_sha,source_osm={'file':source['file'],'sha256':source['sha256']})
    scene['context_building_stem_pruning']=stem_pruning
    state=ROOT/'data/preparation'/('feature_landcover_'+hashlib.sha256(json.dumps([scene['origin'],radius]).encode()).hexdigest()[:16]+'.json')
    state.write_text(json.dumps({'name':'feature_landcover','origin':scene['origin'],'radius_m':radius/1.25}),encoding='utf-8')
    subprocess.run([sys.executable,str(ROOT/'tools/prepare_landcover.py'),str(state),'--cache-gib',str(cache_gib)],check=True,timeout=300)
    raster=json.loads(state.read_text())['landcover_raster']
    trees,vegetation=prepare_trees(scene,raw,records,raster,radius,spacing)
    image_radius=radius+260;dy=image_radius/111000;dx=dy/math.cos(math.radians(lat))
    image_cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    image,imagery_source=download_context_imagery(scene,[lon-dx,lat-dy,lon+dx,lat+dy],4096,image_cache)
    image_folder=ROOT/'data/surroundings'/('features_'+imagery_source['sha256'][:16]);image_folder.mkdir(parents=True,exist_ok=True)
    image_path=image_folder/('imagery.png' if imagery_source.get('format')=='PNG' else 'imagery.jpg');image_path.write_bytes(image.read_bytes())
    image_cache.close()
    e=imagery_source['response']['extent'];sw=local_point(e['ymin'],e['xmin'],lat,lon);ne=local_point(e['ymax'],e['xmax'],lat,lon)
    image_spec={'collar_imagery_file':image_path.relative_to(ROOT).as_posix(),'collar_imagery_sha256':digest(image_path),'collar_imagery_extent_m':{'west_m':sw[0],'east_m':ne[0],'south_m':sw[1],'north_m':ne[1]}}
    generator={name:digest(ROOT/'tools'/name) for name in ('prepare_context_features.py','context_features.py','context_imagery.py','naip_context.py','generate_building_details.py','generate_vegetation.py','context_vegetation.py','ecology.py','wetlands.py','open_conifer.py')}
    if building_prior is not None:
        generator.update({name:digest(ROOT/'tools'/name) for name in ('building_height_priors.py','building_roof_forms.py')})
    context_base={k:v for k,v in context.items() if k!='features'}
    context_hash=hashlib.sha256(json.dumps(context_base,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    content={'schema_version':1,'latitude':lat,'longitude':lon,'origin_altitude_m':scene['origin']['altitude_m'],'radius_m':radius,'display_only':True,'buildings':built,'trees':trees,
             'source':{'osm':source,'landcover':raster,'imagery':imagery_source,'vegetation_model':vegetation,'vegetation_assets':json.loads((ROOT/'data/assets/vegetation_catalog.json').read_text()),'generator_sources':generator,'context_sha256':context_hash,'land_mesh_sha256':context['meshes']['land']['sha256']},
             'audit':{'passed':True,'buildings':len(built),'building_vertex_budget':vertex_budget,'building_parts':sum(b['is_part'] for b in built),'gabled':sum(b['roof_shape']=='gabled' for b in built),'height_sources':dict(collections.Counter(b['height_source'] for b in built)),'trees':len(trees),'omitted':omitted},
             'limitations':['Surrounding display geometry only; no collision, traffic routes, surveyed facades, or camera-driven detail streaming.',
                            'Footprints and tagged heights follow OSM; missing heights, roof shape, window patterns and material colours are explicitly inferred. Only flat and gabled roofs are represented; courtyards retain flat roofs.',
                            'Mapped building parts replace their parent outlines. Unmapped parts, unsupported relations and unsupported ground contact are omitted and counted. Overhanging parts have no inferred support columns.',
                            'Foundation/vegetation heights follow the displayed coarse terrain mesh, not an additional high-resolution survey. Scene-local coordinate and vertical-datum approximations remain.',
                            'Tree cover comes from 2021 10 m classification; individual positions/heights and functional types are inferred. Climate constraints are applied when a hashed ecology crop is present. Regional species assets, seasons, forest understory and survey changes remain pending.']}
    content['context_building_stem_pruning']=stem_pruning
    if building_prior is not None:
        content['building_diversity_generation']={**scene['building_diversity_generation'],'context_uses_same_mapped_core_support':True}
        content['limitations'][1]='Footprints and tagged dimensions follow OSM. Bounded missing-height priors and convex hip/pyramid/skillion roofs are explicitly inferred; unsupported forms and courtyards retain flat fallbacks.'
    payload=json.dumps(content,separators=(',',':')).encode();sha=hashlib.sha256(payload).hexdigest()
    if len(payload)>BUDGET['refuse_bytes']:raise ValueError('Context feature file exceeds %d MiB display budget'%(BUDGET['refuse_bytes']//1024**2))
    path=ROOT/'data/context_features'/(sha[:20]+'.json');path.write_bytes(payload)
    scene['surroundings']['features']={'schema_version':1,'file':path.relative_to(ROOT).as_posix(),'sha256':sha,'bytes':len(payload),'radius_m':radius,'tree_spacing_m':vegetation['context_density']['far_equivalent_spacing_m'],'requested_tree_spacing_m':spacing,'buildings':len(built),'trees':len(trees),'display_only':True,**image_spec}
    if digest(scene_path)!=input_sha:raise ValueError('Input scene changed during context preparation; previous output retained')
    target=Path(output);temporary=target.with_suffix('.features.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')),encoding='utf-8');temporary.replace(target)
    print(json.dumps({'output':str(target),'file':str(path),'bytes':len(payload),'buildings':len(built),'trees':len(trees),'height_sources':content['audit']['height_sources'],'omitted':len(omitted)}),flush=True)
    return content

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output-scene',type=Path,required=True)
    p.add_argument('--radius',type=float,default=2000);p.add_argument('--tree-spacing',type=float,default=12);p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--fetch-only',action='store_true');p.add_argument('--building-diversity',action='store_true');p.add_argument('--building-seed',type=int,default=42);a=p.parse_args()
    prepare(a.scene,a.output_scene,a.radius,a.tree_spacing,a.cache_gib,a.fetch_only,a.building_diversity,a.building_seed)
