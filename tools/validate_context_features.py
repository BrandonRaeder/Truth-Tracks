"""Validate surrounding feature provenance, geometry and real-engine evidence."""
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from context_features import SurfaceSampler

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def check_scene(name,candidate=None,baseline=None,allow_native_seam_update=False):
    path=Path(candidate) if candidate else ROOT/f'data/scenes/detailed_context_{name}.json';scene=read(path);base=read(baseline or ROOT/f'data/scenes/context_{name}.json')
    stripped={**scene,'surroundings':{k:v for k,v in scene['surroundings'].items() if k!='features'}}
    if allow_native_seam_update:
        assert {k:v for k,v in scene.items() if k!='surroundings'}=={k:v for k,v in base.items() if k!='surroundings'}
        for kind in ('land','water','seabed'):assert scene['surroundings']['meshes'][kind]['sha256']==base['surroundings']['meshes'][kind]['sha256'],kind
        for key in ('imagery_sha256','collar_imagery_sha256','latitude','longitude','origin_altitude_m','core_bounds_m','radius_m','grid_spacing_m'):
            assert scene['surroundings'][key]==base['surroundings'][key],key
        # Full updated native mesh integrity/area/seam checks are performed by
        # validate_surroundings, not waived by this feature-only comparison.
        old_features=read(ROOT/base['surroundings']['features']['file'])
        new_features=read(ROOT/scene['surroundings']['features']['file'])
        assert old_features['buildings']==new_features['buildings'] and old_features['trees']==new_features['trees']
        base=stripped
    else:assert stripped==base,'Base context or detailed simulation changed'
    spec=scene['surroundings']['features'];file=(ROOT/spec['file']).resolve()
    assert file.is_relative_to((ROOT/'data/context_features').resolve()) and sha(file)==spec['sha256']
    assert file.stat().st_size==spec['bytes'] and file.stat().st_size<=48*1024**2
    data=read(file);source=data['source'];audit=data['audit']
    assert data['schema_version']==1 and data['display_only'] and audit['passed']
    assert source['context_sha256']==canonical(base['surroundings'])
    assert source['land_mesh_sha256']==base['surroundings']['meshes']['land']['sha256']
    assert data['radius_m']==spec['radius_m'] and data['latitude']==scene['origin']['latitude'] and data['longitude']==scene['origin']['longitude']
    assert data['origin_altitude_m']==scene['origin']['altitude_m']
    for filename,digest in source['generator_sources'].items():assert sha(ROOT/'tools'/filename)==digest,filename
    assert sha(ROOT/source['osm']['file'])==source['osm']['sha256']
    raster=source['landcover'];assert sha(ROOT/raster['file'])==raster['source']['sha256']
    assert sha(ROOT/spec['collar_imagery_file'])==spec['collar_imagery_sha256']==source['imagery']['sha256']
    with Image.open(ROOT/spec['collar_imagery_file']) as im:assert im.size==(4096,4096)
    assert len(data['buildings'])==spec['buildings']==audit['buildings']<=30000
    assert len(data['trees'])==spec['trees']==audit['trees']<=120000
    assert source['vegetation_assets']==read(ROOT/'data/assets/vegetation_catalog.json')
    sampler=SurfaceSampler(scene);foundation=[];bottom=[];elevated=[];roof_error=0.;vertex_budget=0
    assert len({b['id'] for b in data['buildings']})==len(data['buildings'])
    assert dict(collections.Counter(b['height_source'] for b in data['buildings']))==audit['height_sources']
    for building in data['buildings']:
        rings=[np.asarray(r,dtype=float) for r in building['wall_rings']]
        assert all(np.isfinite(r).all() and np.all(r[:,2]<r[:,3]) for r in rings),building['id']
        polygon=Polygon(rings[0][:,:2],[r[:,:2] for r in rings[1:]])
        assert polygon.is_valid and polygon.area>0,building['id']
        rv=np.asarray(building['roof_vertices']);indices=np.asarray(building['roof_triangles']).reshape(-1,3)
        assert np.isfinite(rv).all() and indices.min()>=0 and indices.max()<len(rv)
        triangles=rv[indices,:2];a=triangles[:,1]-triangles[:,0];b=triangles[:,2]-triangles[:,0]
        area=float(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()/2)
        error=abs(area-polygon.area);roof_error=max(roof_error,error)
        assert error<max(.001,polygon.area*1e-6),(building['id'],error)
        actual_height=float(rv[:,2].max()-building['base_m'])
        if building['height_source']=='osm_height' or building['roof_shape']=='flat':
            assert abs(actual_height-building['height_m'])<1e-6,(building['id'],actual_height)
        else:
            # Floor-count/default heights describe storeys. Their inferred roof
            # adds a bounded rise; an explicit OSM total height includes it.
            assert building['height_m']-1e-6<=actual_height<=building['height_m']*1.45+1e-6
        vertex_budget+=6*sum(len(r) for r in rings)+indices.size+len(building['underside_vertices'])
        for ring in rings:
            foundation.extend(ring[:,:2]);bottom.extend(ring[:,2]);elevated.extend([bool(building['min_height_m'])]*len(ring))
            if building['min_height_m']:assert np.max(abs(ring[:,2]-building['base_m']-building['min_height_m']))<1e-6
    assert vertex_budget==audit['building_vertex_budget']<=2000000
    z=sampler.sample(foundation);bottom=np.asarray(bottom);grounded=~np.asarray(elevated)
    assert np.isfinite(z).all()
    foundation_error=float(np.max(abs(bottom[grounded]+.08-z[grounded]))) if grounded.any() else 0
    assert foundation_error<1e-5,foundation_error
    trees=data['trees'];p=np.asarray([t['position'] for t in trees],dtype=float).reshape(-1,3)
    tree_error=0
    if len(p):
        assert np.isfinite(p).all() and np.max(abs(p[:,:2]))<=data['radius_m']
        bounds=base['surroundings']['core_bounds_m']
        assert not np.any((p[:,0]>=bounds[0])&(p[:,0]<=bounds[2])&(p[:,1]>=bounds[1])&(p[:,1]<=bounds[3]))
        actual=sampler.sample(p[:,:2]);assert np.isfinite(actual).all();tree_error=float(np.max(abs(actual-p[:,2])));assert tree_error<1e-5
        with Image.open(ROOT/raster['file']) as image:
            classes=np.asarray(image)
            u=(p[:,0]-raster['west_m'])/(raster['east_m']-raster['west_m']);v=(raster['north_m']-p[:,1])/(raster['north_m']-raster['south_m'])
            assert np.all((u>=0)&(u<1)&(v>=0)&(v<1))
            assert np.all(classes[(v*image.height).astype(int),(u*image.width).astype(int)]==10)
    return {'scene':name,'scene_sha256':sha(path),'core_unchanged':True,'base_context_unchanged':not allow_native_seam_update,'radius_m':data['radius_m'],'buildings':len(data['buildings']),'trees':len(trees),
            'height_sources':audit['height_sources'],'omitted_buildings':len(audit['omitted']),'building_vertex_budget':vertex_budget,'maximum_foundation_error_m':foundation_error,'maximum_tree_ground_error_m':tree_error,'maximum_roof_area_error_m2':roof_error,
            'added_runtime_artifact_bytes':file.stat().st_size+(ROOT/spec['collar_imagery_file']).stat().st_size,'source':source,'limitations':data['limitations']}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');parser.add_argument('--geometry-only',action='store_true');args=parser.parse_args()
    if args.publish and args.geometry_only:parser.error('Publication requires actual runtime evidence')
    scenes=[check_scene(n) for n in ('alki','denver')]
    if args.geometry_only:
        print(json.dumps([{k:v for k,v in s.items() if k not in ('source','limitations')} for s in scenes],indent=2));return
    reports=['context_features_final_visual.json','context_features_fleet_visual.json','context_features_native_rgb.json','context_features_runtime_rgb.json','context_features_rgb_validation.json','context_features_scene_switch.json','context_features_rejection.json']
    for report in reports:assert read(ROOT/'reports'/report)['passed'],report
    runs=[];timings=[]
    for report in reports[:4]:
        value=read(ROOT/'reports'/report)
        if 'results' in value:
            for result in value['results']:runs.extend(Path(x['run']) for x in result['runs'])
        else:runs.extend(Path(x) for x in value['runs'])
    expected={'online_'+s['scene']:s for s in scenes}
    for run in runs:
        manifest=read(run/'manifest.json');assert sha(run/'scene.json')==expected[manifest['scene']]['scene_sha256'],'Stale render'
        assert manifest['surroundings_provenance']==read(run/'scene.json')['surroundings']
        if (run/'render_frame_timing.json').exists():timings.append({'run':str(run),'timing':read(run/'render_frame_timing.json')})
    for report in reports[:4]:
        value=read(ROOT/'reports'/report);logs=[Path(x['log']) for x in value['results']] if 'results' in value else [Path(value['log'])]
        for log in logs:
            text=log.read_text(errors='replace');assert 'TRUTHTRACKS_CONTEXT_FEATURES_READY' in text
            assert 'TRUTHTRACKS_CONTEXT_FEATURES_INVALID' not in text
    switch=read(ROOT/'reports/context_features_scene_switch.json');switch_log=Path(switch['log']).read_text(errors='replace')
    assert switch_log.count('TRUTHTRACKS_CONTEXT_FEATURES_READY')>=4 and 'TRUTHTRACKS_CONTEXT_FEATURES_INVALID' not in switch_log
    previous=Path(read(ROOT/'reports/original_fleet_visual.json')['results'][0]['runs'][0]['run'])
    current=Path(read(ROOT/'reports/context_features_fleet_visual.json')['results'][0]['runs'][0]['run'])
    cars=lambda folder:b''.join(line for line in (folder/'tracks.csv').read_bytes().splitlines(keepends=True) if b',car,' in line)
    assert cars(previous) and cars(previous)==cars(current),'Car tracks changed'
    assert sha(previous/'fleet.bin')==sha(current/'fleet.bin'),'Fleet motion changed'
    tests=(ROOT/'Saved/Logs/test_context_features.log').read_text(errors='replace');match=re.search(r'Ran (\d+) tests',tests);assert match and '\nOK' in tests
    for target in ('editor','game'):assert 'Result: Succeeded' in (ROOT/f'Saved/Logs/build_context_features_{target}.log').read_text(errors='replace')
    result={'passed':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scenes':scenes,'evidence_reports':reports,'python_tests':int(match[1]),'editor_and_game_builds':True,'car_tracks_unchanged':True,'fleet_motion_unchanged':True,
            'frame_timing_observations':timings,'timing_scope':'Full frame intervals, including screenshot/audit/UI stalls; not isolated GPU measurements or a controlled comparative benchmark.',
            'visual_assessment':'Surrounding houses, urban structures and wooded areas now fill the former empty boundary. Distant facades and static tree species remain generic; vegetation density and material transitions remain visible. No photorealism, regional ecology or worldwide coverage acceptance.',
            'renderer_sources':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'Source/TruthTracks/TruthContextFeatures.cpp',ROOT/'Source/TruthTracks/TruthSurroundings.cpp',ROOT/'tools/author_context_buildings.py',ROOT/'tools/author_context_material.py']},'published':False}
    if args.publish:
        for scene in scenes:
            source=ROOT/f'data/scenes/detailed_context_{scene["scene"]}.json';target=ROOT/f'data/scenes/online_{scene["scene"]}.json'
            assert sha(source)==scene['scene_sha256'];temporary=target.with_suffix('.feature-publish.tmp');temporary.write_bytes(source.read_bytes());temporary.replace(target)
        result['published']=True
    (ROOT/'reports/context_features_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('scenes','frame_timing_observations')},indent=2))

if __name__=='__main__':main()
