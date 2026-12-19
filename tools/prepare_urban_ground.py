"""Prepare bounded mapped paving for core and surrounding display ground.

One preserved paving extract feeds both masks. Existing semantic masks, imagery,
terrain, roads, buildings and assets are read only. Material guesses stay labeled.
"""
import argparse,datetime,hashlib,json,math,sys,uuid
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').is_file())
if str(ROOT/'tools') not in sys.path:sys.path.append(str(ROOT/'tools'))
from context_features import SurfaceSampler
from download_cache import DownloadCache
from context_budget_v1 import HARD_CONTEXT_BYTES
from prepare_context_ground import unsupported_pixels
from urban_paving import acquire_paving,prepare as prepare_paving

EXTENT_KEYS=('west_m','east_m','south_m','north_m')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def checked(root,spec):
    path=(root/spec['file']).resolve()
    # bound: the context feature file can reach the opt-in city collar budget (tools/context_budget_v1.py)
    if not path.is_relative_to(root) or path.stat().st_size>max(64*1024**2,HARD_CONTEXT_BYTES) or sha(path)!=spec['sha256']:
        raise ValueError('Paving preparation source path/size/hash mismatch')
    return path

def extent_union(extents):
    for extent in extents:
        if (any(not math.isfinite(extent[k]) for k in EXTENT_KEYS) or
            not extent['west_m']<extent['east_m'] or not extent['south_m']<extent['north_m']):
            raise ValueError('Invalid paving parent-mask extent')
    value=dict(west_m=min(e['west_m'] for e in extents),east_m=max(e['east_m'] for e in extents),
               south_m=min(e['south_m'] for e in extents),north_m=max(e['north_m'] for e in extents))
    if any(not math.isfinite(v) or abs(v)>5000 for v in value.values()):
        raise ValueError('Paving acquisition extent exceeds bounded5km local domain')
    return value

def validate_pack(scene,pack,extent,root):
    """A reusable local-ENU pack must bind its exact geographic origin."""
    from urban_paving import retain_ground_surface_areas
    from prepare_scene import from_xml,local_point
    evidence=pack['ground_surface_evidence'];source=evidence['source']
    expected={k:scene['origin'][k] for k in ('latitude','longitude')}
    if source.get('origin')!=expected:
        raise ValueError('Preserved paving source origin is missing or differs from the scene')
    source_extent=source['extent_m'];extent_union([source_extent])
    if (source_extent['west_m']>extent['west_m']+1e-6 or source_extent['east_m']<extent['east_m']-1e-6 or
        source_extent['south_m']>extent['south_m']+1e-6 or source_extent['north_m']<extent['north_m']-1e-6):
        raise ValueError('Preserved paving extract does not cover both requested masks')
    bounds=source.get('bbox_south_west_north_east')
    if not isinstance(bounds,list) or len(bounds)!=4 or any(not math.isfinite(x) for x in bounds):
        raise ValueError('Preserved paving source has no valid geographic query bounds')
    southwest=local_point(bounds[0],bounds[1],expected['latitude'],expected['longitude'],digits=None)
    northeast=local_point(bounds[2],bounds[3],expected['latitude'],expected['longitude'],digits=None)
    if (abs(southwest[0]-source_extent['west_m'])>1e-6 or abs(southwest[1]-source_extent['south_m'])>1e-6 or
        abs(northeast[0]-source_extent['east_m'])>1e-6 or abs(northeast[1]-source_extent['north_m'])>1e-6):
        raise ValueError('Paving source geographic bounds do not match its ENU extent/origin')
    file=checked(root,source)
    if file.stat().st_size>32*1024**2 or source.get('bytes')!=file.stat().st_size:
        raise ValueError('Paving source exceeds32MiB or has a false byte count')
    payload=file.read_bytes();raw=from_xml(payload) if payload.lstrip().startswith(b'<') else json.loads(payload)
    areas,reconstructed=retain_ground_surface_areas(raw,expected['latitude'],expected['longitude'],source)
    if (areas!=pack['ground_surface_areas'] or
        any(evidence.get(key,[])!=reconstructed[key] for key in ('exclusion_areas','highway_exclusions'))):
        raise ValueError('Paving source pack geometry/tags/exclusions do not match raw source')
    return source

def context_virtual(scene,folder,root):
    features=scene.get('surroundings',{}).get('features',{})
    ground=features.get('ground_materials')
    if not ground:return None,None
    context=scene['surroundings'];data=json.loads(checked(root,features).read_bytes())
    if ground['source_features_sha256']!=features['sha256'] or ground['source_land_mesh_sha256']!=context['meshes']['land']['sha256']:
        raise ValueError('Surrounding physical ground uses stale geometry')
    extent=ground['extent_m'];base=ground['masks']['base'];w,h=base['width'],base['height']
    # Same finite context mesh used by the existing context-ground producer.
    nx=min(1025,math.ceil((extent['east_m']-extent['west_m'])/4)+1)
    ny=min(1025,math.ceil((extent['north_m']-extent['south_m'])/4)+1)
    x,y=np.meshgrid(np.linspace(extent['west_m'],extent['east_m'],nx),np.linspace(extent['north_m'],extent['south_m'],ny))
    sampler=SurfaceSampler(scene)
    heights=sampler.sample(np.column_stack((x.ravel(),y.ravel()))).reshape(ny,nx)
    unsupported=~np.isfinite(heights)
    blocked=unsupported_pixels(unsupported,(h,w))
    support=np.where(blocked,0,255).astype(np.uint8);folder.mkdir(parents=True,exist_ok=True)
    support_path=folder/('display_support_'+hashlib.sha256(support.tobytes()).hexdigest()[:16]+'.png')
    Image.fromarray(support).save(support_path)
    display_support=dict(file=support_path.relative_to(root).as_posix(),sha256=sha(support_path),width=w,height=h,extent_m=dict(extent),
        source_land_mesh_sha256=context['meshes']['land']['sha256'],
        sampling_m=[(extent['east_m']-extent['west_m'])/(nx-1),(extent['north_m']-extent['south_m'])/(ny-1)],
        scope='Valid finite displayed land support with the existing conservative missing-support dilation; not new elevation data.')
    parent=dict(mask_file=base['file'],mask_sha256=base['sha256'],mask_width=w,mask_height=h,extent_m=dict(extent),display_support=display_support)
    for key,role in (('natural_surfaces','natural'),('forest_floor','forest')):
        spec=ground['masks'].get(role)
        if spec:parent[key]={**spec,'mask_file':spec['file'],'extent_m':dict(extent)}
    buildings=[]
    for building in data['buildings']:
        rings=building['wall_rings']
        buildings.append(dict(id=building['id'],footprint=[[p[0],p[1],0] for p in rings[0]],
            footprint_holes=[[[p[0],p[1],0] for p in ring] for ring in rings[1:]]))
    terrain={**extent,'width':nx,'height':ny,'heights_m':np.nan_to_num(heights).ravel().tolist()}
    # Used only to validate the identity of the retained core NIR reference;
    # sample_proxy itself respects that evidence's original smaller extent.
    if 'imagery_source' in scene['terrain']:terrain['imagery_source']=scene['terrain']['imagery_source']
    virtual=dict(origin=scene['origin'],terrain=terrain,ground_materials=parent,buildings=buildings,roads=[],
        landcover=scene.get('landcover',[]),source=scene['source'])
    for key in ('coast','inland_water','vegetation_evidence','canopy_evidence','pedestrian_ground_exclusions','mapped_ground_surfaces'):
        if scene.get(key):virtual[key]=scene[key]
    return virtual,dict(display_support=display_support,source_features_sha256=features['sha256'],mask_grid=[w,h],
                        scope='Same classifier, paving source and scene coordinate frame; own context physical-mask grid and finite display support.')

def prepare(path,output=None,*,output_dir=None,cache_gib=2.,require_source=False,source_pack=None,root=ROOT):
    root=Path(root).resolve();path=Path(path).resolve();target=Path(output).resolve() if output else path
    if not path.is_relative_to(root) or not target.is_relative_to(root):raise ValueError('Project-local scene paths required')
    if target!=path and target.exists():raise ValueError('Preserve an existing comparison output')
    original_sha=sha(path);scene=json.loads(path.read_bytes())
    if not scene.get('ground_materials'):
        return dict(status='not_applicable',reason='No prepared physical ground mask')
    folder=Path(output_dir).resolve() if output_dir else root/'data/urban_paving'/uuid.uuid4().hex
    if not folder.is_relative_to(root) or folder.exists():raise ValueError('Fresh project-local paving output directory required')
    folder.mkdir(parents=True);context=None;context_audit=None
    extents=[scene['ground_materials']['extent_m']]
    context_ground=scene.get('surroundings',{}).get('features',{}).get('ground_materials')
    if context_ground:extents.append(context_ground['extent_m'])
    extent=extent_union(extents)
    if not math.isfinite(cache_gib) or cache_gib<=0:raise ValueError('Positive cache budget required')
    acquisition_error=None
    try:
        if source_pack:
            pack_path=Path(source_pack).resolve()
            if not pack_path.is_relative_to(root) or pack_path.stat().st_size>64*1024**2:
                raise ValueError('Bounded project-local paving source pack required')
            pack=json.loads(pack_path.read_bytes())
        else:
            cache=DownloadCache(root/'data/cache/http',int(cache_gib*1024**3))
            try:pack=acquire_paving(scene,extent,folder/'source',cache)
            finally:cache.close()
        validate_pack(scene,pack,extent,root)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
        acquisition_error=type(error).__name__+': '+str(error);pack=None
    audit=dict(schema_version=1,source_scene_file=path.relative_to(root).as_posix(),source_scene_sha256=original_sha,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),requested_extent_m=extent,context_preparation=context_audit)
    if pack is None:
        audit.update(status='source_unavailable',reason=acquisition_error,appearance_preserved=True,
            scope='Previous ground appearance retained; only failure provenance added; no paving data fabricated.')
    else:
        context,context_audit=context_virtual(scene,folder/'context',root)
        audit['context_preparation']=context_audit
        scene.update(pack)
        child,core_audit=prepare_paving(scene,folder/'core',root=root)
        if child:scene['ground_materials']['urban_paving']=child
        else:scene['ground_materials'].pop('urban_paving',None)
        audit['core']=core_audit
        if context:
            context.update(pack)
            child,context_result=prepare_paving(context,folder/'context',root=root)
            parent=scene['surroundings']['features']['ground_materials']
            if child:parent['urban_paving']=child
            else:parent.pop('urban_paving',None)
            audit['context']=context_result
        audit.update(status='ready',source=pack['ground_surface_evidence']['source'],
            scope='Mapped paving or labeled parking-material priors only; same source for both grids. Existing source images/masks/terrain/structures unchanged.')
    report=folder/'preparation_report.json';report.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    scene['urban_paving_preparation']={k:v for k,v in audit.items() if k not in ('core','context')}
    scene['urban_paving_preparation']['report']={'file':report.relative_to(root).as_posix(),'sha256':sha(report)}
    if sha(path)!=original_sha:raise ValueError('Source scene changed during preparation')
    # Online publication already stages its scene; callers can also select a new
    # output for comparisons. Failed optional acquisition changes provenance only.
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix('.urban.tmp');temporary.write_text(json.dumps(scene,separators=(',',':'))+'\n',encoding='utf-8');temporary.replace(target)
    if pack is None and require_source:
        raise RuntimeError('Required paving source unavailable; failure provenance saved: '+str(report))
    return dict(status=audit['status'],report=report.relative_to(root).as_posix(),report_sha256=sha(report),
        output=target.relative_to(root).as_posix(),output_sha256=sha(target))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--output-dir',type=Path);p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--require-source',action='store_true');p.add_argument('--source-pack',type=Path)
    a=p.parse_args();print(json.dumps(prepare(a.scene,a.output,output_dir=a.output_dir,cache_gib=a.cache_gib,require_source=a.require_source,source_pack=a.source_pack),indent=2))
