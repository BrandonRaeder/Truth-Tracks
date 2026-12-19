"""Optional location-driven aerial RGB upgrade, preserving terrain/datum."""
import argparse
import json
from pathlib import Path
from download_cache import DownloadCache
from prepare_scene import local_point
from spain_imagery import ROOT,download,plausible,CoverageUnavailable


def prepare(path,cache_gib=2,max_size=8192):
    path=Path(path);scene=json.loads(path.read_bytes());terrain=scene['terrain']
    extent=terrain['dem_source']['response']['extent'];bbox=[extent[k] for k in ('xmin','ymin','xmax','ymax')]
    if not plausible(bbox):return dict(status='outside_pnoa_discovery_bounds')
    # This adapter currently upgrades the global baseline only. Avoid replacing
    # a surveyed local provider, or relabeling its spectral evidence.
    if scene.get('raster_profile',{}).get('id')!='global_baseline':return dict(status='retained_existing_regional_profile')
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        image,meta=download(bbox,max_size,cache)
        payload=image.read_bytes()
    except CoverageUnavailable as error:
        check=dict(provider='IGN PNOA',status='incomplete_footprint',reason=str(error))
        scene.setdefault('regional_source_checks',[]).append(check)
        tmp=path.with_suffix('.pnoa.tmp');tmp.write_text(json.dumps(scene,separators=(',',':')));tmp.replace(path)
        return check
    finally:cache.close()
    folder=ROOT/'data/rasters';folder.mkdir(parents=True,exist_ok=True)
    target=folder/('pnoa_'+meta['sha256'][:16]+'.png');target.write_bytes(payload)
    terrain['imagery_file']=target.relative_to(ROOT).as_posix();terrain['imagery_source']=meta
    terrain['imagery_resolution_m']=meta['output_spacing_m']
    lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    terrain['imagery_extent_m']=dict(zip(('west_m','south_m','east_m','north_m'),[*sw[:2],*ne[:2]]))
    regional_height=scene.get('raster_profile',{}).get('regional_elevation',{}).get('id')
    terrain['resolution_status']=('Aligned IGN 5 m terrain' if regional_height else 'Global DSM retained')+'; open PNOA aerial RGB with documented point-sampled GSD and explicit output texture cap.'
    scene['raster_profile']['regional_imagery']=dict(id='ign_pnoa',preferred_year=meta['acquisition_year'])
    scene['limitations']=[v for v in scene.get('limitations',[]) if not v.startswith('Global 10 m imagery')]
    scene['limitations'].append('PNOA aerial imagery improves display detail; '+('5 m aligned regional terrain' if regional_height else '30 m global DSM geometry')+' and independently dated land-cover evidence remain.')
    tmp=path.with_suffix('.pnoa.tmp');tmp.write_text(json.dumps(scene,separators=(',',':')));tmp.replace(path)
    return dict(status='pnoa_aerial',grid=[meta['response']['width'],meta['response']['height']],
                sampled_native_gsd_range_m=meta['sampled_native_gsd_range_m'],output_spacing_m=meta['output_spacing_m'],bytes=len(payload))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2)
    p.add_argument('--max-size',type=int,default=8192);a=p.parse_args()
    print(json.dumps(prepare(a.scene,a.cache_gib,a.max_size),indent=2))
