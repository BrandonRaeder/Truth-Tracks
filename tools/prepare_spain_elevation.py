"""Optional finer regional terrain stage before geometry/appearance preparation."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from download_cache import DownloadCache
from prepare_scene import local_point
from spain_elevation import ROOT,download,region,PROFILE,CoverageUnavailable

def prepare(path,cache_gib=2,context_radius=0,feature_radius=0):
    path=Path(path);scene=json.loads(path.read_bytes());terrain=scene['terrain']
    extent=terrain['dem_source']['response']['extent'];bbox=[extent[k] for k in ('xmin','ymin','xmax','ymax')]
    try:region(bbox)
    except CoverageUnavailable:return dict(status='outside_spanish_terrain_domain')
    if scene.get('raster_profile',{}).get('id')!='global_baseline':return dict(status='retained_existing_regional_profile')
    # This is an early GPS stage: existing geometry anchored to a different DEM
    # must be regenerated, never moved implicitly by an imagery-style update.
    if any(key in scene for key in ('road_surfaces','ground_materials','surroundings')):
        raise ValueError('Prepare regional elevation before derived terrain geometry and appearance')
    lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        # Establish that every future displayed height window can use this
        # profile before replacing the core. Ocean/border holes retain baseline.
        radius=max(context_radius,feature_radius+260,scene['radius_m']*1.25+700)
        dy=radius/111000;dx=dy/np.cos(np.deg2rad(lat))
        outer=[lon-dx,lat-dy,lon+dx,lat+dy]
        download(outer,1025,cache)
        image,meta=download(bbox,2049,cache);payload=image.read_bytes()
    except CoverageUnavailable as error:
        check=dict(provider='IGN MDT05',status='incomplete_footprint',reason=str(error))
        scene.setdefault('regional_source_checks',[]).append(check)
        tmp=path.with_suffix('.mdt.tmp');tmp.write_text(json.dumps(scene,separators=(',',':')));tmp.replace(path);return check
    finally:cache.close()
    target=ROOT/'data/rasters'/('ign_dem_'+meta['sha256'][:16]+'.tif');target.write_bytes(payload)
    with Image.open(target) as im:values=np.asarray(im,dtype=np.float64)
    h,w=values.shape;origin=float(values[(h-1)//2:h//2+1,(w-1)//2:w//2+1].mean())
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    sx=(ne[0]-sw[0])/w;sy=(ne[1]-sw[1])/h
    terrain.update(width=w,height=h,west_m=sw[0]+sx/2,east_m=ne[0]-sx/2,south_m=sw[1]+sy/2,north_m=ne[1]-sy/2,
        heights_m=np.round(values-origin,4).ravel().tolist(),origin_source_elevation_m=origin,vertical_datum=meta['vertical_datum'],
        dem_source=meta,dem_file=target.relative_to(ROOT).as_posix(),sample_spacing_m=[sx,sy],native_dem_spacing_m=5,
        resolution_status='Open IGN 5 m terrain fallback aligned to EGM2008. Finer 2 m/0.5 m unattended acquisition remains pending; imagery resolution recorded separately.')
    scene['origin'].update(altitude_m=origin,vertical_datum=meta['vertical_datum'])
    scene['raster_profile']['regional_elevation']=dict(id=PROFILE,checked_radius_m=radius,vertical_datum=meta['vertical_datum'])
    scene['limitations']=[v for v in scene.get('limitations',[]) if not v.startswith('30 m surface elevation')]
    scene['limitations'].append('IGN terrain improves source spacing to 5 m; interpolated water, original survey dates/accuracy and geoid/horizontal model approximations remain.')
    tmp=path.with_suffix('.mdt.tmp');tmp.write_text(json.dumps(scene,separators=(',',':')));tmp.replace(path)
    return dict(status=PROFILE,core_grid=[w,h],spacing_m=[sx,sy],origin_egm2008_m=origin)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2)
    p.add_argument('--context-radius',type=float,default=0);p.add_argument('--feature-radius',type=float,default=0);a=p.parse_args()
    print(json.dumps(prepare(a.scene,a.cache_gib,a.context_radius,a.feature_radius),indent=2))
