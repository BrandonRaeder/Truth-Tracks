"""Optional dated stage evidence; this stage never changes terrain or water."""
import argparse,json
from pathlib import Path
from download_cache import DownloadCache
from eden_stage import ROOT,plausible,compatible,acquire,Unavailable
from prepare_location import replace_with_retry

def prepare(path,utc,radius,cache_gib=2,offline=False):
    path=Path(path);scene=json.loads(path.read_bytes());origin=scene['origin']
    if scene.get('lake_wetness',{}).get('version')==2:scene.pop('lake_wetness')
    if not plausible(origin['latitude'],origin['longitude']) or not compatible(scene):
        scene.pop('wetland_hydrology',None);scene.pop('wetland_water',None)
        status=dict(status='outside_eden_discovery_envelope' if not plausible(origin['latitude'],origin['longitude']) else 'unsupported_vertical_datum',reason='No inferred stage or vertical conversion')
        scene['wetland_hydrology_status']=status
        temporary=path.with_suffix('.stage.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));replace_with_retry(temporary,path)
        return status
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        spec=acquire(scene,utc,radius,cache,offline=offline);scene['wetland_hydrology']=spec
        scene.pop('wetland_water',None)
        status=dict(status='ready',surface_day=spec['surface_day'],spacing_m=spec['nominal_spacing_m'],quality=spec['source']['status'],water_geometry='not_generated_by_this_stage')
    except (Unavailable,OSError,RuntimeError) as error:
        # Never leave an old date's stage attached after a failed new request.
        scene.pop('wetland_hydrology',None);scene.pop('wetland_water',None)
        status=dict(status='unavailable',reason=str(error),fallback='Existing mapped water retained; no wetland level inferred')
    finally:cache.close()
    scene['wetland_hydrology_status']=status
    temporary=path.with_suffix('.stage.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));replace_with_retry(temporary,path)
    return status

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--utc',required=True);p.add_argument('--radius',type=float,required=True)
    p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--offline',action='store_true');a=p.parse_args()
    print(json.dumps(prepare(a.scene,a.utc,a.radius,a.cache_gib,a.offline)),flush=True)
