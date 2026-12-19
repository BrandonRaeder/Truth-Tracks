"""Optional source-backed wetland classification for the GPS pipeline."""
import argparse
import json
from pathlib import Path
from download_cache import DownloadCache
from wetlands import ROOT,acquire,plausible,Unavailable

def prepare(path,radius,cache_gib=2):
    path=Path(path);scene=json.loads(path.read_bytes());origin=scene['origin']
    if not plausible(origin['latitude'],origin['longitude']):return dict(status='outside_nwi_discovery_envelope')
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        spec=acquire(scene,radius,cache)
        scene['wetland_evidence']=spec;status=dict(status='ready',polygons=spec['polygons'],mapping_projects=spec['mapping_projects'],current_water_state='unknown')
    except (Unavailable,OSError,RuntimeError) as error:
        status=dict(status='retained_existing' if scene.get('wetland_evidence') else 'unavailable',reason=str(error),fallback='Existing independent land-cover/ecology data retained')
    finally:cache.close()
    scene['wetland_status']=status
    tmp=path.with_suffix('.wetland.tmp');tmp.write_text(json.dumps(scene,separators=(',',':')));tmp.replace(path)
    return status

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--radius',type=float,required=True)
    parser.add_argument('--cache-gib',type=float,default=2);a=parser.parse_args();print(json.dumps(prepare(a.scene,a.radius,a.cache_gib)),flush=True)
