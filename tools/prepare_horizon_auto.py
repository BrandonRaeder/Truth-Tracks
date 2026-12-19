"""Optional location-panel horizon stage with transactional fallback."""
import argparse
import json
from pathlib import Path
from global_rasters import DATUM
from prepare_horizon import prepare
from prepare_location import replace_with_retry

def upgrade(path,radius_km=0,cache_gib=2,required=False):
    path=Path(path);original=path.read_bytes();scene=json.loads(original);status=None
    if radius_km==0:
        scene.pop('distant_horizon',None);status={'status':'disabled','message':'Extended skyline is off.'}
    elif not scene.get('surroundings'):
        status={'status':'retained','message':'Extended skyline needs nearby scenery enabled.'}
    elif scene['origin'].get('vertical_datum')!=DATUM:
        status={'status':'retained','message':'Extended skyline is not yet available for this location; nearby scenery retained.','reason':'vertical_alignment_pending'}
    else:
        try:
            from horizon_elevation import acquire
            evidence,_=acquire(path,radius_km*1000,250,cache_gib)
            scene=prepare(path,path,evidence,cache_gib)
            status={'status':'ready','message':f'Extended skyline prepared to {radius_km:g} km.'}
        except (OSError,ValueError,RuntimeError) as error:
            if required:
                temporary=path.with_suffix('.horizon-restore.tmp');temporary.write_bytes(original);replace_with_retry(temporary,path)
                raise
            status={'status':'retained','message':'Extended skyline could not be prepared; nearby scenery retained.','reason':type(error).__name__,'detail':str(error)}
    if required and status['status'] not in ('ready','disabled'):raise ValueError(status['message'])
    scene['distant_horizon_status']=status
    temporary=path.with_suffix('.horizon-status.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));replace_with_retry(temporary,path)
    print(json.dumps(status),flush=True);return scene

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--radius-km',type=float,default=0);parser.add_argument('--cache-gib',type=float,default=2);parser.add_argument('--require',action='store_true');args=parser.parse_args()
    if args.radius_km!=0 and not 20<=args.radius_km<=150:parser.error('Skyline radius must be zero or 20-150 km')
    upgrade(args.scene,args.radius_km,args.cache_gib,args.require)
