"""Original MIT. Hash-bound optional physical-mask exclusion footprints."""
import hashlib,json,math,os
from pathlib import Path
from shapely.geometry import Polygon
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())

def ground_polygons(scene):
    spec=scene.get('pedestrian_ground_exclusions')
    if spec is None:return []
    if spec.get('schema_version')!=1 or spec.get('terrain_mode') not in ('runtime','native'):raise ValueError('Unsupported pedestrian mask exclusion')
    p=Path(os.path.abspath(spec['file'] if Path(spec['file']).is_absolute() else ROOT/spec['file']))
    if not p.is_relative_to(ROOT) or p.stat().st_size>4*1024**2:raise ValueError('Pedestrian exclusion path/size')
    data=p.read_bytes()
    if hashlib.sha256(data).hexdigest()!=spec['sha256']:raise ValueError('Pedestrian exclusion hash mismatch')
    value=json.loads(data)
    if value['schema_version']!=1 or value['origin']!=scene['origin'] or len(value['regions'])>5000:raise ValueError('Pedestrian exclusion origin/regions')
    margin=value['vegetation_margin_m']
    if not isinstance(margin,(int,float)) or not math.isfinite(margin) or not .55<=margin<=4:raise ValueError('Pedestrian exclusion vegetation margin')
    result=[]
    for r in value['regions']:
        p=Polygon(r['exterior'],r['holes'])
        if not p.is_valid or p.is_empty:raise ValueError('Invalid pedestrian exclusion polygon')
        result.append(p.buffer(margin))
    return result
