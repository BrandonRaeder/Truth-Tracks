"""Replace only a prepared context collar, retaining geometry and the core scene."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def replace_collar(scene,source):
    original=scene['surroundings']['features'];path=ROOT/original['file']
    if digest(path)!=original['sha256']:raise ValueError('Original context feature hash mismatch')
    image=ROOT/source['file'];meta=source['metadata']
    if digest(image)!=meta['sha256']:raise ValueError('Replacement imagery hash mismatch')
    if source['extent_m']!=original['collar_imagery_extent_m']:raise ValueError('Replacement collar extent differs')
    from prepare_scene import local_point
    e=meta['response']['extent'];lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    sw=local_point(e['ymin'],e['xmin'],lat,lon);ne=local_point(e['ymax'],e['xmax'],lat,lon)
    expected=dict(zip(('west_m','south_m','east_m','north_m'),[*sw[:2],*ne[:2]]))
    if any(not math.isfinite(v) or abs(v-source['extent_m'][k])>1e-4 for k,v in expected.items()):raise ValueError('Source geographic extent does not match the collar')
    dimensions=[meta['response']['width'],meta['response']['height']]
    if any(not isinstance(v,int) or not 2<=v<=4096 for v in dimensions):raise ValueError('Source metadata display grid mismatch')
    from PIL import Image
    with Image.open(image) as im:
        if list(im.size)!=dimensions:raise ValueError('Replacement collar differs from its declared display grid')
    if image.stat().st_size>48*1024**2 or not image.resolve().is_relative_to((ROOT/'data/surroundings').resolve()):raise ValueError('Invalid context image path/size')
    data=json.loads(path.read_text());old_imagery=data['source']['imagery']
    data['source']['imagery']=meta
    data['source']['imagery_update']={'previous_sha256':old_imagery['sha256'],'generator':'tools/prepare_context_imagery.py','generator_sha256':digest(__file__),
                                    'scope':'Imagery-only update; geometry and its original generation provenance retained'}
    payload=json.dumps(data,separators=(',',':')).encode();sha=hashlib.sha256(payload).hexdigest()
    output=ROOT/'data/context_features'/(sha[:20]+'.json');output.write_bytes(payload)
    scene['surroundings']['features']={**original,'file':output.relative_to(ROOT).as_posix(),'sha256':sha,'bytes':len(payload),
        'collar_imagery_file':image.relative_to(ROOT).as_posix(),'collar_imagery_sha256':meta['sha256']}
    return scene


def acquire_collar(scene,cache_gib=2):
    from context_imagery import download
    from download_cache import DownloadCache
    feature=scene['surroundings']['features'];path=ROOT/feature['file']
    if digest(path)!=feature['sha256']:raise ValueError('Original context feature hash mismatch')
    old=json.loads(path.read_text())['source']['imagery']['response']['extent']
    bbox=[old[k] for k in ('xmin','ymin','xmax','ymax')]
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        image,meta=download(scene,bbox,4096,cache)
        folder=ROOT/'data/surroundings'/('aligned_'+meta['sha256'][:16]);folder.mkdir(parents=True,exist_ok=True)
        target=folder/('imagery.png' if meta.get('format')=='PNG' else 'imagery.jpg');target.write_bytes(image.read_bytes())
        (folder/'provenance.json').write_text(json.dumps(meta,indent=2))
    finally:cache.close()
    return {'file':target.relative_to(ROOT).as_posix(),'metadata':meta,'extent_m':feature['collar_imagery_extent_m']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=json.loads(a.scene.read_text());source=json.loads(a.source.read_text()) if a.source else acquire_collar(scene)
    scene=replace_collar(scene,source)
    a.output.write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({'output':str(a.output),'collar':scene['surroundings']['features']['collar_imagery_file']}))
