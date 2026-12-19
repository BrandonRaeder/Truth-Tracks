"""Record source-catalog evidence for a location without downloading full rasters."""
import argparse
import datetime
import json
import math
from pathlib import Path
import urllib.parse
from download_cache import DownloadCache
from prepare_rasters import SERVICES, ROOT


def inspect(lat, lon, radius, cache_gib=2):
    cache = DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    dy = radius/111000
    dx = dy/math.cos(math.radians(lat))
    envelope = ','.join(map(str, (lon-dx, lat-dy, lon+dx, lat+dy)))
    result = {'latitude': lat, 'longitude': lon, 'radius_m': radius, 'inspected_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'providers': {}}
    for kind, endpoint in SERVICES.items():
        path, meta = cache.fetch(endpoint+'?f=json')
        service = json.loads(path.read_bytes())
        fields = [f['name'] for f in service.get('fields', []) if f['type'] != 'esriFieldTypeGeometry']
        params = {'f':'json', 'geometry':envelope, 'geometryType':'esriGeometryEnvelope', 'inSR':4326, 'spatialRel':'esriSpatialRelIntersects', 'where':'Category=1' if 'Category' in fields else '1=1', 'outFields':','.join(fields), 'returnGeometry':'false', 'resultRecordCount':1000}
        url = endpoint+'/query?'+urllib.parse.urlencode(params)
        path, query_meta = cache.fetch(url)
        query = json.loads(path.read_bytes())
        if 'error' in query:
            raise RuntimeError(query['error'])
        result['providers'][kind] = {'service':endpoint, 'service_description':service.get('description'), 'catalog_query':url, 'catalog_sha256':query_meta['sha256'], 'exceeded_transfer_limit':query.get('exceededTransferLimit',False), 'items':[f['attributes'] for f in query.get('features',[])], 'note':'Service pixel size is not proof of native acquisition resolution; select and preserve item metadata.'}
        result['providers'][kind]['max_mosaic_image_count']=service.get('maxMosaicImageCount')
    endpoint='https://planetarycomputer.microsoft.com/api/stac/v1'
    collection_path,_=cache.fetch(endpoint+'/collections/naip')
    collection=json.loads(collection_path.read_bytes())
    query_url=endpoint+'/search?'+urllib.parse.urlencode({'collections':'naip','bbox':envelope,'limit':100})
    path,metadata=cache.fetch(query_url)
    query=json.loads(path.read_bytes())
    result['providers']['planetary_naip']={'service':endpoint,'catalog_query':query_url,'catalog_sha256':metadata['sha256'],'license':collection.get('license'),'license_links':[x for x in collection.get('links',[]) if x.get('rel')=='license'],'exceeded_transfer_limit':any(x.get('rel')=='next' for x in query.get('links',[])),'items':[{'id':f['id'],'properties':f['properties'],'bbox':f['bbox'],'assets':f['assets']} for f in query.get('features',[])]}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--latitude',type=float,required=True)
    parser.add_argument('--longitude',type=float,required=True)
    parser.add_argument('--radius',type=float,default=500)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache-gib',type=float,default=2)
    args=parser.parse_args()
    result=inspect(args.latitude,args.longitude,args.radius,args.cache_gib)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:{'items':len(v['items']),'truncated':v['exceeded_transfer_limit']} for k,v in result['providers'].items()}))


if __name__=='__main__':main()
