"""Inspect bounded NOAA CoNED/USACE catalog records before raster acquisition."""
import argparse
import json
import urllib.error
import urllib.parse
from pathlib import Path
from download_cache import DownloadCache

ROOT=Path(__file__).resolve().parents[1]
PROVIDERS=[
    {'id':'noaa_coned_puget_9112','root':'https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/Puget_Sound_CoNED_DEM_2020_9112/',
     'metadata':'https://www.fisheries.noaa.gov/inport/item/59971','collection':'stac/noaa_item_collection_m9112.json','bbox':[-123.207,46.7803,-121.9794,49.0518]},
    {'id':'noaa_usace_puget_5119','root':'https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/Washington_PugetSound_DEM_2014_5119/',
     'metadata':'https://www.fisheries.noaa.gov/inport/item/49470','collection':None,'bbox':[-122.765533,47.037795,-122.20445,48.587715]}]

def inspect(scene,cache_gib=2):
    e=scene['terrain']['dem_source']['response']['extent'];bbox=[e['xmin'],e['ymin'],e['xmax'],e['ymax']]
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3));results=[]
    for provider in PROVIDERS:
        source=provider.copy()
        b=source['bbox']
        if not (b[0]<bbox[2] and b[1]<bbox[3] and b[2]>bbox[0] and b[3]>bbox[1]):
            results.append(dict(source,catalog_count=0,intersecting_items=[],status='outside_documented_extent'));continue
        try:
            features,url,meta=_features(source,cache)
        except urllib.error.HTTPError as e:   # a moved / withdrawn catalog must not abort the scene: record it, keep the others
            results.append(dict(source,catalog_count=0,intersecting_items=[],status=f'catalog_unavailable_http_{e.code}'));continue
        selected=[f for f in features if f['bbox'][0]<bbox[2] and f['bbox'][1]<bbox[3] and f['bbox'][2]>bbox[0] and f['bbox'][3]>bbox[1]]
        results.append(dict(source,catalog_url=url,catalog_sha256=meta['sha256'],catalog_count=len(features),intersecting_items=selected))
    return {'bbox':bbox,'providers':results,'scope':'Screened known NOAA Puget Sound topobathymetry catalogs; not an exhaustive worldwide or newer hydrographic survey inventory.'}

def _features(source,cache):
    if True:
        if not source['collection']:
            # The compact tile catalog also exposes its geographic footprint in
            # the item files; retain all records to prove no Alki tile was missed.
            url=source['root']+'stac/catalog.json';path,meta=cache.fetch(url)
            catalog=json.loads(path.read_bytes());features=[]
            for link in catalog['links']:
                if link['rel']=='item':
                    item_url=urllib.parse.urljoin(url,link['href']);item_path,_=cache.fetch(item_url)
                    features.append(json.loads(item_path.read_bytes()))
        else:
            url=source['root']+source['collection'];path,meta=cache.fetch(url)
            features=json.loads(path.read_bytes())['features']
    return features,url,meta

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=inspect(json.loads(a.scene.read_text()));a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps([{k:v for k,v in x.items() if k!='intersecting_items'}|{'selected':len(x['intersecting_items'])} for x in result['providers']],indent=2))
