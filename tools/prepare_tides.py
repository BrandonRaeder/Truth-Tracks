"""Fetch a bounded, datum-checked nearby-station tide prediction snapshot."""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import urllib.parse
from download_cache import DownloadCache

ROOT=Path(__file__).resolve().parents[1]
STATIONS='https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=tidepredictions&units=metric'

def distance_m(lat,lon,station):
    p,q=map(math.radians,[lat,station['lat']]);a=math.sin((q-p)/2)**2+math.cos(p)*math.cos(q)*math.sin(math.radians(station['lng']-lon)/2)**2
    return 6371008.8*2*math.asin(math.sqrt(min(1,a)))

def parse_utc(value):
    if not value.endswith('Z'):raise ValueError('Expected UTC ISO 8601 ending in Z')
    result=dt.datetime.fromisoformat(value.replace('Z','+00:00'))
    if not 1900<=result.year<=2100:raise ValueError('Year outside supported range')
    return result

def fetch(lat,lon,utc,cache_gib=2):
    if not all(math.isfinite(x) for x in [lat,lon,cache_gib]) or abs(lat)>85 or abs(lon)>180 or cache_gib<=0:raise ValueError('Invalid coordinates/cache budget')
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    path,inventory=cache.fetch(STATIONS);stations=json.loads(path.read_bytes())['stations']
    nearest=sorted([(distance_m(lat,lon,s),s) for s in stations if s.get('type')=='R'],key=lambda item:item[0])
    result={'schema_version':1,'status':'unavailable','datum':'NAVD88','units':'m','time_zone':'UTC','query_latitude':lat,'query_longitude':lon,
            'maximum_station_distance_m':25000,'station_catalog_sha256':inventory['sha256'],
            'limitations':'Nearby harmonic reference-station proxy, not a local hydrodynamic model or observed water level. No storm surge, wave setup, river discharge or sea-level trend adjustment. Shoreline remains constrained by mapped water geometry.'}
    rejected=[]
    for distance,station in nearest[:8]:
        if distance>25000:break
        sid=station['id']
        if not sid.isdigit() or len(sid)!=7:continue
        datum_url=f'https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/{sid}/datums.json?units=metric'
        datum_path,datum_meta=cache.fetch(datum_url);datums=json.loads(datum_path.read_bytes())
        if datums.get('units')!='meters' or datums.get('OrthometricDatum')!='NAVD88' or not any(d['name']=='NAVD88' for d in datums.get('datums',[])):
            rejected.append({'id':sid,'reason':'No explicit NAVD88 datum'});continue
        start=(utc-dt.timedelta(days=1)).date();end=(utc+dt.timedelta(days=2)).date()
        parameters={'product':'predictions','application':'TruthTracks','begin_date':start.strftime('%Y%m%d'),'end_date':end.strftime('%Y%m%d'),
                    'datum':'NAVD','station':sid,'time_zone':'gmt','units':'metric','interval':'6','format':'json'}
        url='https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?'+urllib.parse.urlencode(parameters)
        response_path,response_meta=cache.fetch(url);response=json.loads(response_path.read_bytes())
        if 'error' in response:
            rejected.append({'id':sid,'reason':response['error']});continue
        samples=[]
        for row in response.get('predictions',[]):
            timestamp=dt.datetime.strptime(row['t'],'%Y-%m-%d %H:%M').replace(tzinfo=dt.timezone.utc).timestamp();height=float(row['v'])
            if not math.isfinite(height) or abs(height)>20 or (samples and timestamp-samples[-1][0]!=360):raise ValueError('Malformed tide prediction samples')
            samples.append([int(timestamp),height])
        if len(samples)<2 or samples[0][0]>utc.timestamp() or samples[-1][0]<utc.timestamp()+3600:raise ValueError('Prediction response does not cover the requested scene and maximum run duration')
        result.update(status='ready',station={'id':sid,'name':station['name'],'latitude':station['lat'],'longitude':station['lng'],'distance_m':distance},
                      samples=samples,interval_s=360,interpolation='linear; no extrapolation',datum_metadata=datums,
                      source={'prediction_url':url,'prediction_sha256':response_meta['sha256'],'fetched_unix_s':response_meta.get('fetched_unix_s'),
                              'datum_url':datum_url,'datum_sha256':datum_meta['sha256'],'station_catalog_url':STATIONS,
                              'provider':'NOAA CO-OPS','license':'US government public-domain data; attribution retained'},rejected_stations=rejected)
        return result
    result.update(reason='No supported NAVD88 harmonic reference station within 25 km',rejected_stations=rejected)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path);p.add_argument('--latitude',type=float);p.add_argument('--longitude',type=float)
    p.add_argument('--utc',required=True);p.add_argument('--output',type=Path);p.add_argument('--cache-gib',type=float,default=2);a=p.parse_args()
    scene=json.loads(a.scene.read_text()) if a.scene else None
    if scene is not None:
        if scene.get('coast',{}).get('status')!='resolved':print('No resolved coast; no tide snapshot.');raise SystemExit(0)
        lat,lon=scene['origin']['latitude'],scene['origin']['longitude']
    else:
        if a.latitude is None or a.longitude is None or a.output is None:p.error('Use --scene or --latitude/--longitude/--output')
        lat,lon=a.latitude,a.longitude
    utc=parse_utc(a.utc)
    if scene is not None and 'NAVD88' not in scene['terrain'].get('vertical_datum','').upper().replace(' ',''):
        # Lower-quality/foreign-datum scenes must remain usable, but cannot
        # silently combine their terrain heights with NAVD88 predictions.
        scene.pop('coastal_tides',None)
        tides={'status':'unsupported_vertical_datum','reason':'NOAA tide adapter requires NAVD88 terrain; no vertical transformation is inferred'}
        scene['tide_source_status']=tides
    else:
        tides=fetch(lat,lon,utc,a.cache_gib)
        if scene is not None:scene['coastal_tides']=tides;scene.pop('tide_source_status',None)
    output=a.output or a.scene;temporary=output.with_suffix('.tides.tmp');temporary.write_text(json.dumps(scene if scene is not None else tides,separators=(',',':')));os.replace(temporary,output)
    print(json.dumps({k:v for k,v in tides.items() if k not in ['samples','datum_metadata']},indent=2))
