"""Read only a scene window from public NAIP cloud-optimized GeoTIFF imagery.

Uses the smallest documented GSD, then newest acquisition, among catalog items
covering the tile. Signed public access URLs are transient and never persisted.
Overlapping items are composited in resolution/date order, preserving nodata.
"""
import argparse
import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from download_cache import DownloadCache
from prepare_scene import local_point
from prepare_rasters import ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scene',type=Path)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--cache-gib',type=float,default=2)
    args=parser.parse_args()
    scene=json.loads(args.scene.read_text())
    catalog=json.loads(args.catalog.read_text())
    if abs(catalog['latitude']-scene['origin']['latitude'])>1e-6 or abs(catalog['longitude']-scene['origin']['longitude'])>1e-6:
        parser.error('Catalog does not describe this scene origin')
    provider=catalog['providers']['planetary_naip']
    if provider.get('exceeded_transfer_limit'):
        parser.error('Catalog is truncated; cannot claim finest available imagery without pagination')
    from naip_licence_v1 import public_domain
    if not public_domain(provider.get('license_links',[]),provider.get('license'))[0]:
        parser.error('NAIP public-domain source evidence is missing')
    extent=scene['terrain']['dem_source']['response']['extent']
    bbox=[extent['xmin'],extent['ymin'],extent['xmax'],extent['ymax']]
    candidates=[i for i in provider['items'] if i['bbox'][0]<bbox[2] and i['bbox'][1]<bbox[3] and i['bbox'][2]>bbox[0] and i['bbox'][3]>bbox[1] and i['properties'].get('gsd',0)>0]
    if not candidates:
        parser.error('No documented imagery covers this tile')
    candidates.sort(key=lambda i:i['properties']['datetime'],reverse=True)
    candidates.sort(key=lambda i:i['properties']['gsd'])
    item=candidates[0]
    gsd=item['properties']['gsd']
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude']
    sw=local_point(bbox[1],bbox[0],lat,lon);ne=local_point(bbox[3],bbox[2],lat,lon)
    width=math.ceil((ne[0]-sw[0])/gsd);height=math.ceil((ne[1]-sw[1])/gsd)
    if max(width,height)>8192:
        parser.error('Split the scene into smaller tiles to preserve native detail within the memory budget')
    if any(not i['assets']['image']['href'].startswith('https://naipeuwest.blob.core.windows.net/naip/') for i in candidates):
        parser.error('Unexpected NAIP asset host; review the provider adapter before reading it')
    request={'items':[i['id'] for i in candidates],'bbox':bbox,'size':[width,height],'resampling':'bilinear','bands':[1,2,3],'mosaic_version':1}
    key='truthtracks://naip-crop/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    cache=DownloadCache(ROOT/'data/cache/http',int(args.cache_gib*1024**3))
    hit=cache.get(key)
    if hit:
        file,metadata=hit
        payload=file.read_bytes()
    else:
        pixels=np.zeros((3,height,width),dtype=np.uint8)
        covered=np.zeros((height,width),dtype=bool)
        sources=[]
        try:
            # /vsicurl/ performs range reads of relevant COG blocks; no complete
            # source tile or state archive is written to disk.
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_TIMEOUT='60',CPL_VSIL_CURL_CACHE_SIZE=32*1024**2):
                for candidate in candidates:
                    if covered.all():break
                    url=candidate['assets']['image']['href']
                    sign_url='https://planetarycomputer.microsoft.com/api/sas/v1/sign?'+urllib.parse.urlencode({'href':url})
                    with urllib.request.urlopen(sign_url,timeout=30) as response:
                        signed=json.load(response)['href']
                    with rasterio.open(signed) as source:
                        native={'crs':str(source.crs),'pixel_size':list(source.res),'width':source.width,'height':source.height}
                        with WarpedVRT(source,crs='EPSG:4326',transform=from_bounds(*bbox,width,height),width=width,height=height,resampling=Resampling.bilinear,add_alpha=True) as view:
                            crop=view.read([1,2,3],masked=True)
                            # Warped alpha marks pixels outside each tile even if
                            # the source has no nodata value (black is valid RGB).
                            valid=(view.read(view.count)>0)&~np.any(np.ma.getmaskarray(crop),axis=0)
                            use=valid&~covered
                            if use.any():
                                pixels[:,use]=np.asarray(crop)[:,use];covered|=use
                                sources.append({'item_id':candidate['id'],'source_url':url,'acquisition_datetime':candidate['properties']['datetime'],'native_gsd_m':candidate['properties']['gsd'],'source_raster':native,'contributed_pixels':int(use.sum())})
                if not covered.all():
                    raise ValueError('Catalog imagery leaves uncovered pixels')
        except Exception as error:
            raise RuntimeError('COG window read failed ('+type(error).__name__+'); no scene update was published') from None
        image=Image.fromarray(np.moveaxis(np.asarray(pixels,dtype=np.uint8),0,2))
        buffer=io.BytesIO();image.save(buffer,format='PNG');payload=buffer.getvalue()
        metadata={'provider':'USDA NAIP via Microsoft Planetary Computer','sources':sources,'output_spacing_target_m':gsd,'selection':'finest documented GSD, then newest acquisition per valid pixel; mixed dates/resolutions remain possible','crop':request,'license':'Public domain','license_url':'https://www.fsa.usda.gov/help/policies-and-links/','license_evidence':provider['license_links'],'catalog_license_label':provider.get('license'),'attribution':'U. S. Department of Agriculture, Farm Service Agency','fetched_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        file,metadata=cache.put(key,payload,metadata)
    output=ROOT/'data/rasters'/(scene['name']+'_'+metadata['sha256'][:16]+'_imagery.png')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(payload)
    terrain=scene['terrain']
    terrain['imagery_file']=output.relative_to(ROOT).as_posix()
    terrain['imagery_source']=metadata
    terrain['imagery_extent_m']={'west_m':sw[0],'east_m':ne[0],'south_m':sw[1],'north_m':ne[1]}
    terrain['imagery_resolution_m']=[(ne[0]-sw[0])/width,(ne[1]-sw[1])/height]
    terrain['resolution_status']='Imagery sampled at documented native GSD; elevation spacing is recorded separately. Higher-resolution local open providers remain under evaluation.'
    temporary=args.scene.with_suffix('.tmp')
    temporary.write_text(json.dumps(scene,indent=2),encoding='utf-8')
    temporary.replace(args.scene)
    print(json.dumps({'scene':scene['name'],'source_items':[s['item_id'] for s in metadata['sources']],'output_spacing_target_m':gsd,'pixels':[width,height],'saved_bytes':len(payload)}))


if __name__=='__main__':main()
