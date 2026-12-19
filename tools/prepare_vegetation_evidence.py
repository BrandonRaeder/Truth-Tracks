"""Fetch matching red/NIR COG windows without replacing the published RGB mosaic.

NAIP pixel values are not calibrated surface reflectance. The resulting ratio
is a vegetation proxy, not measured species, grass cover or physical NDVI.
"""
import argparse
import datetime
import hashlib
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import ColorInterp,Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from download_cache import DownloadCache

ROOT=Path(__file__).resolve().parents[1]

class EvidenceMismatch(ValueError):
    """Safe local validation diagnostic; contains no signed access URL."""

def ratio(red,nir):
    red=np.asarray(red,dtype=np.float32);nir=np.asarray(nir,dtype=np.float32)
    denominator=red+nir
    return np.divide(nir-red,denominator,out=np.zeros_like(denominator),where=denominator>0)

def publish(scene,path,status):
    scene['vegetation_evidence']=status
    staging=path.with_suffix('.evidence.tmp');staging.write_text(json.dumps(scene,separators=(',',':')));staging.replace(path)

def prepare(path,cache_gib=2):
    scene=json.loads(path.read_text());terrain=scene['terrain'];rgb_source=terrain['imagery_source']
    if rgb_source.get('provider')!='USDA NAIP via Microsoft Planetary Computer':
        status={'status':'unsupported_provider','reason':'Red/NIR adapter requires the matching NAIP mosaic'}
        publish(scene,path,status);return status
    rgb_file=ROOT/terrain['imagery_file'];rgb_bytes=rgb_file.read_bytes()
    if hashlib.sha256(rgb_bytes).hexdigest()!=rgb_source['sha256']:raise ValueError('RGB mosaic hash mismatch')
    rgb=np.asarray(Image.open(io.BytesIO(rgb_bytes)))[:,:,:3]
    height,width=rgb.shape[:2];crop=rgb_source['crop'];sources=rgb_source.get('sources')
    if sources is None:
        sources=[{key:rgb_source[key] for key in ('item_id','source_url','acquisition_datetime','native_gsd_m','source_raster')}]
        sources[0]['contributed_pixels']=width*height
    if crop['size']!=[width,height] or crop['bands']!=[1,2,3]:raise ValueError('Unexpected RGB mosaic layout')
    if not all(s['source_url'].startswith('https://naipeuwest.blob.core.windows.net/naip/') for s in sources):raise ValueError('Unexpected NAIP source host')
    request={'rgb_sha256':rgb_source['sha256'],'sources':[s['item_id'] for s in sources],
             'bbox':crop['bbox'],'size':[width,height],'bands':[1,4],'resampling':'bilinear','version':1}
    key='truthtracks://naip-vegetation/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3));hit=cache.get(key)
    if hit:
        file,metadata=hit;payload=file.read_bytes()
    else:
        red=np.zeros((height,width),dtype=np.uint8);nir=np.zeros_like(red);covered=np.zeros_like(red,dtype=bool)
        evidence=[]
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_TIMEOUT='60',CPL_VSIL_CURL_CACHE_SIZE=32*1024**2):
                for item in sources:
                    url=item['source_url']
                    sign='https://planetarycomputer.microsoft.com/api/sas/v1/sign?'+urllib.parse.urlencode({'href':url})
                    with urllib.request.urlopen(sign,timeout=30) as response:signed=json.load(response)['href']
                    with rasterio.open(signed) as source:
                        if source.count<4 or source.colorinterp[3]==ColorInterp.alpha:
                            # No alternative date/source is silently substituted.
                            status={'status':'missing_nir','source_item':item['item_id'],'rgb_sha256':rgb_source['sha256']}
                            publish(scene,path,status);return status
                        if source.dtypes[0]!='uint8' or source.dtypes[3]!='uint8':raise EvidenceMismatch('Unexpected NAIP band storage')
                        with WarpedVRT(source,crs='EPSG:4326',transform=from_bounds(*crop['bbox'],width,height),width=width,height=height,resampling=Resampling.bilinear,add_alpha=True) as view:
                            bands=view.read([1,2,3,4],masked=True)
                            valid=(view.read(view.count)>0)&~np.any(np.ma.getmaskarray(bands),axis=0)
                            use=valid&~covered
                            if int(use.sum())!=item['contributed_pixels']:raise EvidenceMismatch('NIR source ownership differs from the published RGB mosaic')
                            values=np.asarray(bands)
                            if not np.array_equal(np.moveaxis(values[:3],0,2)[use],rgb[use]):raise EvidenceMismatch('Matching source RGB changed; rebuild imagery deliberately')
                            red[use]=values[0,use];nir[use]=values[3,use];covered|=use
                            evidence.append({**item,'band_count':source.count,'band_order':['red','green','blue','near_infrared'],'validated_rgb_pixels':int(use.sum())})
            if not covered.all():raise EvidenceMismatch('Red/NIR coverage incomplete')
        except EvidenceMismatch:
            raise
        except Exception as error:
            # Signed URLs may occur in GDAL exception strings; never publish them.
            raise RuntimeError('Matching red/NIR window read failed ('+type(error).__name__+'); scene unchanged') from None
        buffer=io.BytesIO();np.savez_compressed(buffer,red=red,nir=nir,valid=covered);payload=buffer.getvalue()
        metadata={'provider':rgb_source['provider'],'rgb_sha256':rgb_source['sha256'],'sources':evidence,
                  'request':request,'license':rgb_source['license'],'license_url':rgb_source['license_url'],
                  'fetched_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'limitations':['NAIP digital numbers are not calibrated surface reflectance','No grass/tree/species/season or canopy-height inference from this ratio alone']}
        file,metadata=cache.put(key,payload,metadata)
    output=ROOT/'data/rasters'/('vegetation_evidence_'+metadata['sha256'][:16]+'.npz');output.write_bytes(payload)
    evidence={'status':'ready','file':output.relative_to(ROOT).as_posix(),'sha256':metadata['sha256'],
                                  'width':width,'height':height,'extent_m':terrain['imagery_extent_m'],
                                  'source':metadata,'formula':'(NIR_DN - red_DN) / (NIR_DN + red_DN); zero denominator is invalid'}
    publish(scene,path,evidence)
    return {'status':'ready','scene':scene['name'],'pixels':width*height,'bytes':len(payload),'rgb_verified_unchanged':True}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--cache-gib',type=float,default=2);args=parser.parse_args()
    print(json.dumps(prepare(args.scene,args.cache_gib),indent=2))
