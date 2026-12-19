"""Bounded, attributed IGN PNOA aerial RGB windows, with explicit coverage.

Use annual orthophoto layers, never the current service's satellite/world
background. Full opaque alpha is required before publishing a replacement.
Mosaic point queries document dates/GSD but are not exhaustive tile metadata.
"""
import hashlib
import io
import json
import math
import datetime as dt
from pathlib import Path
import re
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image
from global_rasters import validate_bbox
from prepare_scene import local_point

ROOT=Path(__file__).resolve().parents[1]
CURRENT='https://www.ign.es/wms-inspire/pnoa-ma'
ANNUAL='https://www.ign.es/wms/pnoa-historico'
POLICY='https://www.ign.es/web/ign/portal/politica-datos'
MAX_REQUEST_BYTES=64*1024**2
MAX_IMAGE_BYTES=256*1024**2


class CoverageUnavailable(ValueError):
    pass


def request_url(endpoint,**params):
    return endpoint+'?'+urlencode(dict(SERVICE='WMS',VERSION='1.3.0',**params))


def plausible(bbox):
    validate_bbox(bbox)
    # Discovery envelope only. French/Portuguese/Moroccan land within this
    # rectangle does not qualify without complete annual-layer alpha coverage.
    return -19<=bbox[0]<bbox[2]<=5 and 27<=bbox[1]<bbox[3]<=44


def capabilities(endpoint,cache):
    url=request_url(endpoint,REQUEST='GetCapabilities')
    path,meta=cache.fetch(url,max_bytes=4*1024**2)
    tree=ET.fromstring(path.read_bytes())
    access=tree.findtext('.//{*}Service/{*}AccessConstraints','').strip()
    if access!='CC BY 4.0 scne.es':
        raise ValueError('PNOA service license declaration changed; source needs review')
    limit=int(tree.findtext('.//{*}Service/{*}MaxWidth','0'))
    height=int(tree.findtext('.//{*}Service/{*}MaxHeight','0'))
    if limit<256 or height<256:raise ValueError('Invalid PNOA service dimensions')
    layers={node.findtext('{*}Name'):node for node in tree.findall('.//{*}Layer') if node.find('{*}Name') is not None}
    return layers,min(limit,height,4096),dict(url=url,sha256=meta['sha256'],bytes=meta['bytes'],access_constraints=access)


def sample_metadata(bbox,cache):
    """Stratified point evidence; missing points cannot authorize imagery."""
    records=[]
    for y in (0,50,100):
        for x in (0,50,100):
            url=request_url(CURRENT,REQUEST='GetFeatureInfo',LAYERS='OI.MosaicElement',QUERY_LAYERS='OI.MosaicElement',
                STYLES='',CRS='CRS:84',BBOX=','.join(map(str,bbox)),WIDTH=101,HEIGHT=101,I=x,J=y,
                FORMAT='image/png',INFO_FORMAT='application/json',FEATURE_COUNT=20)
            path,meta=cache.fetch(url,max_bytes=128*1024)
            content=json.loads(path.read_bytes())
            features=content.get('features',[])
            if content.get('type')!='FeatureCollection' or not 0<len(features)<20:
                raise CoverageUnavailable('PNOA mosaic point has no unambiguous bounded metadata')
            observations=[]
            for feature in features:
                props=feature['properties'];date=props.get('Fecha','');gsd=float(props.get('Resolucion',0))
                if not re.fullmatch(r'20\d\d-\d\d(?:-\d\d)?',date) or not .05<=gsd<=1:
                    raise CoverageUnavailable('PNOA point has no supported aerial acquisition date/GSD')
                try:dt.date.fromisoformat(date if len(date)==10 else date+'-01')
                except ValueError as error:raise CoverageUnavailable('Invalid PNOA acquisition date') from error
                observations.append(dict(acquisition_date=date,native_gsd_m=gsd))
            records.append(dict(pixel=[x,y],grid=[101,101],request=url,sha256=meta['sha256'],observations=observations))
    return records


def output_grid(bbox,gsd,max_size):
    if not isinstance(max_size,int) or not 256<=max_size<=8192:
        raise ValueError('PNOA output dimension cap must be 256–8192')
    lat=(bbox[1]+bbox[3])/2;lon=(bbox[0]+bbox[2])/2
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    metres=[ne[i]-sw[i] for i in (0,1)]
    if max(metres)>50000:raise ValueError('PNOA display window exceeds 50 km acquisition bound')
    native=[max(2,math.floor(v/gsd)) for v in metres]
    scale=max(1,max(native)/max_size)
    size=[max(2,math.floor(v/scale)) for v in native]
    return size,[metres[i]/size[i] for i in (0,1)],scale>1


def tiles(bbox,size,limit):
    west,south,east,north=bbox;width,height=size
    for row in range(0,height,limit):
        for col in range(0,width,limit):
            right=min(width,col+limit);bottom=min(height,row+limit)
            bounds=[west+col/width*(east-west),north-bottom/height*(north-south),
                    west+right/width*(east-west),north-row/height*(north-south)]
            yield [col,row,right,bottom],bounds


def download(bbox,max_size,cache,preferred_year=None):
    if not plausible(bbox):raise CoverageUnavailable('Outside PNOA discovery envelope')
    if not isinstance(max_size,int) or not 256<=max_size<=8192:raise ValueError('PNOA output dimension cap must be 256–8192')
    current,_,current_evidence=capabilities(CURRENT,cache)
    annual,limit,annual_evidence=capabilities(ANNUAL,cache)
    if 'OI.MosaicElement' not in current:raise ValueError('PNOA mosaic metadata layer unavailable')
    points=sample_metadata(bbox,cache)
    observations=[obs for p in points for obs in p['observations']]
    years=sorted({int(obs['acquisition_date'][:4]) for obs in observations},reverse=True)
    if preferred_year in years:years.remove(preferred_year);years.insert(0,preferred_year)
    if len(years)>4:raise CoverageUnavailable('PNOA crop crosses too many acquisition years')
    if any('PNOA'+str(year) not in annual for year in years):
        raise CoverageUnavailable('Current acquisition has no screened annual orthophoto layer')
    gsd=min(obs['native_gsd_m'] for obs in observations)
    size,spacing,capped=output_grid(bbox,gsd,max_size)
    config=dict(schema_version=1,bbox=list(bbox),size=size,years=years,gsd=gsd,
                evidence=[current_evidence['sha256'],annual_evidence['sha256']]+[p['sha256'] for p in points])
    key='truthtracks://pnoa-annual-rgb/'+hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    hit=cache.get(key)
    if hit:return hit
    width,height=size
    pixels=np.zeros((height,width,3),dtype=np.uint8);covered=np.zeros((height,width),dtype=bool)
    sources=[];transfer=0
    for year in years:
        layer='PNOA'+str(year)
        for rect,bounds in tiles(bbox,size,limit):
            col,row,right,bottom=rect
            if covered[row:bottom,col:right].all():continue
            print(json.dumps({'stage':'PNOA aerial window','layer':layer,'output_rectangle':rect,'response_bytes_so_far':transfer}),flush=True)
            url=request_url(ANNUAL,REQUEST='GetMap',LAYERS=layer,STYLES='',CRS='CRS:84',
                BBOX=','.join(map(str,bounds)),WIDTH=right-col,HEIGHT=bottom-row,FORMAT='image/png',TRANSPARENT='TRUE')
            remaining=MAX_IMAGE_BYTES-transfer
            if remaining<=0:raise ValueError('PNOA windows exceed total response-byte budget')
            path,meta=cache.fetch(url,max_bytes=min(MAX_REQUEST_BYTES,remaining))
            payload=path.read_bytes()
            if len(payload)>min(MAX_REQUEST_BYTES,remaining):raise ValueError('PNOA cached response exceeds request-byte budget')
            transfer+=len(payload)
            # Cached responses also count toward the bounded acquisition product.
            if transfer>MAX_IMAGE_BYTES:raise ValueError('PNOA windows exceed total response-byte budget')
            with Image.open(io.BytesIO(payload)) as image:
                if image.format!='PNG' or image.size!=(right-col,bottom-row) or image.mode!='RGBA':
                    raise ValueError('PNOA map must be exact-size PNG with explicit source alpha')
                rgba=np.asarray(image)
                use=(rgba[:,:,3]==255)&~covered[row:bottom,col:right]
                pixels[row:bottom,col:right][use]=rgba[:,:,:3][use]
                covered[row:bottom,col:right]|=use
            sources.append(dict(id=layer,acquisition_year=year,request=url,sha256=meta['sha256'],bytes=len(payload),
                                output_rectangle=rect,contributed_pixels=int(use.sum())))
        if covered.all():break
    if not covered.all():
        raise CoverageUnavailable(f'Annual PNOA layers leave {int((~covered).sum())} unsupported pixels; retaining baseline')
    buffer=io.BytesIO();Image.fromarray(pixels).save(buffer,format='PNG')
    metadata=dict(provider='IGN PNOA annual aerial orthophotos',license='CC BY 4.0',license_url=POLICY,
        attribution='© Instituto Geográfico Nacional / PNOA',format='PNG',sources=sources,
        capabilities=[current_evidence,annual_evidence],mosaic_point_evidence=points,
        sampled_native_gsd_range_m=[gsd,max(obs['native_gsd_m'] for obs in observations)],
        native_resolution_m=gsd,output_spacing_m=spacing,runtime_resolution_capped=capped,maximum_dimension=max_size,
        acquisition_year=max(s['acquisition_year'] for s in sources if s['contributed_pixels']),coverage=dict(required_pixels=width*height,opaque_pixels=int(covered.sum()),
            verification='Every output pixel opaque in named annual PNOA layers; satellite/world background excluded.'),
        response=dict(extent=dict(zip(('xmin','ymin','xmax','ymax'),bbox)),width=width,height=height),
        crop=config,response_bytes=transfer,
        limitations=['Orthorectified display RGB, not calibrated albedo; baked lighting and shadows remain.',
            'Native GSD/date evidence is sampled at nine mosaic points, not a complete tile-footprint inventory. Unseen acquisition boundaries may differ.',
            'Output spacing and runtime texture cap differ from acquisition resolution. No native-resolution streaming beyond the bounded crop.',
            'Current mosaic point metadata may change independently of annual layers; per-pixel alpha proves annual coverage, not exact flight month everywhere.',
            'Imagery does not add measured geometry or modify terrain height/datum.'])
    return cache.put(key,buffer.getvalue(),metadata)
