"""Bounded dated USGS EDEN stages; model estimates, never present flood truth."""
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import re
import urllib.request
from urllib.parse import quote,urljoin
from xml.etree import ElementTree as ET
import zipfile
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.windows import Window,from_bounds
from bounded_cog import BoundedCOG,RangeFile
from download_cache import fetch_bytes
from prepare_scene import local_point
from prepare_tides import parse_utc

ROOT=Path(__file__).resolve().parents[1]
PAGE='https://sofia.usgs.gov/eden/models/real-time.php'
METADATA='https://sofia.usgs.gov/eden/models/eden_water_surfaces_v3.xml'
DOCUMENTATION='https://sofia.usgs.gov/eden/models/watersurfacemod.php'
CATALOG='https://sflthredds.er.usgs.gov/thredds/catalog/eden/surfaces/catalog.xml'
DAP='https://sflthredds.er.usgs.gov/thredds/dodsC/'
CRS=26917
DATUM='North American Vertical Datum of 1988 (NAVD 88); orthometric heights, not WGS84 ellipsoid heights'

class Unavailable(ValueError):pass

def digest(data):return hashlib.sha256(data).hexdigest()

def plausible(lat,lon):
    # Discovery envelope for the provider, not a scenery/generation branch.
    # Actual support is always checked against the raster's finite-cell mask.
    return 24.5<=lat<=27 and -82<=lon<=-79.5

def compatible(scene):
    return scene['origin'].get('vertical_datum')==DATUM and scene['terrain'].get('vertical_datum')==DATUM

def projection(origin):
    lat,lon=origin['latitude'],origin['longitude']
    east=local_point(lat,lon+1,lat,lon,digits=None)[0]
    north=local_point(lat+1,lon,lat,lon,digits=None)[1]
    return Transformer.from_crs(4326,CRS,always_xy=True),east,north

def project(points,origin):
    transform,east,north=projection(origin);points=np.asarray(points,dtype=float).reshape(-1,2)
    x,y=transform.transform(origin['longitude']+points[:,0]/east,origin['latitude']+points[:,1]/north)
    return np.column_stack((x,y))

class Requests:
    def __init__(self,cache,offline=False):
        self.cache=cache;self.offline=offline;self.used=0;self.refs=[]
    def get(self,url,limit=1024**2,fresh=False):
        limit=min(limit,4*1024**2-self.used)
        if limit<=0:raise Unavailable('EDEN metadata/query byte budget exceeded')
        if self.offline:
            hit=self.cache.get(url)
            if hit is None:raise Unavailable('EDEN offline snapshot is missing')
        elif fresh:
            payload,meta=fetch_bytes(url,limit);hit=self.cache.put(url,payload,meta)
        else:hit=self.cache.fetch(url,max_bytes=limit)
        payload=hit[0].read_bytes()
        if len(payload)>limit:raise Unavailable('EDEN cached response exceeds budget')
        self.used+=len(payload);sha=digest(payload);folder=ROOT/'data/hydrology/raw';folder.mkdir(parents=True,exist_ok=True)
        target=folder/(sha+'.bin');target.write_bytes(payload)
        fetched=hit[1].get('fetched_unix_s')
        self.refs.append(dict(request=url,file=target.relative_to(ROOT).as_posix(),sha256=sha,bytes=len(payload),
                             fetched_utc=dt.datetime.fromtimestamp(fetched,dt.timezone.utc).isoformat() if fetched is not None else None))
        return payload
    def head(self,url):
        key='truthtracks://eden-head/'+digest(url.encode());hit=self.cache.get(key)
        if self.offline:
            if hit is None:raise Unavailable('EDEN offline archive identity is missing')
            return json.loads(hit[0].read_bytes())
        request=urllib.request.Request(url,method='HEAD',headers={'User-Agent':'TruthTracks/0.1 bounded geospatial acquisition','Accept-Encoding':'identity'})
        with urllib.request.urlopen(request,timeout=30) as response:
            size=int(response.headers['Content-Length']);etag=response.headers['ETag']
            if not 0<size<8*1024**3 or not etag or etag.startswith('W/'):raise Unavailable('EDEN archive has no bounded strong identity')
            info=dict(url=url,bytes=size,etag=etag,last_modified=response.headers.get('Last-Modified'))
        self.cache.put(key,json.dumps(info).encode());return info

def constraints(requests):
    try:root=ET.fromstring(requests.get(METADATA))
    except ET.ParseError as error:raise Unavailable('Invalid EDEN metadata XML') from error
    values={name:[' '.join(n.itertext()).strip() for n in root.iter() if n.tag.split('}')[-1]==name] for name in ('accconst','useconst','altunits','altdatum','horizdn')}
    if values['accconst']!=['none'] or values['useconst']!=['none'] or values['altunits']!=['cm'] or not any('1988' in x for x in values['altdatum']) or values['horizdn']!=['North_American_Datum_1983']:
        raise Unavailable('EDEN source constraints/datum/units changed; review required')
    return dict(url=METADATA,attribution='USGS Everglades Depth Estimation Network (EDEN)',license='Official metadata: no access or use constraints',
                vertical_datum=DATUM,units='centimetres',horizontal_crs='NAD83 / UTM zone 17N (EPSG:26917)',documentation=DOCUMENTATION)

def fine_raster(requests,utc):
    page=requests.get(PAGE,limit=2*1024**2,fresh=True).decode('utf-8')
    quarter=(utc.month-1)//3+1;part=f'{utc.year}_q{quarter}_v3rt_50m_geotif.zip'
    hrefs=re.findall(r'href=["\']([^"\']+)["\']',page,re.I)
    urls=sorted({urljoin(PAGE,href) for href in hrefs if href.endswith('/'+part)})
    if len(urls)!=1:raise Unavailable('No unique official 50 m archive link for requested quarter')
    url=urls[0]
    if not url.startswith('https://sofia.usgs.gov/eden/data/realtime_hires/'):raise Unavailable('Unexpected EDEN archive origin')
    info=requests.head(url);member='s_'+utc.strftime('%Y%m%d')+'_50m.tif'
    key='truthtracks://eden-member/'+digest((url+'\n'+info['etag']+'\n'+member).encode())
    hit=requests.cache.get(key)
    if hit:
        path,meta=hit;payload=path.read_bytes()
        if len(payload)>64*1024**2 or digest(payload)!=meta['sha256']:raise Unavailable('Invalid cached EDEN daily member')
        source=meta['eden_source'];source={**source,'network_range_bytes_this_acquisition':0}
    else:
        if requests.offline:raise Unavailable('EDEN offline daily member is missing')
        reader=BoundedCOG(url,info['bytes'],info['etag'],requests.cache,max_bytes=24*1024**2)
        try:
            with zipfile.ZipFile(RangeFile(reader)) as archive:
                matches=[item for item in archive.infolist() if item.filename==member]
                if len(matches)!=1:raise Unavailable('EDEN requested day absent or duplicated in fine archive')
                item=matches[0]
                if item.flag_bits&1 or item.compress_type not in (0,8) or item.file_size>64*1024**2 or item.compress_size>16*1024**2:raise Unavailable('Unsupported or oversized EDEN member')
                payload=archive.read(item) # CRC validation is performed by zipfile.
        except (zipfile.BadZipFile,KeyError) as error:raise Unavailable('Invalid EDEN archive directory/member') from error
        source=dict(archive=info,member=member,member_crc32=item.CRC,member_compressed_bytes=item.compress_size,member_bytes=item.file_size,
                    unique_range_bytes=reader.requested_bytes,network_range_bytes_this_acquisition=reader.transferred,
                    integrity='Strong pinned ETag, exact range/length checks, daily ZIP member CRC and local SHA256; entire quarter not downloaded or hashed')
        path,meta=requests.cache.put(key,payload,dict(eden_source=source))
    folder=ROOT/'data/hydrology/raw';folder.mkdir(parents=True,exist_ok=True);target=folder/(digest(payload)+'.tif');target.write_bytes(payload)
    source.update(file=target.relative_to(ROOT).as_posix(),sha256=digest(payload),bytes=len(payload),status='real_time_not_approved',status_source=PAGE)
    return target,source

def crop_raster(path,origin,radius):
    corners=project([[-radius,-radius],[radius,-radius],[radius,radius],[-radius,radius]],origin)
    with rasterio.open(path) as source:
        if source.crs.to_epsg()!=CRS or source.count!=1 or source.dtypes[0]!='float32' or source.transform.b or source.transform.d or source.transform.a!=50 or source.transform.e!=-50 or source.scales!=(1.,) or source.offsets!=(0.,):raise Unavailable('Unsupported EDEN 50 m raster schema')
        bounds=(corners[:,0].min()-100,corners[:,1].min()-100,corners[:,0].max()+100,corners[:,1].max()+100)
        window=from_bounds(*bounds,source.transform);left=max(0,math.floor(window.col_off));top=max(0,math.floor(window.row_off))
        right=min(source.width,math.ceil(window.col_off+window.width));bottom=min(source.height,math.ceil(window.row_off+window.height))
        if right<=left or bottom<=top:raise Unavailable('Outside EDEN grid bounds')
        window=Window(left,top,right-left,bottom-top)
        if window.width*window.height>50000:raise Unavailable('EDEN crop exceeds grid budget')
        values=source.read(1,window=window,masked=True);valid=~np.ma.getmaskarray(values)&np.isfinite(values.data)
        if not valid.any():raise Unavailable('No valid EDEN cells in requested window')
        if np.any(abs(values.data[valid])>3000):raise Unavailable('Implausible EDEN centimetre stage values')
        return np.where(valid,values.data.astype(np.float64)*.01,0),valid,list(source.window_transform(window))[:6],50.

def ascii_array(text,name,shape):
    # Strictly consume every expected value/row, never accept a truncated grid.
    marker=name+''.join(f'[{n}]' for n in shape)
    parts=text.split(marker+'\n')
    if len(parts)!=2:raise Unavailable('EDEN ASCII field shape/identity mismatch')
    lines=parts[1].split('\n\n',1)[0].strip().splitlines()
    if len(shape)==1:
        tokens=','.join(lines).split(',')
        if len(tokens)!=shape[0]:raise Unavailable('Incomplete EDEN axis')
        return np.asarray([float(x) for x in tokens])
    if len(shape)!=3 or shape[0]!=1 or len(lines)!=shape[1]:raise Unavailable('Incomplete EDEN stage rows')
    rows=[]
    for i,line in enumerate(lines):
        prefix=f'[0][{i}],'
        if not line.startswith(prefix):raise Unavailable('EDEN stage row order mismatch')
        tokens=line[len(prefix):].split(',')
        if len(tokens)!=shape[2]:raise Unavailable('Incomplete EDEN stage columns')
        rows.append([float(x) for x in tokens])
    return np.asarray(rows)

def coarse_grid(requests,utc,origin,radius):
    quarter=(utc.month-1)//3+1;name=f'{utc.year}_q{quarter}.nc'
    root=ET.fromstring(requests.get(CATALOG,fresh=True));paths=[n.attrib['urlPath'] for n in root.iter() if n.tag.endswith('dataset') and n.attrib.get('name')==name and n.attrib.get('urlPath')]
    if len(paths)!=1 or paths[0]!='eden/surfaces/'+name:raise Unavailable('EDEN quarter is not in the public catalog')
    endpoint=DAP+paths[0];dds=requests.get(endpoint+'.dds',fresh=True).decode();das=requests.get(endpoint+'.das',fresh=True).decode()
    dimensions=re.search(r'Float32 stage\[time = (\d+)\]\[y = (\d+)\]\[x = (\d+)\]',dds)
    if not dimensions or 'String units "cm";' not in das or 'EDENv3.R' not in das or 'NAD_1983_UTM_Zone_17N' not in das:raise Unavailable('Unsupported EDEN NetCDF schema/units')
    times,h,w=map(int,dimensions.groups())
    if not 1<=times<=92 or h>1000 or w>1000:raise Unavailable('Unsupported EDEN grid dimensions')
    match=re.search(r'String units "days since (\d{4}-\d\d-\d\dT12:00:00) \+0000"',das)
    if not match:raise Unavailable('Unknown EDEN daily time convention')
    start=dt.datetime.fromisoformat(match[1]).replace(tzinfo=dt.timezone.utc);day=(utc.date()-start.date()).days
    if not 0<=day<times:raise Unavailable('Requested day is outside EDEN quarter')
    query=lambda q:endpoint+'.ascii?'+quote(q,safe=',:')
    axes=requests.get(query(f'x,y,time[{day}:1:{day}]'),fresh=True).decode()
    x=ascii_array(axes,'x',[w]);y=ascii_array(axes,'y',[h]);time=ascii_array(axes,'time',[1])
    if time[0]!=day or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.allclose(np.diff(x),400) or not np.allclose(np.diff(y),400):raise Unavailable('EDEN axis/date mismatch')
    xy=project([[-radius,-radius],[radius,-radius],[radius,radius],[-radius,radius]],origin)
    c0=max(0,int(np.searchsorted(x,xy[:,0].min()))-2);c1=min(w-1,int(np.searchsorted(x,xy[:,0].max()))+1)
    r0=max(0,int(np.searchsorted(y,xy[:,1].min()))-2);r1=min(h-1,int(np.searchsorted(y,xy[:,1].max()))+1)
    if c1<=c0 or r1<=r0:raise Unavailable('Outside EDEN coarse bounds')
    request=query(f'stage[{day}:1:{day}][{r0}:1:{r1}][{c0}:1:{c1}]');text=requests.get(request,fresh=True).decode();values=ascii_array(text,'stage.stage',[1,r1-r0+1,c1-c0+1])
    if not np.array_equal(ascii_array(text,'stage.x',[c1-c0+1]),x[c0:c1+1]) or not np.array_equal(ascii_array(text,'stage.y',[r1-r0+1]),y[r0:r1+1]) or ascii_array(text,'stage.time',[1])[0]!=day:raise Unavailable('EDEN subset axes/date changed')
    valid=np.isfinite(values)
    if not valid.any() or np.any(abs(values[valid])>3000):raise Unavailable('No plausible EDEN coarse stages')
    status=re.search(r'String qaqc "([^"]+)"',das)
    source=dict(endpoint=endpoint,request=request,status=status[1] if status else 'unknown',status_source=endpoint+'.das',time_units=match[0])
    return np.where(valid,values*.01,0)[::-1],valid[::-1],[400.,0.,x[c0]-200.,0.,-400.,y[r1]+200.],400.,source

def acquire(scene,utc,radius,cache,offline=False):
    utc=parse_utc(utc);origin=scene['origin']
    if not compatible(scene):raise Unavailable('EDEN requires explicitly compatible NAVD88 terrain and origin; no inferred vertical conversion')
    if not plausible(origin['latitude'],origin['longitude']):raise Unavailable('Outside EDEN provider discovery envelope')
    if not math.isfinite(radius) or not 50<=radius<=5000:raise ValueError('Stage radius must be 50–5000 m')
    requests=Requests(cache,offline);metadata=constraints(requests);rejected=[]
    try:
        path,source=fine_raster(requests,utc);stage,valid,transform,spacing=crop_raster(path,origin,radius)
    except (Unavailable,OSError,RuntimeError) as error:
        rejected.append(dict(product='50 m daily GeoTIFF',reason=str(error)))
        stage,valid,transform,spacing,source=coarse_grid(requests,utc,origin,radius)
    # Retain flags without inventing meanings for their letter codes.
    gauge_url='https://sofia.usgs.gov/eden/data/realtime2/'+utc.strftime('%Y%m%d')+'_median_flag_v3rt.txt'
    gauges=None
    try:
        raw=requests.get(gauge_url,fresh=True).decode();rows=list(csv.DictReader(io.StringIO(raw),delimiter='\t'))
        if not rows or any(row.get('Date')!=utc.strftime('%Y%m%d') for row in rows):raise Unavailable('EDEN gauge input date mismatch')
        flags={code:sum(row.get('Data Type')==code for row in rows) for code in sorted({row.get('Data Type','') for row in rows})}
        gauges=dict(request=gauge_url,rows=len(rows),raw_flag_counts=flags,interpretation='Original flag letters retained; not reclassified as observations or quality probabilities')
    except (OSError,Unavailable) as error: gauges=dict(status='unavailable',reason=str(error))
    folder=ROOT/'data/hydrology';folder.mkdir(parents=True,exist_ok=True)
    buffer=io.BytesIO();np.savez_compressed(buffer,stage_m=stage,valid=valid,transform=np.asarray(transform,dtype=float));payload=buffer.getvalue();sha=digest(payload)
    path=folder/(sha[:20]+'.npz');path.write_bytes(payload)
    result=dict(schema_version=1,file=path.relative_to(ROOT).as_posix(),sha256=sha,bytes=len(payload),latitude=origin['latitude'],longitude=origin['longitude'],radius_m=radius,
        requested_utc=utc.isoformat().replace('+00:00','Z'),surface_day=utc.strftime('%Y-%m-%d'),daily_anchor_utc=utc.strftime('%Y-%m-%dT12:00:00Z'),
        shape=list(stage.shape),valid_cells=int(valid.sum()),nominal_spacing_m=spacing,crs='EPSG:26917',vertical_datum=DATUM,units='metres after explicit centimetre scaling',
        source=source,metadata=metadata,gauge_inputs=gauges,rejected_finer_products=rejected,snapshots=requests.refs,
        bounded_metadata_query_bytes=requests.used,generator_sha256=digest(Path(__file__).read_bytes()),
        limitations=['Daily modelled stage from gage interpolation/estimation, not a measured instantaneous surface or forecast.',
            'Source QA status and original gauge flags are retained. No local accuracy probability is inferred.',
            'Terrain observation dates differ. Stage above DEM is potential inundation, not solved flood routing, connectivity, levee failure or groundwater flow.',
            'Fine grid is an interpolated model product, not additional observations. Missing/unsupported cells are never extrapolated.',
            'Prepared source snapshot remains fixed; changing lighting/time does not refresh it or forecast another day.'])
    return result

class Sampler:
    def __init__(self,spec,origin):
        path=(ROOT/spec['file']).resolve()
        if not path.is_relative_to((ROOT/'data/hydrology').resolve()) or path.stat().st_size>4*1024**2:raise ValueError('Stage product path/size is invalid')
        payload=path.read_bytes()
        if digest(payload)!=spec['sha256'] or spec['schema_version']!=1 or any(abs(spec[k]-origin[k])>1e-8 for k in ('latitude','longitude')):raise ValueError('Stage identity/origin mismatch')
        with np.load(io.BytesIO(payload),allow_pickle=False) as data:self.stage=data['stage_m'].copy();self.valid=data['valid'].copy();self.transform=data['transform'].copy()
        if self.stage.ndim!=2 or min(self.stage.shape)<2 or list(self.stage.shape)!=spec['shape'] or self.valid.shape!=self.stage.shape or self.valid.dtype!=bool or self.stage.size>50000 or not np.isfinite(self.stage).all() or self.transform.shape!=(6,) or not np.isfinite(self.transform).all():raise ValueError('Invalid stage grid schema')
        a,b,c,d,e,f=self.transform
        if a<=0 or e!=-a or b or d or a!=spec['nominal_spacing_m'] or a not in (50,400):raise ValueError('Invalid stage transform/spacing')
        if spec['vertical_datum']!=DATUM or spec['crs']!='EPSG:26917':raise ValueError('Stage datum/CRS mismatch')
        self.origin=origin;self.spec=spec
    def sample(self,points):
        points=np.asarray(points,dtype=float).reshape(-1,2)
        if not np.isfinite(points).all():raise ValueError('Nonfinite stage query point')
        xy=project(points,self.origin);a,b,c,d,e,f=self.transform
        u=(xy[:,0]-c)/a-.5;v=(xy[:,1]-f)/e-.5;h,w=self.stage.shape
        inside=(u>=0)&(v>=0)&(u<=w-1)&(v<=h-1)
        x=np.clip(np.floor(u).astype(int),0,w-2);y=np.clip(np.floor(v).astype(int),0,h-2);fu=u-x;fv=v-y
        result=np.zeros(len(xy));supported=inside.copy();values=[]
        for dx,dy,weight in [(0,0,(1-fu)*(1-fv)),(1,0,fu*(1-fv)),(0,1,(1-fu)*fv),(1,1,fu*fv)]:
            value=self.stage[y+dy,x+dx];values.append(np.where(weight>1e-12,value,np.nan));result+=value*weight;supported &= (weight<=1e-12)|self.valid[y+dy,x+dx]
        # Do not bridge sharp modeled stage boundaries/levees by interpolation.
        supported &= np.nanmax(np.stack(values),axis=0)-np.nanmin(np.stack(values),axis=0)<=.25
        return np.where(supported,result,np.nan)
