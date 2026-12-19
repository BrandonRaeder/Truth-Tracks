"""IGN terrain windows with float heights and explicit EGM2008 alignment.

The unattended WCS currently exposes MDT05, not the finer CNIG files. Those
files require a separate supported acquisition path; this is a finer regional
baseline, never an assertion that 5 m is Spain's best available terrain.
"""
import hashlib
import io
import json
import math
from email import policy
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds,reproject,Resampling
from pyproj import CRS
from global_rasters import DATUM,validate_bbox
from prepare_scene import local_point
from geoid_alignment import rednap_to_egm2008

ROOT=Path(__file__).resolve().parents[1]
ENDPOINT='https://servicios.idee.es/wcs-inspire/mdt'
SPEC='https://pnoa.ign.es/resources/archivos/EspTec/2010_Especificaciones_VC.pdf'
LICENSE='https://www.ign.es/web/ign/portal/politica-datos'
PROFILE='ign_mdt05_egm2008'

class CoverageUnavailable(ValueError):pass

def region(bbox):
    validate_bbox(bbox)
    if -18.5<=bbox[0]<bbox[2]<=-13 and 27.5<=bbox[1]<bbox[3]<=29.5:return 'canary',4083
    if -9.5<=bbox[0]<bbox[2]<=4.5 and 35<=bbox[1]<bbox[3]<=44:return 'mainland',25830
    raise CoverageUnavailable('Outside supported Spanish terrain/geoid discovery domains')

def decode_ascii(payload,content_type,expected_crs):
    message=BytesParser(policy=policy.default).parsebytes(('MIME-Version: 1.0\r\nContent-Type: '+content_type+'\r\n\r\n').encode()+payload)
    if not message.is_multipart() or message.defects:raise ValueError('WCS ASCII requires a valid bounded MIME envelope')
    parts=list(message.iter_parts())
    if len(parts)>6:raise ValueError('Too many WCS coverage parts')
    ascii_parts=[part for part in parts if part.get_content_type()=='application/asc']
    projections=[part for part in parts if (part.get_filename() or '').endswith('.prj')]
    if len(ascii_parts)!=1 or len(projections)!=1:raise ValueError('WCS must provide one float coverage and its projection')
    crs=CRS.from_wkt(projections[0].get_payload(decode=True).decode('utf-8'))
    if not crs.equals(CRS.from_epsg(expected_crs),ignore_axis_order=True):raise ValueError('WCS projection does not match the requested native CRS')
    asc=ascii_parts[0].get_payload(decode=True)
    with rasterio.io.MemoryFile(asc,filename='terrain.asc') as file:
        with file.open(driver='AAIGrid') as source:
            if source.count!=1 or source.width>2049 or source.height>2049 or source.dtypes[0] not in ('float32','float64'):
                raise ValueError('WCS terrain must retain floating-point height samples within the grid budget')
            values=source.read(1,masked=True)
            if np.ma.getmaskarray(values).any() or not np.isfinite(values).all() or values.min()<-500 or values.max()>10000:
                raise CoverageUnavailable('WCS terrain has missing or unsupported height samples')
            return np.asarray(values,dtype=np.float32),source.transform

def download(bbox,cap,cache):
    kind,epsg=region(bbox)
    if not isinstance(cap,int) or not 257<=cap<=2049:raise ValueError('Regional DEM cap must be 257–2049')
    lat=(bbox[1]+bbox[3])/2;lon=(bbox[0]+bbox[2])/2
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    metres=[ne[i]-sw[i] for i in (0,1)]
    if max(metres)>45000:raise ValueError('Regional terrain window exceeds 45 km bound')
    native=[max(2,math.floor(v/5)) for v in metres];scale=max(1,max(native)/cap)
    size=[max(2,math.floor(v/scale)) for v in native]
    config=dict(version=1,bbox=bbox,cap=cap,size=size,region=kind,output_datum=DATUM,
                generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                geoid_generator_sha256=hashlib.sha256((ROOT/'tools/geoid_alignment.py').read_bytes()).hexdigest())
    key='truthtracks://ign-terrain-egm2008/'+hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    hit=cache.get(key)
    if hit:
        for grid in hit[1]['alignment']['grids']:
            path=ROOT/grid['file']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=grid['sha256']:
                raise ValueError('Retained geoid evidence missing or modified')
        return hit
    cap_url=ENDPOINT+'?SERVICE=WCS&REQUEST=GetCapabilities&VERSION=2.0.1'
    file,meta=cache.fetch(cap_url,max_bytes=2*1024**2);tree=ET.fromstring(file.read_bytes())
    if tree.findtext('.//{*}ServiceIdentification/{*}AccessConstraints')!='CC BY 4.0 scne.es':
        raise ValueError('IGN terrain service license needs review')
    coverage=f'Elevacion{epsg}_5'
    if coverage not in [n.text for n in tree.findall('.//{*}CoverageId')]:raise CoverageUnavailable('Native regional terrain layer unavailable')
    bounds=transform_bounds('EPSG:4326',f'EPSG:{epsg}',*bbox,densify_pts=21)
    # Two source-pixel margins for the reprojection stencil. The query uses an
    # exact 5 m cell grid; integer-height GeoTIFF output is deliberately avoided.
    bounds=[math.floor(bounds[0]/5)*5-12.5,math.floor(bounds[1]/5)*5-12.5,
            math.ceil(bounds[2]/5)*5+12.5,math.ceil(bounds[3]/5)*5+12.5]
    dimensions=[math.ceil((bounds[i+2]-bounds[i])/5) for i in (0,1)]
    # At the cap the WCS resamples the native grid instead of transmitting a
    # whole high-resolution country/island raster. Delivered spacing is logged.
    ratio=max(1,max(dimensions)/cap);dimensions=[max(2,math.floor(v/ratio)) for v in dimensions]
    params=[('SERVICE','WCS'),('VERSION','2.0.1'),('REQUEST','GetCoverage'),('COVERAGEID',coverage),('FORMAT','ArcGrid'),
            ('SUBSET',f'x({bounds[0]},{bounds[2]})'),('SUBSET',f'y({bounds[1]},{bounds[3]})'),
            ('SCALESIZE',f'x({dimensions[0]}),y({dimensions[1]})')]
    url=ENDPOINT+'?'+urlencode(params)
    print(json.dumps(dict(stage='IGN float terrain',region=kind,output_grid=size,native_crop_grid=dimensions)),flush=True)
    raw,raw_meta=cache.fetch(url,max_bytes=64*1024**2)
    values,transform=decode_ascii(raw.read_bytes(),raw_meta.get('content_type',''),epsg)
    height=np.full((size[1],size[0]),np.nan,dtype=np.float64)
    reproject(values,height,src_transform=transform,src_crs=f'EPSG:{epsg}',
        dst_transform=from_bounds(*bbox,*size),dst_crs='EPSG:4326',resampling=Resampling.bilinear,dst_nodata=np.nan)
    if not np.isfinite(height).all():raise CoverageUnavailable('Reprojected terrain lacks full output coverage')
    delta,alignment=rednap_to_egm2008(bbox,size,cache,kind=='canary');height+=delta
    output=io.BytesIO();Image.fromarray(height.astype(np.float32)).save(output,format='TIFF')
    info=dict(provider='IGN MDT05 WCS with explicit geoid-model alignment',license='CC BY 4.0',license_url=LICENSE,
        attribution='© Instituto Geográfico Nacional / PNOA-LiDAR',vertical_datum=DATUM,
        source_vertical_reference='PNOA EGM2008-REDNAP orthometric heights; national geoid model per first-coverage technical specification',
        vertical_reference_evidence=SPEC,elevation_type='Bare-earth terrain class, first PNOA LiDAR coverage; interpolated water surfaces are unreliable',
        native_resolution_m=5,output_spacing_m=[metres[i]/size[i] for i in (0,1)],
        response=dict(extent=dict(zip(('xmin','ymin','xmax','ymax'),bbox)),width=size[0],height=size[1]),
        source=dict(request=url,sha256=raw_meta['sha256'],bytes=raw_meta['bytes'],grid=[values.shape[1],values.shape[0]],
                    native_crs=f'EPSG:{epsg}',delivered_pixel_spacing_m=[transform.a,-transform.e],dtype='float32',coverage=coverage),
        capabilities=dict(request=cap_url,sha256=meta['sha256']),alignment=alignment,
        limitations=['A finer regional fallback, not highest available Spanish elevation: 2 m and partial 0.5 m products need a supported unattended acquisition path.',
            'First-coverage product dates span 2009–2015; no per-tile acquisition year or independent accuracy claim.',
            'Original WCS GeoTIFF rounds heights to integer metres; this adapter uses floating-point ASCII instead.',
            'Source metadata lists an incorrect radiometric unit; metre heights follow official PNOA terrain specifications.',
            'Missing terrain/ocean cells are rejected. Source heights are aligned using two documented geoid grids, with horizontal/epoch approximations retained.'])
    return cache.put(key,output.getvalue(),info)
