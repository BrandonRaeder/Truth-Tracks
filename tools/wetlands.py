"""Bounded NWI classification evidence; not current flooding or species truth."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
import numpy as np
import shapely
from shapely.geometry import shape,box,mapping,Point
from shapely.ops import transform,unary_union
from prepare_scene import local_point

ROOT=Path(__file__).resolve().parents[1]
BASE='https://fwspublicservices.wim.usgs.gov/wetlandsmapservice/rest/services/'
WETLAND=BASE+'Wetlands/MapServer'
PROJECT=BASE+'Data_Source/MapServer'
LICENSE_METADATA='https://iris.fws.gov/APPS/ServCat/DownloadFile/303062?Reference=64394'
DEFINITION_FIELDS=['ATTRIBUTE','SYSTEM','CLASS','CLASS_NAME','SUBCLASS','SUBCLASS_NAME','SPLIT_CLASS',
    'SPLIT_CLASS_NAME','SPLIT_SUBCLASS','SPLIT_SUBCLASS_NAME','WATER_REGIME','WATER_REGIME_NAME','WATER_REGIME_DEFINITION']

class Unavailable(ValueError):pass

class Requests:
    def __init__(self,cache,maximum=64*1024**2):self.cache=cache;self.maximum=maximum;self.used=0;self.refs=[]
    def get(self,url,limit=16*1024**2,params=None):
        if params:url+='?'+urlencode(params)
        if self.maximum-self.used<=0:raise Unavailable('NWI acquisition byte budget exhausted')
        try:path,meta=self.cache.fetch(url,max_bytes=min(limit,self.maximum-self.used))
        except ValueError as error:raise Unavailable('NWI response cannot satisfy acquisition/cache budget: '+str(error)) from error
        payload=path.read_bytes()
        if len(payload)>min(limit,self.maximum-self.used):raise Unavailable('NWI cached response exceeds byte budget')
        self.used+=len(payload)
        # Retain source snapshots outside the disposable cache.
        folder=ROOT/'data/wetlands/raw';folder.mkdir(parents=True,exist_ok=True)
        target=folder/(meta['sha256']+'.bin');target.write_bytes(payload)
        self.refs.append(dict(request=url,file=target.relative_to(ROOT).as_posix(),sha256=meta['sha256'],bytes=len(payload)))
        return payload
    def json(self,url,**params):
        try:result=json.loads(self.get(url,params=params))
        except json.JSONDecodeError as error:raise Unavailable('Invalid NWI JSON response') from error
        if 'error' in result:raise Unavailable('NWI service query failed: '+str(result['error'].get('code','unknown')))
        return result

def plausible(lat,lon):
    return 15<=lat<=73 and -180<=lon<=-60 or 12<=lat<=23 and 140<=lon<=146

def footprint(lat,lon,radius):
    if not np.isfinite([lat,lon,radius]).all() or not 50<=radius<=5000:raise ValueError('Wetland radius must be finite, 50–5000 m')
    east=local_point(lat,lon+1,lat,lon,digits=None)[0];north=local_point(lat+1,lon,lat,lon,digits=None)[1]
    bbox=[lon-radius/east,lat-radius/north,lon+radius/east,lat+radius/north]
    if bbox[0]<-180 or bbox[2]>180:raise Unavailable('Wetland footprint crosses the antimeridian')
    return bbox,east,north

def features(requests,endpoint,bbox,fields,maximum=2000,page_size=32):
    metadata=requests.json(endpoint,f='json')
    oid=next((field['name'] for field in metadata.get('fields',[]) if field['type']=='esriFieldTypeOID'),None)
    if oid!='OBJECTID' or not metadata.get('supportsAdvancedQueries'):raise Unavailable('NWI layer lacks supported identity/query metadata')
    params=dict(f='json',where='1=1',geometry=','.join(map(str,bbox)),geometryType='esriGeometryEnvelope',
                inSR=4326,spatialRel='esriSpatialRelIntersects',returnIdsOnly='true')
    result=requests.json(endpoint+'/query',**params);ids=result.get('objectIds')
    if ids is None:ids=[]
    if result.get('exceededTransferLimit') or len(ids)>maximum or len(ids)!=len(set(ids)) or any(type(v)!=int or v<1 for v in ids):
        raise Unavailable('NWI object identity listing exceeds limits or is incomplete')
    records=[]
    for offset in range(0,len(ids),page_size):
        wanted=sorted(ids)[offset:offset+page_size]
        data=requests.json(endpoint+'/query',f='geojson',objectIds=','.join(map(str,wanted)),outFields=','.join(fields),
                           outSR=4326,returnGeometry='true',orderByFields='OBJECTID',resultRecordCount=page_size)
        found=data.get('features',[])
        actual=[feature.get('properties',{}).get('OBJECTID') for feature in found]
        if data.get('type')!='FeatureCollection' or data.get('exceededTransferLimit') or sorted(actual)!=wanted:
            raise Unavailable('NWI geometry page is missing/duplicating requested objects')
        records.extend(found)
    return records,dict(object_ids=sorted(ids),pages=(len(ids)+page_size-1)//page_size,all_ids_received=True)

def clipped(feature,bbox,lat,lon,radius):
    original=shape(feature['geometry']);reason=shapely.is_valid_reason(original)
    # A source ring can be invalid far outside our footprint. Fast rectangle
    # clipping avoids changing distant geometry that is never used here.
    g=shapely.clip_by_rect(original,*bbox)
    if g.is_empty:return g,dict(original_valid=original.is_valid,original_reason=reason,clipped_empty=True)
    east=local_point(lat,lon+1,lat,lon,digits=None)[0];north=local_point(lat+1,lon,lat,lon,digits=None)[1]
    g=transform(lambda x,y,z=None:((np.asarray(x)-lon)*east,(np.asarray(y)-lat)*north),g)
    repaired=False;area_change=0.;boundary_change=0.
    if not g.is_valid:
        fixed=shapely.make_valid(g)
        polygons=[part for part in shapely.get_parts(fixed) if part.geom_type in ('Polygon','MultiPolygon')]
        if not polygons:raise Unavailable('Clipped wetland geometry has no reliable polygon support')
        fixed=unary_union(polygons)
        area_change=abs(fixed.area-g.area);boundary_change=float(g.boundary.hausdorff_distance(fixed.boundary))
        if area_change>max(.01,g.area*.001) or boundary_change>.05:
            raise Unavailable('Clipped wetland repair would materially alter local evidence')
        g=fixed;repaired=True
    g=g.intersection(box(-radius,-radius,radius,radius))
    if not g.is_valid or g.geom_type not in ('Polygon','MultiPolygon'):raise Unavailable('Unsupported clipped wetland geometry')
    if shapely.get_num_coordinates(g)>200000:raise Unavailable('Clipped wetland geometry exceeds vertex cap')
    return g,dict(original_valid=original.is_valid,original_reason=reason,local_repair=repaired,
                  repair_area_change_m2=area_change,repair_boundary_change_m=boundary_change)

def definitions(requests,codes):
    if any(not re.fullmatch(r'[A-Za-z0-9/]{1,14}',code) for code in codes):raise Unavailable('Unsupported wetland classification code')
    result={}
    for offset in range(0,len(codes),100):
        wanted=sorted(codes)[offset:offset+100]
        data=requests.json(WETLAND+'/1/query',f='json',where='ATTRIBUTE IN ('+','.join("'"+code+"'" for code in wanted)+')',
                           outFields=','.join(DEFINITION_FIELDS),returnGeometry='false',resultRecordCount=500)
        if data.get('exceededTransferLimit'):raise Unavailable('Wetland definitions are truncated')
        for feature in data.get('features',[]):
            record=feature['attributes'];code=record['ATTRIBUTE']
            if code in result:raise Unavailable('Duplicate wetland definition')
            result[code]=record
        if any(code not in result for code in wanted):raise Unavailable('Missing wetland code definition')
    return result

def acquire(scene,radius,cache):
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude']
    if not plausible(lat,lon):raise Unavailable('Outside NWI discovery envelope')
    bbox,_,_=footprint(lat,lon,radius);requests=Requests(cache)
    xml=requests.get(LICENSE_METADATA,limit=2*1024**2)
    try:tree=ET.fromstring(xml)
    except ET.ParseError as error:raise Unavailable('Invalid NWI source metadata XML') from error
    constraints=[' '.join(node.itertext()).strip() for node in tree.iter() if node.tag.rsplit('}',1)[-1]=='otherConstraints']
    if not any(value.startswith('Use Constraints: None.') for value in constraints) or not any(value=='Access Constraints: None' for value in constraints):
        raise Unavailable('NWI source use/access declaration changed; review required')
    wetland,audit=features(requests,WETLAND+'/0',bbox,['OBJECTID','ATTRIBUTE','WETLAND_TYPE'])
    if not wetland:raise Unavailable('No mapped wetland polygons in requested footprint')
    projects,project_audit=features(requests,PROJECT+'/3',bbox,['OBJECTID','PROJECT_NAME','IMAGE_YR','IMAGE_DATE','STATUS','SOURCE_TYPE','COMMENTS'],maximum=200,page_size=8)
    codes=definitions(requests,sorted({feature['properties']['ATTRIBUTE'] for feature in wetland}))
    project_records=[]
    for feature in projects:
        geometry,repair=clipped(feature,bbox,lat,lon,radius)
        if geometry.is_empty:continue
        project_records.append(dict(properties=feature['properties'],geometry=mapping(geometry),geometry_audit=repair))
    records=[]
    for feature in wetland:
        geometry,repair=clipped(feature,bbox,lat,lon,radius)
        if geometry.is_empty:continue
        records.append(dict(object_id=feature['properties']['OBJECTID'],code=feature['properties']['ATTRIBUTE'],
            geometry=mapping(geometry),geometry_audit=repair,wetland_type=feature['properties']['WETLAND_TYPE']))
    if not records:raise Unavailable('Mapped wetland features do not support the local display footprint')
    content=dict(schema_version=1,latitude=lat,longitude=lon,radius_m=radius,coordinate_frame='Existing scene-local WGS84 curvature approximation, metres',
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        polygons=records,definitions=codes,projects=project_records,acquisition=dict(query_bbox=bbox,wetland=audit,projects=project_audit,
            bytes=requests.used,maximum_bytes=requests.maximum,snapshots=requests.refs),
        attribution='U.S. Fish and Wildlife Service / National Wetlands Inventory',license='Official metadata: no use or access constraints; acknowledgement appreciated',
        license_metadata_url=LICENSE_METADATA,current_water_state='unknown',
        limitations=['Historical wetland classification, not measured current flooding, water depth, salinity or tree species.',
            'Overlapping project footprints retain every candidate image year; none is assigned as the definitive year of a classification polygon.',
            'Complete identity sets/pages are checked; the HTTP service does not provide an atomic database snapshot.',
            'Local clipping retains holes. Small repairs are audited; material changes reject acquisition. Source invalidity outside the footprint can be excluded by clipping.',
            'Outside mapped polygons, absence of evidence is not proof of dry ground. Other regional/global data remain independent.'])
    payload=json.dumps(content,separators=(',',':')).encode()
    if len(payload)>24*1024**2:raise Unavailable('Clipped wetland evidence exceeds 24 MiB runtime-preparation cap')
    sha=hashlib.sha256(payload).hexdigest();folder=ROOT/'data/wetlands';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(sha[:20]+'.json');path.write_bytes(payload)
    return dict(schema_version=1,file=path.relative_to(ROOT).as_posix(),sha256=sha,bytes=len(payload),latitude=lat,longitude=lon,radius_m=radius,
                polygons=len(records),mapping_projects=len(project_records),source='USFWS National Wetlands Inventory',
                attribution=content['attribution'],license=content['license'],current_water_state='unknown')

class Sampler:
    def __init__(self,spec,origin):
        path=ROOT/spec['file'];payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=spec['sha256'] or len(payload)>24*1024**2:raise ValueError('Wetland evidence identity/size mismatch')
        self.data=json.loads(payload)
        if self.data['schema_version']!=1 or any(abs(self.data[k]-origin[k])>1e-8 for k in ('latitude','longitude')):
            raise ValueError('Wetland evidence coordinate frame mismatch')
        self.geometries=[shape(record['geometry']) for record in self.data['polygons']]
        self.projects=[shape(record['geometry']) for record in self.data['projects']]
        if not all(g.is_valid for g in self.geometries+self.projects):raise ValueError('Invalid retained wetland geometry')
        self.index=shapely.STRtree(self.geometries);self.project_index=shapely.STRtree(self.projects)
    def at(self,east,north):
        point=Point(east,north);indices=self.index.query(point,predicate='intersects')
        if not len(indices):return None
        records=[self.data['polygons'][i] for i in indices]
        codes=sorted({record['code'] for record in records})
        # Conflicting overlapping classifications are retained as ambiguity.
        definition=self.data['definitions'][codes[0]] if len(codes)==1 else None
        projects=[self.data['projects'][i]['properties'] for i in self.project_index.query(point,predicate='intersects')]
        years=sorted({p['IMAGE_YR'] for p in projects if isinstance(p.get('IMAGE_YR'),int) and 1900<=p['IMAGE_YR']<=2100})
        return dict(codes=codes,definition=definition,project_image_year_candidates=years,
                    project_ids=sorted(p['OBJECTID'] for p in projects),current_water_state='unknown')

def warm_needleleaf_form(evidence,climate_profile,tree_cover_supported=False):
    if not evidence or evidence['definition'] is None:return False
    d=evidence['definition']
    # A forest/emergent mosaic can describe the tree stratum when an independent
    # tree-support evidence supports this specific point. Mixed forest leaf
    # types or shrub cover remain ambiguous, never assigned by prefix alone.
    split=d.get('SPLIT_CLASS')
    supported_split=not split or split=='EM' and tree_cover_supported
    return d.get('SYSTEM')=='P' and d.get('CLASS')=='FO' and d.get('SUBCLASS')=='2' and supported_split and climate_profile in ('humid_tropical','low_latitude_temperate')
