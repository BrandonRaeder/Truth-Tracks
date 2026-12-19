"""Small, bounded OSM map-API fallback for transient Overpass failures."""
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]

def location_key(latitude,longitude,radius):
    return 'truthtracks://context-osm-map-v1/'+hashlib.sha256(json.dumps([latitude,longitude,radius]).encode()).hexdigest()

def merge_xml(payloads):
    records={}
    for payload in payloads:
        root=ET.fromstring(payload)
        if root.tag!='osm':raise ValueError('Unexpected OSM map response')
        for element in root:
            if element.tag not in ('node','way','relation'):continue
            key=(element.tag,int(element.attrib['id']));version=int(element.attrib.get('version',0))
            if key not in records or version>int(records[key].attrib.get('version',0)):records[key]=element
    nodes={key[1]:{'lat':float(e.attrib['lat']),'lon':float(e.attrib['lon'])} for key,e in records.items() if key[0]=='node'}
    ways={};relations=[]
    for (kind,identifier),element in records.items():
        tags={tag.attrib['k']:tag.attrib['v'] for tag in element.findall('tag')}
        if kind=='way':
            refs=[int(n.attrib['ref']) for n in element.findall('nd')]
            if refs and all(ref in nodes for ref in refs):ways[identifier]={'type':'way','id':identifier,'tags':tags,'geometry':[nodes[ref] for ref in refs]}
            elif any(k in tags for k in ('building','building:part','highway')):raise ValueError('Map fallback has an incomplete required way')
        elif kind=='relation' and any(k in tags for k in ('building','building:part')):relations.append((identifier,element,tags))
    result=[way for way in ways.values() if any(k in way['tags'] for k in ('building','building:part','highway'))]
    for identifier,element,tags in relations:
        members=[]
        for member in element.findall('member'):
            item={'type':member.attrib['type'],'ref':int(member.attrib['ref']),'role':member.attrib.get('role','')}
            if item['type']=='way' and item['ref'] in ways:item['geometry']=ways[item['ref']]['geometry']
            members.append(item)
        result.append({'type':'relation','id':identifier,'tags':tags,'members':members})
    return {'elements':sorted(result,key=lambda item:(item['type'],item['id']))}

def acquire(latitude,longitude,radius,cache,errors):
    if not 0<radius<=2000:raise ValueError('Small map fallback supports at most 2 km radius; larger areas require Overpass')
    count=math.ceil(2*radius/1000);dy=radius/111000;dx=dy/math.cos(math.radians(latitude))
    raw=[];sources=[];total=0;folder=ROOT/'data/context_features/raw';folder.mkdir(parents=True,exist_ok=True)
    for y in range(count):
        for x in range(count):
            west=longitude-dx+2*dx*x/count;east=longitude-dx+2*dx*(x+1)/count
            south=latitude-dy+2*dy*y/count;north=latitude-dy+2*dy*(y+1)/count
            url='https://api.openstreetmap.org/api/0.6/map?'+urllib.parse.urlencode({'bbox':','.join(map(str,[west,south,east,north]))})
            path,metadata=cache.fetch(url,max_bytes=8*1024**2);payload=path.read_bytes();total+=len(payload)
            if total>32*1024**2:raise ValueError('Combined OSM fallback exceeds 32 MiB')
            target=folder/(metadata['sha256']+'.xml');target.write_bytes(payload)
            sources.append({'url':url,'sha256':metadata['sha256'],'file':target.relative_to(ROOT).as_posix(),'bytes':len(payload)})
            raw.append(payload)
    combined=merge_xml(raw);payload=json.dumps(combined,separators=(',',':')).encode()
    if len(payload)>32*1024**2:raise ValueError('Merged OSM geometry exceeds 32 MiB')
    key=location_key(latitude,longitude,radius)
    path,metadata=cache.put(key,payload,{'provider':'OpenStreetMap contributors; bounded map API fallback','license':'ODbL-1.0',
        'attribution_url':'https://www.openstreetmap.org/copyright','source_responses':sources,'overpass_errors':errors,
        'limitations':'Up to sixteen 1 km-wide map rectangles. Versions deduplicated; complete way geometry retained. Relations whose members lie outside all rectangles may remain incomplete and are omitted by the building importer.'})
    return combined,metadata
