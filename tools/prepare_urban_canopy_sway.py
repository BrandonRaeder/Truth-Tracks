"""Original MIT opt-in bounded urban tree additions with same-mesh material sway.

Preserve every existing tree row. Mapped stems need independent vegetation
support; unmapped additions need both tall predicted canopy and NIR support.
Clearance uses padded source-geometry slabs, not an asserted compiled mesh test.
"""
import argparse
from collections import Counter
import copy
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
sys.path.insert(0,str(ROOT/'tools'))
from ecology import ClimateSampler,CanopySampler,ForestTypeSampler,forest_conifer_fraction,profile,CODES
from grade_roads import render_terrain
from tree_renderer_receipts import resolve as resolve_renderer_receipt
from prepare_scene import local_point
from refine_terrain_surface import terrain_heights
from rendered_terrain_height import RenderedHeight
from urban_tree_sway import MODEL,tip_bound_m,expand_radially


def need(ok,text):
    if not ok:raise ValueError(text)


def path(value):
    # Preserve the approved project Saved/Runs junction alias for read receipts.
    p=Path(os.path.abspath(value if Path(value).is_absolute() else ROOT/value))
    need(p.is_relative_to(ROOT),'Path leaves project');return p


def receipt(value,expected=None,limit=256*1024**2):
    p=path(value);need(0<p.stat().st_size<=limit,'Input byte budget exceeded')
    h=hashlib.sha256()
    with p.open('rb') as source:
        for block in iter(lambda:source.read(1024**2),b''):h.update(block)
    digest=h.hexdigest();need(expected is None or expected==digest,'Input hash changed: '+str(p))
    return dict(file=p.relative_to(ROOT).as_posix(),sha256=digest)


def read_json(value,expected=None):
    r=receipt(value,expected,256*1024**2);return json.loads(path(value).read_bytes()),r


def rng_for(identifier,seed):
    return random.Random(int.from_bytes(hashlib.sha256(f'urban-canopy-v1:{seed}:{identifier}'.encode()).digest()[:8],'big'))


def local_sample(array,extent,xy):
    h,w=array.shape;u=(xy[:,0]-extent['west_m'])/(extent['east_m']-extent['west_m']);v=(extent['north_m']-xy[:,1])/(extent['north_m']-extent['south_m'])
    good=(u>=0)&(u<1)&(v>=0)&(v<1);out=np.full(len(xy),np.nan)
    out[good]=array[(v[good]*h).astype(int),(u[good]*w).astype(int)];return out


def parse_mapped(raw):
    if raw.lstrip().startswith(b'<'):
        root=ET.fromstring(raw);nodes={int(e.attrib['id']):e for e in root.findall('node')};elements=[]
        for e in root:
            tags={v.attrib['k']:v.attrib['v'] for v in e.findall('tag')}
            if e.tag=='node' and tags.get('natural')=='tree':elements.append(dict(type='node',id=int(e.attrib['id']),tags=tags,lat=float(e.attrib['lat']),lon=float(e.attrib['lon'])))
            elif e.tag=='way' and tags.get('natural')=='tree_row':elements.append(dict(type='way',id=int(e.attrib['id']),tags=tags,nodes=[int(v.attrib['ref']) for v in e.findall('nd')]))
        return elements
    return [e for e in json.loads(raw)['elements'] if e.get('tags',{}).get('natural') in ('tree','tree_row')]


def mapped_source(scene,folder,acquire=False,raw_file=None,raw_sha256=None):
    original=scene['source'];candidate=raw_file or original.get('raw_file')
    if raw_file:need(raw_sha256 is not None and path(raw_file).is_file(),'Explicit raw source needs existing file and SHA256')
    if candidate and path(candidate).is_file():
        ref=receipt(candidate,raw_sha256 if raw_file else original['raw_sha256'],16*1024**2)
        return parse_mapped(path(candidate).read_bytes()),dict(**ref,provider='OpenStreetMap contributors',license='ODbL-1.0',attribution_url='https://www.openstreetmap.org/copyright',coverage='Retained original bounded extract; may not cover the full imagery crop.'),None
    if not acquire:return [],None,'Original raw missing; optional acquisition disabled.'
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude'];t=scene['terrain'];radius=max(abs(t[k]) for k in ('west_m','east_m','south_m','north_m'))
    need(-85<=lat<=85 and -180<=lon<=180 and 1<=radius<=2000,'Mapped tree query exceeds bounded core')
    dy=radius/110000;dx=dy/math.cos(math.radians(lat));bbox=f'{lat-dy},{lon-dx},{lat+dy},{lon+dx}'
    query=f'[out:json][timeout:30];(node["natural"="tree"]({bbox});way["natural"="tree_row"]({bbox}););out meta geom;'
    url='https://overpass-api.de/api/interpreter?'+urllib.parse.urlencode(dict(data=query))
    try:
        request=urllib.request.Request(url,headers={'User-Agent':'TruthTracks/0.1 bounded mapped tree acquisition'})
        with urllib.request.urlopen(request,timeout=40) as response:raw=response.read(16*1024**2+1)
        need(0<len(raw)<=16*1024**2,'Mapped tree response exceeds16MiB');rows=parse_mapped(raw)
        source=folder/'source';source.mkdir();p=source/(hashlib.sha256(raw).hexdigest()+'.json');p.write_bytes(raw)
        return rows,dict(**receipt(p),provider='OpenStreetMap contributors',license='ODbL-1.0',attribution_url='https://www.openstreetmap.org/copyright',request_url=url,query=query,origin=scene['origin'],bbox_south_west_north_east=[lat-dy,lon-dx,lat+dy,lon+dx],fetched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),None
    except (OSError,ValueError,RuntimeError) as error:return [],None,str(error)


class Profiles:
    def __init__(self,file):
        self.spec,self.binding=read_json(file);need(self.spec['schema_version']==1 and self.spec['passed'] and self.spec['palette_mode']=='static_default','Unsupported crown profile')
        self.by_name={a['name']:a for a in self.spec['assets']};need(len(self.by_name)==len(self.spec['assets'])>=6,'Incomplete crown profiles')
        self.dependencies=[]
        for file_key,sha_key in [('native_selector_file','native_selector_sha256'),('runtime_geometry_file','runtime_geometry_sha256'),('context_renderer_file','context_renderer_sha256'),('native_height_proof_file','native_height_proof_sha256'),('warm_height_proof_file','warm_height_proof_sha256')]:
            self.dependencies.append(resolve_renderer_receipt(self.spec[file_key],self.spec[sha_key],receipt) if file_key=='context_renderer_file' else receipt(self.spec[file_key],self.spec[sha_key]))
        self.renderer_compatibility=[d for d in self.dependencies if d.get('reviewed_source_compatibility')]
        for a in self.by_name.values():
            self.dependencies.extend([receipt(a['package_file'],a['package_sha256']),receipt(a['fbx_file'],a['fbx_sha256']),receipt(a['prepared_manifest_file'],a['prepared_manifest_sha256'])])
            need(len(a['slabs'])==16 and .1<a['native_height_m']<=100 and abs(a['native_min_z_m'])<2,'Invalid native calibration')
            need(all(math.isfinite(v) and v>=0 for v in [s['radius_m'] for s in a['slabs']]),'Invalid source radius')
        need(self.spec.get('same_mesh_sway',{}).get('model')==MODEL,'Matching sway envelope profile required')
        self.padding=float(self.spec['envelope_padding_m']);need(.25<=self.padding<=1,'Insufficient/invalid envelope padding')

    def select(self,tree):
        height=tree['height_m'];name=('SM_FirA','SM_FirB')[tree['variant']] if tree['kind']=='conifer' else 'SM_BroadleafA'
        if tree['kind']=='conifer' and height<math.sqrt(self.by_name['SM_FirB']['native_height_m']*self.by_name['SM_FirYoungA']['native_height_m']):
            name=min(('SM_FirYoungA','SM_FirYoungB','SM_FirYoungC'),key=lambda n:abs(math.log(height/self.by_name[n]['native_height_m'])))
        if tree['kind']=='broadleaf' and tree.get('ecology_profile')=='low_latitude_temperate':
            name=min(('SM_BroadleafA','SM_WarmBroadleafA'),key=lambda n:abs(math.log(height/self.by_name[n]['native_height_m'])))
        need(name in self.by_name,'No selected source envelope');return self.by_name[name]

    def envelope(self,tree,ground,*,context=False):
        if tree.get('visual_form') in ('warm_needleleaf_wetland','open_evergreen_needleleaf') or (context and tree.get('ecology_profile')=='low_latitude_temperate'):
            # Existing special forms are retained; block additions conservatively
            # around them rather than inventing missing source-geometry proof.
            # Context warm meshes use a separate compiled package; do not claim
            # the core source slabs prove that package's exact crown shape.
            return np.array(expand_radially([[ground-.3,ground+tree['height_m']+.3,tree['height_m']+self.padding]],tree['height_m'])),None
        a=self.select(tree)
        def slabs(profile):
            scale=tree['height_m']/profile['native_height_m'];bottom=ground-.05-profile['native_min_z_m']*scale
            return np.array([[bottom+s['z_min_m']*scale-self.padding,bottom+s['z_max_m']*scale+self.padding,s['radius_m']*scale*tree['width_scale']+self.padding] for s in profile['slabs']])
        rows=slabs(a)
        if context and tree['kind']=='conifer':
            # TTLegacyContextTreeShapes is independent of the guarded core
            # flag. Cover its mature A/B shape too, without enabling an override.
            legacy=self.by_name[('SM_FirA','SM_FirB')[tree['variant']]]
            if legacy['name']!=a['name']:rows=np.concatenate([rows,slabs(legacy)])
        return np.asarray(expand_radially(rows,tree['height_m'])),a['name']


def envelope_overlap(first,second,distance):
    return bool(np.any((first[:,None,0]<=second[None,:,1])&(first[:,None,1]>=second[None,:,0])&(distance<first[:,None,2]+second[None,:,2])))


def context_neighbors(scene):
    """Match the actual native context selector/ground contract, read-only."""
    spec=scene.get('surroundings',{}).get('features')
    if not spec:return [],[]
    data,ref=read_json(spec['file'],spec['sha256']);origin=scene['origin'];land=scene['surroundings']['meshes']['land']
    need(spec['schema_version']==data['schema_version']==1 and data['display_only'] is True,'Invalid context feature schema')
    need(abs(data['latitude']-origin['latitude'])<=1e-8 and abs(data['longitude']-origin['longitude'])<=1e-8 and abs(data['origin_altitude_m']-origin['altitude_m'])<=1e-5,'Context origin differs')
    need(data['source']['land_mesh_sha256']==land['sha256'],'Context support mesh differs')
    dependencies=[ref,receipt(land['file'],land['sha256'])];trees=data['trees'];need(isinstance(trees,list) and len(trees)<=120000,'Invalid context tree count')
    for tree in trees:
        need(len(tree['position'])==3 and all(math.isfinite(v) and abs(v)<=50000 for v in tree['position']),'Invalid context tree position')
        need(tree['kind'] in ('conifer','broadleaf') and tree['variant'] in (0,1) and 1<=tree['height_m']<=100 and .2<=tree['width_scale']<=3,'Invalid context tree dimensions')
    return trees,dependencies



def context_building_polygons(scene):
    """Actual admitted context walls, including structures inside core terrain."""
    spec=scene.get('surroundings',{}).get('features')
    if not spec:return [],[]
    ref=receipt(spec['file'],spec['sha256'],48*1024**2);data=json.loads(path(ref['file']).read_bytes())
    origin=scene['origin'];land=scene['surroundings']['meshes']['land']
    need(spec['schema_version']==data['schema_version']==1 and data['display_only'] is True,'Invalid context building schema')
    need(abs(data['latitude']-origin['latitude'])<=1e-8 and abs(data['longitude']-origin['longitude'])<=1e-8 and abs(data['origin_altitude_m']-origin['altitude_m'])<=1e-5,'Context building origin differs')
    need(data['source']['land_mesh_sha256']==land['sha256'],'Context building support mesh differs')
    rows=data['buildings'];need(isinstance(rows,list) and len(rows)<=30000,'Invalid context building count')
    shapes=[]
    for row in rows:
        rings=row['wall_rings'];need(isinstance(rings,list) and 1<=len(rings)<=300,'Invalid context building rings')
        points=[np.asarray(ring,dtype=float) for ring in rings]
        need(all(p.ndim==2 and 3<=len(p)<=100000 and p.shape[1]==4 and np.isfinite(p).all() and np.max(np.abs(p))<=50000 for p in points),'Invalid context building wall coordinates')
        shape=Polygon(points[0][:,:2],[p[:,:2] for p in points[1:]])
        need(shape.is_valid and shape.area>0,'Invalid context building footprint')
        shapes.append(shape)
    return shapes,[ref,receipt(land['file'],land['sha256'])]


class Clearance:
    def __init__(self,scene,profiles,terrain_mode):
        self.scene=scene;self.profiles=profiles;self.terrain=render_terrain(scene);self.height=RenderedHeight(self.terrain,native=terrain_mode=='native')
        context_shapes,building_dependencies=context_building_polygons(scene);self.context_building_count=len(context_shapes)
        self.bounds=self.terrain;self.buildings=unary_union([Polygon(np.asarray(b['footprint'])[:,:2],[np.asarray(h)[:,:2] for h in b.get('footprint_holes',[])]) for b in scene['buildings']]+context_shapes)
        water=[Polygon(np.asarray(p)[:,:2]) for p in scene.get('coast',{}).get('water_polygons',[])]
        water.extend(Polygon(r['exterior'],r['holes']) for b in scene.get('inland_water',{}).get('bodies',[]) for r in b.get('regions',[]));self.water=unary_union(water)
        triangles=[]
        for name in ('asphalt','sidewalk','curbs'):
            m=scene.get('road_surfaces',{}).get(name,{})
            if m.get('vertices'):triangles.extend(np.asarray(m['vertices'],float)[np.asarray(m['triangles'],int).reshape(-1,3)])
        self.road_tri=np.asarray(triangles).reshape(-1,3,3);self.road_polys=shapely.polygons(self.road_tri[:,:,:2]) if len(self.road_tri) else np.empty(0,dtype=object)
        self.road_tree=shapely.STRtree(self.road_polys);self.road_zmin=self.road_tri[:,:,2].min(axis=1) if len(self.road_tri) else np.array([]);self.road_zmax=self.road_tri[:,:,2].max(axis=1) if len(self.road_tri) else np.array([])
        self.fallback_roads=unary_union([LineString(np.asarray(r['points'])[:,:2]).buffer(r.get('width_m',7.4)/2+2) for r in scene['roads']]) if not len(self.road_tri) else None
        self.wires=[];self.poles=[];poles={p['id']:p for p in scene.get('utilities',{}).get('poles',[])}
        for p in poles.values():self.poles.append(Point(p['position'][:2]).buffer(.14))
        for span in scene.get('utilities',{}).get('spans',[]):
            need(span['a'] in poles and span['b'] in poles,'Known power span has missing endpoint')
            pa,pb=poles[span['a']],poles[span['b']];xy=np.asarray([pa['position'][:2],pb['position'][:2]],float);z=terrain_heights(self.terrain,xy)+np.array([pa['height_m'],pb['height_m']])-.15
            aa=np.r_[xy[0],z[0]];bb=np.r_[xy[1],z[1]];delta=bb-aa;length=np.linalg.norm(delta);need(length>0,'Degenerate known power span');direction=delta[:2]/np.linalg.norm(delta[:2]);right=np.r_[-direction[1],direction[0],0.];steps=max(8,min(64,math.ceil(length/2)));cables=int(span['cables'])
            for cable in range(cables):
                q=np.linspace(0,1,steps+1);points=aa+q[:,None]*delta+right*(0 if cables==1 else (cable/(cables-1)-.5)*1.6);points[:,2]-=4*span['sag_m']*q*(1-q)
                for a,b in zip(points[:-1],points[1:]):self.wires.append((LineString([a[:2],b[:2]]),min(a[2],b[2])-1,max(a[2],b[2])+1))
        self.poles=unary_union(self.poles);core=scene['vegetation']['instances'];context,self.context_dependencies=context_neighbors(scene);self.context_dependencies.extend(r for r in building_dependencies if r not in self.context_dependencies);self.context_neighbor_count=len(context)
        self.old=core+context;self.old_xy=np.asarray([t['position'][:2] for t in self.old]).reshape(-1,2)
        old_heights=self.height.height(self.old_xy[:len(core)]) if core else []
        self.old_env=[profiles.envelope(t,float(h))[0] for t,h in zip(core,old_heights)]
        # Native context rendering uses the prepared P[2] support directly,
        # unlike core roots, which reconstruct the rendered core terrain.
        self.old_env.extend(profiles.envelope(t,float(t['position'][2]),context=True)[0] for t in context)
        self.old_tree=cKDTree(self.old_xy) if len(self.old) else None
        self.old_radius=max([x[:,2].max() for x in self.old_env],default=0);self.accepted=[]

    def check(self,tree):
        xy=np.asarray(tree['position'][:2],float);t=self.bounds
        if not (t['west_m']<=xy[0]<=t['east_m'] and t['south_m']<=xy[1]<=t['north_m']):return 'outside_rendered_core',None
        ground=float(self.height.height(xy[None,:])[0])
        if not math.isfinite(ground):return 'nonfinite_rendered_ground',None
        env,name=self.profiles.envelope(tree,ground);radius=float(env[:,2].max());point=Point(xy)
        if not self.buildings.is_empty and self.buildings.distance(point)<=radius:return 'building_envelope',None
        if not self.water.is_empty and self.water.distance(point)<=radius:return 'water_envelope',None
        if self.fallback_roads is not None and self.fallback_roads.distance(point)<=radius:return 'fallback_road_envelope',None
        ids=self.road_tree.query(point.buffer(radius))
        if len(ids):
            distances=shapely.distance(self.road_polys[ids],point)
            if np.any((env[:,None,0]<=self.road_zmax[ids][None,:]+.1)&(env[:,None,1]>=self.road_zmin[ids][None,:]-.1)&(env[:,None,2]>=distances[None,:])):return 'road_surface_envelope',None
        if not self.poles.is_empty and self.poles.distance(point)<=radius:return 'pole_envelope',None
        for line,low,high in self.wires:
            if np.any((env[:,0]<=high)&(env[:,1]>=low)&(env[:,2]>=line.distance(point))):return 'known_wire_envelope',None
        if self.old_tree:
            for i in self.old_tree.query_ball_point(xy,radius+self.old_radius):
                if envelope_overlap(env,self.old_env[i],float(np.linalg.norm(self.old_xy[i]-xy))):return 'existing_tree_envelope',None
        for other,other_env in self.accepted:
            if envelope_overlap(env,other_env,float(np.linalg.norm(np.asarray(other['position'][:2])-xy))):return 'new_tree_envelope',None
        return None,dict(ground_m=ground,selected_profile=name,slabs_m=env.tolist(),maximum_radius_m=radius,source_padding_m=self.profiles.padding,wind_padding_m=tip_bound_m(tree['height_m']),sway_model=MODEL)


def proposals(scene,mapped,seed):
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude'];canopy=CanopySampler(scene['canopy_evidence']) if scene.get('canopy_evidence') else None
    climate=ClimateSampler(scene['ecology']) if scene.get('ecology') else None;forest=ForestTypeSampler(scene['forest_type']) if scene.get('forest_type') else None
    ve=scene.get('vegetation_evidence');need(ve and ve.get('status')=='ready','Urban additions need independent vegetation evidence')
    r=receipt(ve['file'],ve['sha256'])
    with np.load(path(r['file']),allow_pickle=False) as d:
        red=d['red'].astype(float);nir=d['nir'].astype(float);ratio=np.divide(nir-red,nir+red,out=np.full_like(red,np.nan),where=d['valid']&(nir+red>0))
    raster=scene['landcover_raster'];receipt(raster['file'],raster['source']['sha256']);classes=np.asarray(Image.open(path(raster['file'])))
    candidates=[];held=Counter();rows=[m for m in mapped if m['type']=='node' and m.get('tags',{}).get('natural')=='tree'];held['retained_tree_rows_not_interpolated']=sum(m['type']=='way' for m in mapped)
    for m in rows:
        tags=m['tags']
        if tags.get('denotation')=='dead' or any(k.startswith(('disused:','removed:','demolished:')) for k in tags):held['mapped_dead_or_lifecycle']+=1;continue
        if tags.get('location') in ('roof','rooftop','underground','indoor') or tags.get('indoor','no')!='no':held['mapped_non_ground']+=1;continue
        east,north,_=local_point(m['lat'],m['lon'],lat,lon);candidates.append(dict(id='osm_tree_node_'+str(m['id']),xy=(east,north),lon=m['lon'],lat=m['lat'],tags=tags,mapped=True,source_id=m['id']))
    zone=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+zone;forward=Transformer.from_crs(4326,epsg,always_xy=True);back=Transformer.from_crs(epsg,4326,always_xy=True);center=forward.transform(lon,lat);radius=scene['radius_m']*1.3;spacing=float(scene['vegetation'].get('candidate_spacing_m',8));need(5<=spacing<=30,'Invalid shared tree spacing')
    for gx in range(math.floor((center[0]-radius)/spacing),math.ceil((center[0]+radius)/spacing)):
        for gy in range(math.floor((center[1]-radius)/spacing),math.ceil((center[1]+radius)/spacing)):
            cell=f'{epsg}:{gx}:{gy}:{seed}';rand=random.Random(int.from_bytes(hashlib.sha256(cell.encode()).digest()[:8],'big'));x=(gx+.5+rand.uniform(-.28,.28))*spacing;y=(gy+.5+rand.uniform(-.28,.28))*spacing;longitude,latitude=back.transform(x,y);east,north,_=local_point(latitude,longitude,lat,lon)
            candidates.append(dict(id='urban_chm_'+hashlib.sha256(cell.encode()).hexdigest()[:16],xy=(east,north),lon=longitude,lat=latitude,tags={},mapped=False))
    xy=np.asarray([c['xy'] for c in candidates]);green=local_sample(ratio,ve['extent_m'],xy);codes=local_sample(classes,raster,xy);out=[]
    for c,ndvi,cover in zip(candidates,green,codes):
        if not math.isfinite(ndvi) or ndvi<.2:held['NIR_missing_or_below_point2']+=1;continue
        h=canopy.at(c['lon'],c['lat']) if canopy else None
        if not c['mapped'] and (not math.isfinite(cover) or cover not in (30,50,60) or h is None or not math.isfinite(h) or h<3):held['unmapped_lacks_joint_support']+=1;continue
        code,evidence=climate.at(c['lon'],c['lat']) if climate else (0,'legacy_unconditioned');model=profile(code,c['lat'])
        if not model['trees']:model={**profile(27,c['lat']),'id':'mapped_or_canopy_supported_polar_override'}
        rand=rng_for(c['id'],seed);leaf=c['tags'].get('leaf_type');fraction=forest_conifer_fraction(forest.at(c['lon'],c['lat']),model['conifer_fraction']) if forest else model['conifer_fraction'];kind='broadleaf' if leaf=='broadleaved' else 'conifer' if leaf=='needleleaved' else 'conifer' if rand.random()<fraction else 'broadleaf'
        tagged=c['tags'].get('height','');match=re.fullmatch(r'\s*([0-9]+(?:\.[0-9]+)?)\s*(m|ft)?\s*',tagged);mapped_height=float(match.group(1))*(.3048 if match and match.group(2)=='ft' else 1) if match else None
        if mapped_height is not None and .2<=mapped_height<=100:height=mapped_height;source='OSM height tag; not independently field verified'
        elif h is not None and h>=3:height=min(100,h);source='CHMv2 predicted canopy top; observation date unresolved'
        else:height=rand.uniform(*model[kind+'_height_m']);source='Seeded biome functional height prior for positively mapped stem; not measured'
        tree=dict(id=c['id'],position=[*c['xy'],0.],kind=kind,variant=rand.randrange(2) if kind=='conifer' else 0,height_m=round(height,2),yaw_deg=round(rand.uniform(0,360),2),width_scale=round(rand.uniform(.8,1.15),3),climate_class=CODES[code],ecology_profile=model['id'],climate_evidence=evidence,height_source=source,source_canopy_height_m=h,
                  urban_canopy=dict(schema_version=1,support='mapped_stem_and_independent_NIR' if c['mapped'] else 'joint_predicted_canopy_and_NIR',source_id=c.get('source_id'),tags=c['tags'],worldcover_class=int(cover) if math.isfinite(cover) else None,nir_dn_ratio=float(ndvi),canopy_zero_or_low_disagreement=bool(c['mapped'] and h is not None and h<3),type_source='mapped leaf_type' if leaf in ('broadleaved','needleleaved') else 'functional biome/forest prior; not measured species'))
        out.append((0 if c['mapped'] else 1,tree))
    return [t for _,t in sorted(out,key=lambda x:(x[0],hashlib.sha256(x[1]['id'].encode()).digest()))],dict(held)


def prepare(scene_file,output_dir,profiles_file,*,seed=42,max_additions=512,terrain_mode='runtime',acquire_missing=False,raw_file=None,raw_sha256=None):
    need(isinstance(seed,int) and 0<=seed<2**32 and isinstance(max_additions,int) and 0<=max_additions<=512,'Invalid seed/addition cap');need(terrain_mode in ('runtime','native'),'Explicit supported terrain mode required')
    scene,source=read_json(scene_file);original_rows=copy.deepcopy(scene['vegetation']['instances']);folder=path(output_dir);need(not folder.exists(),'Fresh output folder required');need(folder.resolve().is_relative_to(ROOT),'Output resolves outside project');folder.mkdir(parents=True)
    profiles=Profiles(profiles_file);catalog_ref=receipt('data/assets/urban_canopy_sway_v1.json')
    need(profiles.spec['native_binder_recipe']['material_catalog']==catalog_ref,'Audited material binding differs from reviewed profile fork')
    catalog,_=read_json(catalog_ref['file'],catalog_ref['sha256']);need(catalog['passed'] is True,'Saved material graph audit required')
    mapped,mapped_ref,acquisition_error=mapped_source(scene,folder,acquire_missing,raw_file,raw_sha256)
    options,held=proposals(scene,mapped,seed);clearance=Clearance(scene,profiles,terrain_mode);additions=[];ids={t['id'] for t in scene['vegetation']['instances']};need(len(ids)==len(scene['vegetation']['instances']),'Existing tree IDs not unique')
    for tree in options:
        if len(additions)>=max_additions:held['addition_budget']=held.get('addition_budget',0)+1;continue
        if tree['id'] in ids:held['existing_id']=held.get('existing_id',0)+1;continue
        reason,binding=clearance.check(tree)
        if reason:held[reason]=held.get(reason,0)+1;continue
        tree['position'][2]=binding['ground_m'];tree['urban_canopy'].update(clearance=binding,mapped_source=mapped_ref if tree['urban_canopy']['support']=='mapped_stem_and_independent_NIR' else None)
        env=np.asarray(binding['slabs_m']);clearance.accepted.append((tree,env));additions.append(tree);ids.add(tree['id'])
    need(len(ids)<=100000,'Native core tree budget exceeded')
    scene['vegetation']['instances'].extend(additions)
    need(scene['vegetation']['instances'][:len(original_rows)]==original_rows,'Existing tree rows changed')
    dependencies=[receipt(ve['file'],ve['sha256']) for ve in [scene['vegetation_evidence'],scene.get('ecology'),scene.get('forest_type')] if ve]
    raster=scene['landcover_raster'];dependencies.append(receipt(raster['file'],raster['source']['sha256']))
    dependencies.extend(receipt(tile['file'],tile['sha256']) for tile in scene.get('canopy_evidence',{}).get('tiles',[]));dependencies.extend(clearance.context_dependencies)
    tool_sources=[receipt('tools/urban_tree_sway.py')]+[receipt('tools/'+name) for name in ('tree_renderer_receipts.py','ecology.py','grade_roads.py','prepare_scene.py','rendered_terrain_height.py','refine_terrain_surface.py','landscape_height_encoding.py')]
    meta=dict(schema_version=1,enabled=True,seed=seed,maximum_additions=max_additions,terrain_mode=terrain_mode,palette_mode='static_default',source_scene=source,profiles=profiles.binding,profile_dependencies=profiles.dependencies,input_evidence=dependencies,tool_sources=tool_sources,mapped_source=mapped_ref,acquisition_error=acquisition_error,existing_rows_preserved=len(original_rows),context_neighbor_count=clearance.context_neighbor_count,context_building_count=clearance.context_building_count,context_envelope_scope="Hashed context prepared-Z roots; shared default source slabs plus legacy mature-conifer union; separate warm/special context assets use conservative full-height cylinder, not exact compiled bounds.",additions=len(additions),support_counts=dict(Counter(t['urban_canopy']['support'] for t in additions)),held_counts=held,producer=receipt(__file__),limitations=['Opt-in core additions only; existing rows retained. Context unchanged.','Padded16-slab source-FBX envelopes with native height/pivot receipts, not an exact current compiled Nanite XYZ/GPU collision test. Same default static mesh geometry with proposed bounded material sway; no PVE/native-wind asset substitution. Bound audited clone materials; runtime GPU deformation and visual acceptance remain separate.','Building/water projections are conservatively infinite vertically. Roads use actual3D submitted triangles; missing meshes use full projected road exclusion. Known power cables use supplied static sag geometry plus1m vertical margin; not regulatory clearance or complete utility inventory.','Crowns must not overlap existing core, context or new padded envelopes. Context prepared-Z support and feature/landmesh SHA are bound; context mature legacy conifer shapes are also covered. Special existing forms lacking exact source profiles use a deliberately large full-height cylinder.','Mapped/NAIP/model observations can disagree or be stale. Species, crown dimensions, missing heights and seasonal state remain explicit visual priors.','Finite root heights reconstruct selected rendered LOD0 terrain mode; actual native root/mesh admission remains pending.'])
    meta['same_mesh_sway']=dict(schema_version=1,model=MODEL,strength_maximum=1.,tip_bound_m='min(0.12,0.008*height_m)',extra_radial_clearance=True,material_authoring_and_native_integration_pending=False,material_catalog=catalog_ref)
    if profiles.renderer_compatibility:meta['reviewed_renderer_compatibility']=profiles.renderer_compatibility
    scene['urban_canopy_generation']=meta;target=folder/'scene.json';target.write_text(json.dumps(scene,separators=(',',':'))+'\n',encoding='utf-8')
    report=dict(passed=True,scene=receipt(target),**meta);(folder/'preparation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');need(receipt(scene_file)==source,'Original scene changed during preparation');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene');p.add_argument('--output-dir',required=True);p.add_argument('--profiles',default='data/assets/vegetation/wall_appearance_v1_profiles/sway_v1.json');p.add_argument('--seed',type=int,default=42);p.add_argument('--max-additions',type=int,default=512);p.add_argument('--terrain-mode',choices=('runtime','native'),default='runtime');p.add_argument('--acquire-missing',action='store_true');p.add_argument('--raw-file');p.add_argument('--raw-sha256');a=p.parse_args()
    r=prepare(a.scene,a.output_dir,a.profiles,seed=a.seed,max_additions=a.max_additions,terrain_mode=a.terrain_mode,acquire_missing=a.acquire_missing,raw_file=a.raw_file,raw_sha256=a.raw_sha256)
    print(json.dumps({k:r[k] for k in ('passed','scene','existing_rows_preserved','additions','support_counts','held_counts','acquisition_error')}))
