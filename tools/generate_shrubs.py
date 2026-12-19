"""Evidence-constrained shrub proxies; positions/species/density are inferred."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from collections import Counter
import numpy as np
from PIL import Image
from pyproj import Transformer
import shapely
from rasterio.features import shapes
from rasterio.transform import from_bounds
from ecology import ClimateSampler,CODES
from prepare_scene import local_point
from prepare_surface_mask import ground_exclusions
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights

ROOT=Path(__file__).resolve().parents[1]

def allowed_ground(scene,classes):
    cover=scene['landcover_raster'];mask=(np.asarray(classes)==20).astype('uint8')
    transform=from_bounds(cover['west_m'],cover['south_m'],cover['east_m'],cover['north_m'],mask.shape[1],mask.shape[0])
    polygons=[shapely.geometry.shape(g) for g,value in shapes(mask,mask=mask.astype(bool),transform=transform) if value==1]
    explicit=[]
    for item in scene.get('landcover',[]):
        if item.get('tags',{}).get('natural')=='scrub':
            polygon=shapely.Polygon([p[:2] for p in item['footprint']])
            if not polygon.is_valid:raise ValueError('Invalid mapped scrub polygon')
            explicit.append(polygon)
    return shapely.union_all(polygons+explicit),shapely.union_all(explicit)

def generate(scene,classes,catalog,climate=None,natural=None,seed=113,spacing=3.):
    if not math.isfinite(spacing) or not 2<=spacing<=8:raise ValueError('Shrub spacing must be 2–8 m')
    allowed,mapped=allowed_ground(scene,classes)
    blocked=shapely.union_all(ground_exclusions(scene))
    # Avoid placing woody stems through existing tree trunks. Crowns may overlap.
    trees=[shapely.Point(t['position'][:2]).buffer(.3) for t in scene.get('vegetation',{}).get('instances',[])]
    blocked=shapely.union_all([blocked,*trees]);shapely.prepare(blocked);shapely.prepare(allowed);shapely.prepare(mapped)
    terrain=scene['terrain'];surface=render_terrain(scene);surface['heights_m']=np.asarray(surface['heights_m'])
    bounds=shapely.box(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'])
    lat,lon=[scene['origin'][k] for k in ('latitude','longitude')]
    zone=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+zone
    to_utm=Transformer.from_crs(4326,epsg,always_xy=True);to_geo=Transformer.from_crs(epsg,4326,always_xy=True)
    cx,cy=to_utm.transform(lon,lat);radius=scene['radius_m']*1.3
    if radius>1040:raise ValueError('Shrub core extent exceeds preparation budget')  # 1.3 x prepare_location MAX_RADIUS_M (795 m)
    instances=[];reasons=Counter();profiles=Counter()
    offsets=np.vstack([[0,0],np.column_stack([np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)])])
    for gx in range(math.floor((cx-radius)/spacing),math.ceil((cx+radius)/spacing)):
        for gy in range(math.floor((cy-radius)/spacing),math.ceil((cy+radius)/spacing)):
            cell=f'shrub:{epsg}:{gx}:{gy}:{seed}';digest=hashlib.sha256(cell.encode()).digest()
            rng=random.Random(int.from_bytes(digest[:8],'big'))
            longitude,latitude=to_geo.transform((gx+.5+rng.uniform(-.25,.25))*spacing,(gy+.5+rng.uniform(-.25,.25))*spacing)
            east,north,_=local_point(latitude,longitude,lat,lon);point=shapely.Point(east,north)
            if not allowed.covers(point):continue
            if rng.random()>.8:reasons['inferred_gaps']+=1;continue
            code,evidence=climate.at(longitude,latitude) if climate else (0,'unconditioned')
            cold=code in (19,20,23,24,27,28,29,30)
            small=rng.random()<(.65 if cold else .18)
            variant=rng.randrange(4)+(4 if small else 0);asset=catalog[variant]
            scale=rng.uniform(.8,1.35)*(.75 if cold and not small else 1.)
            footprint=asset['footprint_radius_m']*scale+.05 # Maximum shader wind.
            disk=point.buffer(footprint,quad_segs=16)
            if not bounds.covers(disk) or not allowed.covers(disk):reasons['coverage_edge']+=1;continue
            if blocked.intersects(disk):reasons['mapped_obstacle']+=1;continue
            probes=np.array([east,north])+offsets*footprint
            if natural is not None:
                h,w=natural.shape[:2];extent=scene['ground_materials']['extent_m']
                x=np.floor((probes[:,0]-extent['west_m'])/(extent['east_m']-extent['west_m'])*w).astype(int)
                y=np.floor((extent['north_m']-probes[:,1])/(extent['north_m']-extent['south_m'])*h).astype(int)
                if np.any(x<0) or np.any(x>=w) or np.any(y<0) or np.any(y>=h):reasons['natural_edge']+=1;continue
                if (natural[y,x,:2].astype(int).sum(axis=1)>25).any():reasons['rock_or_snow']+=1;continue
            heights=terrain_heights(surface,probes)
            # Bounded relief near the woody base; not a botanical slope limit.
            near=np.array([east,north])+offsets*.15
            if np.ptp(terrain_heights(surface,near))>.12:reasons['base_relief']+=1;continue
            if np.ptp(heights)>footprint*1.4:reasons['steep_ground']+=1;continue
            profile='cold_low_stature_proxy' if cold else 'mixed_shrub_proxy';profiles[profile]+=1
            instances.append({'id':'shrub_'+digest.hex()[:16],'position_enu_m':[east,north,float(heights[0])],
                'variant':variant,'scale':scale,'height_m':asset['height_m']*scale,'yaw_deg':rng.uniform(0,360),
                'wind_phase':rng.random(),'footprint_radius_m':footprint,'evidence':'osm_scrub' if mapped.covers(disk) else 'worldcover_20',
                'climate_class':CODES[code],'climate_evidence':evidence,'profile':profile})
            if len(instances)>30000:raise ValueError('Shrub instance budget exceeded')
    layer={'schema_version':1,'seed':seed,'candidate_spacing_m':spacing,'instances':instances,'rejections':dict(reasons),'profile_counts':dict(profiles),
        'landcover_source':scene['landcover_raster']['source'],'climate_source':scene.get('ecology'),
        'source_osm_sha256':scene['source']['raw_sha256'],'source_natural_mask_sha256':scene.get('ground_materials',{}).get('natural_surfaces',{}).get('sha256'),
        'placement':'UTM-anchored jittered candidates within WorldCover 20 or mapped OSM natural=scrub; full bounds/obstacle clearance, nine rock/snow and terrain probes',
        'scope':'Inferred low woody cover using two CC0 shape families, not surveyed plants, species, density, phenology or physical wind. Core area only; no inferred forest understory.'}
    if instances:
        inspectable=[i for i in instances if i['height_m']>=.7] or instances
        item=min(inspectable,key=lambda p:sum(c*c for c in p['position_enu_m'][:2]))
        e,n,z=item['position_enu_m'];distance=max(3.,item['height_m']*3)
        xy=np.array([[e-distance,n-distance]])
        camera_z=max(z+item['height_m']*.7,float(terrain_heights(surface,xy)[0])+1.6)
        layer['inspection']={'id':item['id'],'camera_enu_m':[float(xy[0,0]),float(xy[0,1]),camera_z],'look_at_enu_m':[e,n,z+item['height_m']*.5]}
    return layer

def prepare(path,output=None):
    scene=json.loads(path.read_text());raster=scene['landcover_raster'];payload=(ROOT/raster['file']).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=raster['source']['sha256']:raise ValueError('Shrub landcover hash mismatch')
    catalog_path=ROOT/'data/assets/shrub_catalog.json';catalog=json.loads(catalog_path.read_text())
    natural_spec=scene.get('ground_materials',{}).get('natural_surfaces');natural=None
    if natural_spec:
        target=ROOT/natural_spec['mask_file']
        if hashlib.sha256(target.read_bytes()).hexdigest()!=natural_spec['sha256']:raise ValueError('Shrub natural mask hash mismatch')
        natural=np.asarray(Image.open(target).convert('RGBA'))
    scene['shrubs']=generate(scene,Image.open(ROOT/raster['file']),catalog,ClimateSampler(scene['ecology']) if scene.get('ecology') else None,natural)
    scene['shrubs']['asset_catalog_sha256']=hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    (output or path).write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({'scene':scene['name'],'instances':len(scene['shrubs']['instances']),'profiles':scene['shrubs']['profile_counts'],'rejections':scene['shrubs']['rejections']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();prepare(a.scene,a.output)
