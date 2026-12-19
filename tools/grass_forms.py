"""Bounded categorical plant-form priors; never a local species inventory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import Polygon
from ecology import ClimateSampler
from grass_coverage import compose

ROOT=Path(__file__).resolve().parents[1]
COLD={10,13,16,19,20,23,24,27,28,29,30}
FORMS={0:'legacy generic fallback',1:'fine managed or urban grass prior',2:'low cold-climate graminoid prior',3:'meadow or bunch-grass prior',4:'herbaceous wetland graminoid prior'}
def prepare(scene,root=ROOT):
    ground=scene.get('ground_materials');cover=scene.get('landcover_raster')
    if not ground or not cover:return None
    def verified(file,digest):
        path=root/file;assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Grass forms source hash mismatch'
        return np.asarray(Image.open(path))
    base=verified(ground['mask_file'],ground['mask_sha256']);natural=ground.get('natural_surfaces')
    resolved=compose(base,verified(natural['mask_file'],natural['sha256']) if natural else None)
    classes=verified(cover['file'],cover['source']['sha256']);extent=ground['extent_m']
    w=min(512,math.ceil((extent['east_m']-extent['west_m'])/2));h=min(512,math.ceil((extent['north_m']-extent['south_m'])/2))
    east=extent['west_m']+(np.arange(w)+.5)/w*(extent['east_m']-extent['west_m'])
    north=extent['north_m']-(np.arange(h)+.5)/h*(extent['north_m']-extent['south_m'])
    x=np.floor((east-cover['west_m'])/(cover['east_m']-cover['west_m'])*classes.shape[1]).astype(int)
    y=np.floor((cover['north_m']-north)/(cover['north_m']-cover['south_m'])*classes.shape[0]).astype(int)
    inside=(x[None,:]>=0)&(x[None,:]<classes.shape[1])&(y[:,None]>=0)&(y[:,None]<classes.shape[0])
    cover_grid=np.where(inside,classes[np.clip(y,0,classes.shape[0]-1)[:,None],np.clip(x,0,classes.shape[1]-1)[None,:]],0)
    climate=ClimateSampler(scene['ecology']) if scene.get('ecology') else None
    latitude=scene['origin']['latitude'];longitude=scene['origin']['longitude']
    # Invert the same local tangent approximation used for scene ENU positions.
    phi=math.radians(latitude);den=1-6.69437999014e-3*math.sin(phi)**2
    meridian=6378137*(1-6.69437999014e-3)/den**1.5;prime=6378137/math.sqrt(den)
    lats=latitude+north/meridian*180/math.pi;lons=longitude+east/(prime*math.cos(phi))*180/math.pi
    codes=np.zeros((h,w),dtype=np.uint8);evidence=np.zeros((h,w),dtype=np.uint8)
    if climate:
        for j,lat in enumerate(lats):
            for i,lon in enumerate(lons):
                code,reason=climate.at(float(lon),float(lat));codes[j,i]=code
                evidence[j,i]={'unresolved':0,'native_cell':1,'nearest_land_cell_within_2km':2}[reason]
    form=np.zeros((h,w),dtype=np.uint8)
    form[cover_grid==30]=3;form[(cover_grid==30)&np.isin(codes,list(COLD))]=2
    form[cover_grid==50]=1
    form[cover_grid==90]=4
    # Explicit managed-grass tags are narrower evidence than a generic park.
    shapes=[]
    for item in scene.get('landcover',[]):
        tags=item.get('tags',{});value=1 if tags.get('landuse') in ('grass','village_green') else 4 if tags.get('landuse')=='meadow' or tags.get('natural')=='grassland' else 0
        if tags.get('natural')=='wetland' and tags.get('wetland') in ('marsh','reedbed','saltmarsh','wet_meadow'):value=5
        if value:shapes.append((Polygon([p[:2] for p in item['footprint']]),value))
    if shapes:
        shapes.sort(key=lambda x:x[1]==1)
        mapped=rasterize(shapes,out_shape=(h,w),transform=from_bounds(extent['west_m'],extent['south_m'],extent['east_m'],extent['north_m'],w,h),fill=0,dtype='uint8')
        form[mapped==4]=np.where(np.isin(codes[mapped==4],list(COLD)),2,3);form[mapped==1]=1;form[mapped==5]=4
    support=np.asarray(Image.fromarray(resolved).resize((w,h),Image.Resampling.BOX))>=8
    form[~support]=0
    rgba=np.stack((form,codes,evidence,np.full_like(form,255)),axis=2)
    path=root/'data/rasters'/('grass_forms_'+hashlib.sha256(rgba.tobytes()).hexdigest()[:16]+'.png');Image.fromarray(rgba).save(path)
    result={'schema_version':2,'file':path.relative_to(root).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'width':w,'height':h,'extent_m':extent.copy(),'source_mask_sha256':ground['mask_sha256'],
        'source_landcover_sha256':cover['source']['sha256'],'source_osm_sha256':scene['source']['raw_sha256'],
        'forms':FORMS,'pixels_by_form':{str(k):int((form==k).sum()) for k in FORMS},
        'channels':{'r':'categorical form 0..4; nearest-cell sampling','g':'Koppen-Geiger class 0..30','b':'climate evidence: 0 unresolved, 1 native cell, 2 nearest land within 2 km','a':'255'},
        'model':'functional_grass_forms_v2','limitations':'Heuristic forms, not species, mowing schedule, measured height or biomass. Climate cells and 10 m cover cannot resolve microhabitat. Generic parks are not assumed mown. Wetland form is an artistic graminoid proxy, not measured plants or evidence of current inundation.'}
    if natural:result['source_natural_mask_sha256']=natural['sha256']
    if climate:result['source_climate_sha256']=scene['ecology']['sha256']
    ground['grass_forms']=result;return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=json.loads(a.scene.read_text());result=prepare(scene);a.output.write_text(json.dumps(scene,separators=(',',':')));print(json.dumps(result,indent=2))
