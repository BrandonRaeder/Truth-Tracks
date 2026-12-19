"""Explicit, inferred functional vegetation profiles conditioned on climate.

These broad priors are not measured species proportions. The small functional
shape library remains a visual limitation, particularly for rainforest structure.
"""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from pyproj import Transformer

ROOT=Path(__file__).resolve().parents[1]
CODES=['unknown','Af','Am','Aw','BWh','BWk','BSh','BSk','Csa','Csb','Csc','Cwa','Cwb','Cwc',
       'Cfa','Cfb','Cfc','Dsa','Dsb','Dsc','Dsd','Dwa','Dwb','Dwc','Dwd','Dfa','Dfb','Dfc','Dfd','ET','EF']


class ForestTypeSampler:
    def __init__(self,reference):
        path=(ROOT/reference['file']).resolve()
        if not path.is_relative_to(ROOT/'data/ecology'):raise ValueError('Forest type must be a local ecology product')
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=reference['sha256']:raise ValueError('Forest-type crop hash mismatch')
        grid=json.loads(payload)['grid'];self.bounds=grid['bounds_lon_lat'];self.values=np.asarray(grid['classes'])
        if self.values.shape!=(grid['height'],grid['width']) or not np.isin(self.values,[0,1,2,3,4,5,255]).all():raise ValueError('Invalid forest-type crop')
        w,s,e,n=self.bounds
        if not all(map(math.isfinite,self.bounds)) or not w<e or not s<n or min(self.values.shape)<1:raise ValueError('Invalid forest-type bounds')
    def at(self,lon,lat):
        w,s,e,n=self.bounds
        if not w<=lon<e or not s<lat<=n:return 255
        return int(self.values[min(self.values.shape[0]-1,int((n-lat)/(n-s)*self.values.shape[0])),min(self.values.shape[1]-1,int((lon-w)/(e-w)*self.values.shape[1]))])


def forest_conifer_fraction(code,climate_fraction):
    if code in (1,3):return 1.
    if code in (2,4):return 0.
    if code in (0,5,255):return climate_fraction
    raise ValueError('Invalid forest-type code')


class CanopySampler:
    def __init__(self,reference):
        self.tiles=[];self.transformer=Transformer.from_crs(4326,3857,always_xy=True)
        for item in reference.get('tiles',[]):
            path=(ROOT/item['file']).resolve()
            if not path.is_relative_to(ROOT/'data/ecology'):raise ValueError('Canopy crop outside ecology products')
            payload=path.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=item['sha256']:raise ValueError('Canopy crop hash mismatch')
            with np.load(path,allow_pickle=False) as data:height=data['height_m'].copy();valid=data['valid'].copy()
            if list(height.shape)!=item['shape'] or valid.shape!=height.shape:raise ValueError('Canopy crop shape mismatch')
            self.tiles.append((item['transform'],height,valid))
    def at(self,lon,lat):
        x,y=self.transformer.transform(lon,lat)
        for transform,height,valid in self.tiles:
            a,b,c,d,e,f=transform
            if b or d or a<=0 or e>=0:raise ValueError('Unsupported canopy transform')
            col=math.floor((x-c)/a);row=math.floor((y-f)/e)
            if 0<=row<height.shape[0] and 0<=col<height.shape[1] and valid[row,col]:return float(height[row,col])
        return None


class ClimateSampler:
    def __init__(self,reference):
        path=(ROOT/reference['file']).resolve()
        if not path.is_relative_to(ROOT/'data/ecology'):raise ValueError('Climate crop must be a local ecology product')
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=reference['sha256']:raise ValueError('Climate crop hash mismatch')
        data=json.loads(payload);grid=data['grid'];self.bounds=grid['bounds_lon_lat'];self.values=np.array(grid['classes'])
        if self.values.shape!=(grid['height'],grid['width']) or not np.isin(self.values,range(31)).all():raise ValueError('Invalid climate class grid')
        w,s,e,n=self.bounds
        self.dx=(e-w)/grid['width'];self.dy=(n-s)/grid['height']
        if not math.isclose(self.dx,1/120,abs_tol=1e-8) or not math.isclose(self.dy,1/120,abs_tol=1e-8):raise ValueError('Invalid climate crop resolution')
        rows,cols=np.nonzero(self.values)
        self.valid_lon=w+(cols+.5)*self.dx;self.valid_lat=n-(rows+.5)*self.dy;self.valid_codes=self.values[rows,cols]
    def at(self,lon,lat):
        w,s,e,n=self.bounds
        if not w<=lon<e or not s<lat<=n:raise ValueError('Vegetation lies outside prepared climate coverage')
        row=min(self.values.shape[0]-1,int((n-lat)/self.dy));col=min(self.values.shape[1]-1,int((lon-w)/self.dx))
        code=int(self.values[row,col])
        if code:return code,'native_cell'
        # A coarse climate land mask can omit narrow coastal land. Record the
        # nearest terrestrial climate cell, never silently interpolate classes.
        distance=np.hypot((self.valid_lon-lon)*111320*math.cos(math.radians(lat)),(self.valid_lat-lat)*110574)
        if len(distance) and distance.min()<=2000:return int(self.valid_codes[distance.argmin()]),'nearest_land_cell_within_2km'
        return 0,'unresolved'


def profile(code,latitude):
    if code in (29,30):return {'id':'polar_no_inferred_trees','conifer_fraction':0,'trees':False}
    if code in (1,2):kind='humid_tropical';fraction=0.;conifer=(12,25);broadleaf=(10,25)
    elif code in (3,4,6):kind='warm_seasonal_or_arid';fraction=0.;conifer=(8,18);broadleaf=(4,12)
    elif code in (5,7):kind='cool_arid';fraction=.15;conifer=(8,18);broadleaf=(5,12)
    elif code in (19,20,23,24,27,28):kind='cold_short_summer';fraction=.8;conifer=(7,20);broadleaf=(4,10)
    elif code in (10,13,16):kind='cool_short_summer';fraction=.55;conifer=(8,20);broadleaf=(4,10)
    elif code in (8,9,11,12,14,15) and abs(latitude)<23.5:
        kind='low_latitude_temperate';fraction=.05;conifer=(9,20);broadleaf=(6,18)
    elif code in (8,9,11,12,14,15):kind='temperate';fraction=.3;conifer=(10,25);broadleaf=(5,16)
    elif 17<=code<=28:kind='continental';fraction=.5;conifer=(10,25);broadleaf=(5,16)
    elif code==0:kind='unresolved_legacy_fallback';fraction=.4;conifer=(12,25);broadleaf=(4.5,10)
    else:raise ValueError('Unknown climate code')
    return {'id':kind,'conifer_fraction':fraction,'trees':True,'conifer_height_m':conifer,'broadleaf_height_m':broadleaf}
