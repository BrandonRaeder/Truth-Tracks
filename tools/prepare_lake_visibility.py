"""Keep terrain visibility cutouts strictly underneath mapped lake meshes.

Binary node masks interpolate across cells; testing only a node against the
water polygon can cut dry land outside that polygon. Native resampling adds
another half source-cell diagonal of uncertainty. Erode by a support bound,
without changing the water domain, level, source elevations or bathymetry.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import shapely
from prepare_inland_water import runs


def guard_distance(t):
    dx=(t['east_m']-t['west_m'])/(t['width']-1);dy=(t['north_m']-t['south_m'])/(t['height']-1)
    native_quads=63*max(1,min(32,math.ceil((max(t['width'],t['height'])-1)/63)))
    native_diagonal=math.hypot(t['east_m']-t['west_m'],t['north_m']-t['south_m'])/native_quads
    source_diagonal=math.hypot(dx,dy)
    return max(source_diagonal,.5*source_diagonal+native_diagonal)+.001


def prepare(scene):
    t=scene['terrain'];layer=scene['inland_water'];w,h=t['width'],t['height'];guard=guard_distance(t)
    z=np.asarray(t['heights_m']).reshape(h,w)
    if not np.isfinite(z).all() or hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()!=layer['source_dem_sha256']:raise ValueError('Inland source DEM changed')
    holes=np.zeros((h,w),bool);xs=np.linspace(t['west_m'],t['east_m'],w);ys=np.linspace(t['north_m'],t['south_m'],h)
    for body in layer['bodies']:
        water=shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for r in body['regions']])
        for row,y in enumerate(ys):
            points=shapely.points(xs,np.full(w,y))
            # Distance to the exact boundary avoids polygon-buffer arc
            # approximation weakening the declared conservative support bound.
            inside=shapely.contains_xy(water,xs,np.full(w,y))
            ids=np.flatnonzero(inside & (np.abs(z[row]-body['estimated_level_local_m'])<=.10))
            if len(ids):holes[row,ids]|=shapely.distance(points[ids],water.boundary)>=guard
    payload=runs(holes)
    layer['terrain_node_holes'].update(runs=payload,sha256=hashlib.sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest(),
        visibility_guard_m=guard,
        policy='All incident runtime and nearest-resampled native LOD0 cells remain under water; guard=max(source cell diagonal, half source diagonal + native cell diagonal) + 1mm',
        limitation='Retained source DEM water-fill at the boundary is not measured bathymetry; water rendering remains 4cm above the estimated level')
    return scene


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=prepare(json.loads(a.scene.read_text()));a.output.write_text(json.dumps(scene,separators=(',',':')))
    holes=scene['inland_water']['terrain_node_holes'];print(json.dumps({k:v for k,v in holes.items() if k!='runs'},indent=2));print('hidden_nodes',sum(n for _,n in holes['runs']))
