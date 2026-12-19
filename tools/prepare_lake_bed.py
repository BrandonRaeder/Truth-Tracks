"""Opt-in synthetic lake basin where the DEM contains only surface fill.

This is generated scene geometry, never a measured depth product. Original
terrain and water polygons/levels remain intact; a separate render override
replaces only mapped, near-level fill. Known lower beds and high land remain.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from prepare_lake_wetness import water_digest
from prepare_surface_mask import ground_exclusions
from lake_bed_signature import geometry_digest,override_digest


def prepare(scene):
    if not scene.get('inland_water',{}).get('bodies'):
        scene.pop('inland_bathymetry',None);return scene
    t=scene['terrain'];layer=scene['inland_water'];w,h=t['width'],t['height']
    z=np.asarray(t['heights_m']).reshape(h,w);digest=hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()
    if not np.isfinite(z).all() or digest!=layer['source_dem_sha256']:raise ValueError('Source DEM changed')
    bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    protected=shapely.union_all(ground_exclusions({**scene,'inland_water':{},'coast':{},'landcover':[]}))
    # Keep neighbouring source cells around built features unchanged too.
    diagonal=np.hypot((t['east_m']-t['west_m'])/(w-1),(t['north_m']-t['south_m'])/(h-1))
    protected=protected.buffer(diagonal)
    xs=np.linspace(t['west_m'],t['east_m'],w);ys=np.linspace(t['north_m'],t['south_m'],h)
    changes={};bodies=[]
    for body in layer['bodies']:
        water=shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for r in body['regions']])
        shore=water.boundary.difference(bounds.boundary.buffer(.001))
        if shore.is_empty:raise ValueError('No mapped shore to constrain basin prior')
        count=0;max_depth=0.
        for row,y in enumerate(ys):
            inside=shapely.contains_xy(water,xs,np.full(w,y))
            ids=np.flatnonzero(inside & (np.abs(z[row]-body['estimated_level_local_m'])<=.10))
            if not len(ids):continue
            points=shapely.points(xs[ids],np.full(len(ids),y));allowed=~shapely.intersects(points,protected)
            ids=ids[allowed];points=points[allowed]
            distance=shapely.distance(points,shore)
            # Smooth bounded profile: near-bank grade 1:2, asymptotic 6m
            # depth. These are explicit, uncalibrated shape priors.
            depth=6*np.tanh(distance*.5/6)
            for col,d in zip(ids,depth):
                if d<=1e-6:continue
                changes[row*w+int(col)]=round(float(z[row,col]-d),7);count+=1;max_depth=max(max_depth,float(d))
        bodies.append({'id':body['id'],'changed_nodes':count,'maximum_lowering_m':max_depth})
    overrides=sorted(map(list,changes.items()))
    scene['inland_bathymetry']={'schema_version':1,'status':'synthetic_unmeasured','vertex_overrides':overrides,
        'sha256':hashlib.sha256(json.dumps(overrides,separators=(',',':')).encode()).hexdigest(),
        'source_dem_sha256':digest,'source_water_sha256':water_digest(layer['bodies']),
        'source_geometry_sha256':geometry_digest(scene),'overrides_binary_sha256':override_digest(overrides),
        'profile':{'maximum_lowering_m':6.,'near_bank_grade':.5,'equation':'lowering = 6 * tanh(shore_distance_m * 0.5 / 6)',
                   'eligible_source_fill_tolerance_m':.10,'artificial_scene_boundary_is_shore':False},'bodies':bodies,
        'limitations':['Synthetic basin depth and slope, not surveyed bathymetry or a navigational depth estimate',
                      'Only near-level source fill inside mapped standing water is lowered; known lower bed samples, islands and built surfaces remain unchanged',
                      'No sediment transport, geological basin reconstruction, vessel clearance or depth-coupled wave physics',
                      'Aerial water colour is not used to infer depth; source elevation and mapped water geometry are retained separately']}
    # Full derived basin is retained, so no cutout edge or empty underside is
    # exposed through transparent lake water. Source heights remain untouched.
    layer['terrain_node_holes'].update(runs=[],sha256=hashlib.sha256(b'[]').hexdigest(),
        policy='Full terrain retained with explicit synthetic inland_bathymetry overrides; no empty lake cutout')
    layer['terrain_node_holes'].pop('visibility_guard_m',None)
    scene.pop('lake_wetness',None)
    return scene


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    s=prepare(json.loads(a.scene.read_text()));a.output.write_text(json.dumps(s,separators=(',',':')))
    print(json.dumps({k:v for k,v in s.get('inland_bathymetry',{'status':'no mapped standing water'}).items() if k!='vertex_overrides'},indent=2))
