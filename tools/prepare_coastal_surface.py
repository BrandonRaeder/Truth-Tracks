"""Retain mapped intertidal ground and allow water to intersect mapped beaches.

This is a render domain, not a flood or sediment-transport simulation. Original
OSM coastlines and all measured/derived terrain heights remain unchanged.
"""
import argparse
import json
from pathlib import Path
import shapely
import numpy as np
from shapely.geometry.polygon import orient
from enrich_geography import parts,ring
from generate_water_surfaces import surfaces

def domains(scene):
    c=scene['coast'];regions=c.get('water_regions',[{'exterior':p,'holes':[]} for p in c['water_polygons']])
    water=shapely.union_all([shapely.Polygon([p[:2] for p in r['exterior']],[[p[:2] for p in h] for h in r['holes']]) for r in regions])
    t=scene['terrain'];bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    beaches=[];features=[]
    for item in scene.get('landcover',[]):
        tags=item.get('tags',{})
        if tags.get('natural') not in ('beach','sand','shoal') and tags.get('wetland')!='tidalflat':continue
        polygon=shapely.Polygon([p[:2] for p in item['footprint']])
        if not polygon.is_valid:raise ValueError('Invalid mapped coastal cover')
        # Require actual contact, not merely proximity across a barrier/road.
        if polygon.intersects(water):beaches.append(polygon.intersection(bounds));features.append({'id':item['id'],'tags':tags})
    beach=shapely.union_all(beaches)
    # The domain may cover the mapped natural shore but must not be extended
    # by this adapter into building footprints or mapped driving surfaces.
    protected=shapely.union_all([shapely.Polygon([p[:2] for p in b['footprint']]).buffer(.5) for b in scene.get('buildings',[])]+
                              [shapely.LineString([p[:2] for p in r['points']]).buffer(r['width_m']/2+2) for r in scene.get('roads',[])])
    extension=beach.difference(water).difference(protected)
    domain=water.union(extension).intersection(bounds)
    # Preserve the previously removed boundary strip, closing the gap between
    # original coast triangles and inset bathymetry. Offshore measured ground
    # is retained separately by the bathymetry layer's four-corner coverage.
    shoreline=water.boundary.difference(bounds.boundary.buffer(.001))
    retained=domain.intersection(shoreline.buffer(8).union(beach))
    return water,domain,retained,bounds,features

def prepare(scene):
    if scene.get('coast',{}).get('status')!='resolved':return scene
    if not scene.get('terrain_bathymetry',{}).get('vertex_overrides'):
        scene['coastal_surface_status']={'status':'requires_bathymetry','reason':'Intertidal support must not be inferred from terrestrial sea-fill alone'}
        return scene
    water,domain,retained,bounds,features=domains(scene)
    # Serialize on one precision grid before extracting rings. Rounding ring
    # coordinates independently can collapse thin slivers into self-overlaps.
    domain=shapely.set_precision(domain,.0001)
    land=shapely.set_precision(shapely.difference(bounds,domain),.0001)
    retained=shapely.set_precision(retained,.0001)
    regions=[{'exterior':ring(orient(p,1)),'holes':[[[round(x,4),round(y,4),0] for x,y in list(h.coords)[:-1]] for h in orient(p,1).interiors]} for p in parts(domain,'Polygon')]
    scene['coastal_surface']={'schema_version':1,'water_regions':regions,'land_polygons':[ring(orient(p,1)) for p in parts(land,'Polygon')],
        'retained_terrain_regions':[{'exterior':ring(orient(p,1)),'holes':[[[round(x,4),round(y,4),0] for x,y in list(h.coords)[:-1]] for h in orient(p,1).interiors]} for p in parts(retained,'Polygon')],
        'mapped_features':features,'water_extension_area_m2':domain.difference(water).area,'retained_boundary_strip_m':8,
        'source':'Existing OSM coastal cover and unchanged source/derived terrain; no hand-authored location geometry',
        'limitations':'Surface intersection within mapped natural coastal cover only. No flood propagation, wave runup, erosion, drainage or local sediment survey. Terrestrial DEM and historical bathymetry remain separate evidence.'}
    for points in scene['coastal_surface']['land_polygons']:
        if not shapely.Polygon([p[:2] for p in points]).is_valid:raise ValueError('Invalid serialized native coast boundary')
    shore=shapely.line_merge(water.boundary.difference(bounds.boundary.buffer(.001)))
    mapped=[shapely.Polygon([p[:2] for p in item['footprint']]) for item in scene.get('landcover',[]) if any(f['id']==item['id'] for f in features)]
    if mapped:
        focus=shapely.union_all(mapped).representative_point()
        lines=[line for line in parts(shore,'LineString') if line.length>10]
        if lines:
            line=min(lines,key=lambda l:l.distance(focus));along=np.clip(line.project(focus),2,line.length-2)
            p=np.asarray(line.interpolate(along).coords)[0];d=np.asarray(line.interpolate(along+1).coords)[0]-np.asarray(line.interpolate(along-1).coords)[0]
            normal=np.array([-d[1],d[0]])/np.linalg.norm(d)
            if not water.contains(shapely.Point(p+normal*3)):normal=-normal
            scene['coastal_surface']['inspection']={'camera_xy_m':(p-normal*3).tolist(),'look_xy_m':(p+normal*25).tolist(),'source':'Nearest shoreline to mapped coastal-cover representative point; eye height evaluated from current terrain'}
    scene.pop('coastal_surface_status',None)
    scene['water_surfaces']=surfaces(scene)
    return scene

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    scene=prepare(json.loads(a.scene.read_text()));(a.output or a.scene).write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({k:v for k,v in scene.get('coastal_surface',scene.get('coastal_surface_status',{})).items() if k not in ['water_regions','land_polygons','retained_terrain_regions']},indent=2))
