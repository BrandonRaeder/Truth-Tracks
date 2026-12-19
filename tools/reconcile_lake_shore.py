"""Opt-in rendering reconciliation of mapped lakes and near-shore DEM fill.

Source OSM boundaries and DEM heights are retained. An inferred render domain
may include connected, nearly level DEM fill immediately outside the map. This
is not a surveyed shoreline or a bathymetric reconstruction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from generate_road_surfaces import mesh, polygons
from prepare_inland_water import runs
from prepare_surface_mask import ground_exclusions


def regions(geometry):
    return [{'exterior':list(map(list,p.exterior.coords)),
             'holes':[list(map(list,r.coords)) for r in p.interiors]} for p in polygons(geometry)]


def domain(body):
    return shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for r in body['regions']])


def clip_height(vertices,threshold,above):
    result=[]
    for a,b in zip(vertices,vertices[1:]+vertices[:1]):
        ia=a[2]>=threshold if above else a[2]<=threshold
        ib=b[2]>=threshold if above else b[2]<=threshold
        if ia:result.append(a)
        if ia!=ib:result.append(a+(b-a)*((threshold-a[2])/(b[2]-a[2])))
    return result


def flat_band(terrain,water,level,radius,tolerance):
    """Clip the actual runtime DEM triangles to a narrow elevation interval."""
    w,h=terrain['width'],terrain['height'];z=np.asarray(terrain['heights_m']).reshape(h,w)
    dx=(terrain['east_m']-terrain['west_m'])/(w-1);dy=(terrain['north_m']-terrain['south_m'])/(h-1)
    search=water.buffer(radius).difference(water)
    left,bottom,right,top=search.bounds
    x0=max(0,int(np.floor((left-terrain['west_m'])/dx)));x1=min(w-1,int(np.ceil((right-terrain['west_m'])/dx)))
    y0=max(0,int(np.floor((terrain['north_m']-top)/dy)));y1=min(h-1,int(np.ceil((terrain['north_m']-bottom)/dy)))
    xx,yy=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1));x=xx.ravel();y=yy.ravel()
    near=shapely.intersects(shapely.points(terrain['west_m']+(x+.5)*dx,terrain['north_m']-(y+.5)*dy),search.buffer(np.hypot(dx,dy)/2))
    x=x[near];y=y[near];pieces=[]
    for offsets in (((0,0),(0,1),(1,0)),((1,0),(0,1),(1,1))):
        tri=np.stack([np.column_stack((terrain['west_m']+(x+a)*dx,terrain['north_m']-(y+b)*dy,z[y+b,x+a])) for a,b in offsets],axis=1)
        eligible=(tri[:,:,2].min(axis=1)<=level+tolerance)&(tri[:,:,2].max(axis=1)>=level-tolerance)
        for points in tri[eligible]:
            clipped=clip_height(list(points),level-tolerance,True)
            if len(clipped)<3:continue
            clipped=clip_height(clipped,level+tolerance,False)
            if len(clipped)<3:continue
            polygon=shapely.Polygon(np.asarray(clipped)[:,:2])
            if polygon.area>1e-9:pieces.append(polygon)
    return shapely.union_all(pieces).intersection(search)


def reconcile(scene,radius=4.,tolerance=.025):
    if not 0<radius<=4 or not 0<tolerance<=.025:raise ValueError('Reconciliation exceeds conservative prototype bounds')
    layer=scene['inland_water'];t=scene['terrain'];w,h=t['width'],t['height']
    z=np.asarray(t['heights_m']).reshape(h,w)
    if not np.isfinite(z).all():raise ValueError('Nonfinite source DEM')
    digest=hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()
    if layer['source_dem_sha256']!=digest:raise ValueError('Source DEM changed after water preparation')
    if any('mapped_regions' in b for b in layer['bodies']):raise ValueError('Already reconciled; start from original mapped water')
    original=[domain(b) for b in layer['bodies']]
    obstacles=shapely.union_all(ground_exclusions({**scene,'inland_water':{},'landcover':[],'coast':{}}))
    islands=shapely.union_all([shapely.Polygon(hole) for b in layer['bodies'] for r in b['regions'] for hole in r['holes']])
    holes=np.zeros((h,w),bool);xs=np.linspace(t['west_m'],t['east_m'],w);ys=np.linspace(t['north_m'],t['south_m'],h)
    accepted=[];results=[]
    for i,(body,water) in enumerate(zip(layer['bodies'],original)):
        level=body['estimated_level_local_m']
        candidate=flat_band(t,water,level,radius,tolerance).difference(obstacles).difference(islands)
        # Separate lakes retain their own level and cannot merge through a new
        # strip. Reserve the other mapped bodies and earlier accepted additions.
        others=shapely.union_all([p for j,p in enumerate(original) if j!=i]+accepted)
        candidate=candidate.difference(others.buffer(.25))
        # Reject isolated patches. Positive shared boundary is required; a
        # point contact is insufficient hydrological evidence even for a prior.
        connected=[p for p in polygons(candidate) if p.boundary.intersection(water.boundary).length>1e-5]
        added=shapely.union_all(connected);render=water.union(added)
        # Huge changes usually indicate a flat terrestrial surface or poor
        # map/DEM registration. Keep the mapped domain in that case.
        rejected=added.area>water.area*.10
        if rejected:added=shapely.Polygon();render=water
        body['mapped_regions']=body['regions'];body['mapped_area_m2']=body['area_m2']
        body['regions']=regions(render);body['area_m2']=float(render.area)
        surface=mesh(render,step=2);xy=np.asarray(surface['vertices'])[:,:2]
        surface['vertices']=[[float(x),float(y),body['water_level_local_m']] for x,y in xy]
        surface['shore_fade']=np.clip(shapely.distance(shapely.points(xy),render.boundary)/4,0,1).round(6).tolist()
        body.update(surface)
        info={'id':body['id'],'added_area_m2':float(added.area),'mapped_area_m2':float(water.area),
              'maximum_extension_m':radius,'source_level_tolerance_m':tolerance,'rejected_excessive_area':rejected,
              'method':'Connected DEM triangle elevation band outside mapped boundary; islands and man-made surfaces excluded',
              'status':'Inferred rendering domain; original mapped_regions retained, not a measured water boundary'}
        body['shore_reconciliation']=info;results.append(info);accepted.append(added)
        for row,y in enumerate(ys):
            inside=shapely.contains_xy(render,xs,np.full(w,y))
            holes[row]|=inside & (np.abs(z[row]-level)<=.10)
    payload=runs(holes)
    layer['terrain_node_holes'].update(runs=payload,sha256=hashlib.sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest())
    layer['shore_reconciliation']={'version':1,'source_dem_sha256':digest,'bodies':results,
        'limitations':['Elevation proximity cannot establish real water coverage; this is an opt-in rendering inference',
                      'No source DEM, mapped water boundary, estimated level, island or bathymetry is changed',
                      'Mapped-to-derived boundary displacement is bounded to 4m and area growth to 10%; finer validation remains necessary']}
    # Derived masks and placements must be regenerated against the new domain.
    scene.pop('lake_wetness',None)
    return scene


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=reconcile(json.loads(a.scene.read_text()));a.output.write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps(scene['inland_water']['shore_reconciliation'],indent=2))
