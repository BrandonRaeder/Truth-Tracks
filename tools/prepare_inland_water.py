"""Mapped standing water with DEM-supported independent levels and unknown beds.

Never classify water from elevation alone. Incomplete multipolygons are skipped
instead of filling potential islands. Levels require a flat mapped interior;
the source DEM remains untouched, and its water-surface fill is flagged to hide.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.ops import polygonize_full
from generate_road_surfaces import mesh
from prepare_scene import from_xml,local_point
from refine_terrain_surface import terrain_heights

STANDING={'lake','pond','reservoir','basin'}

def standing(tags):
    return (tags.get('natural')=='water' and tags.get('water') in STANDING or tags.get('landuse')=='reservoir') and tags.get('intermittent')!='yes' and tags.get('tidal')!='yes'

def mapped_regions(raw,origin):
    ways={str(e['id']):e for e in raw['elements'] if e['type']=='way'}
    regions=[];skipped=[];claimed=set()
    def line(geometry):
        return shapely.LineString([local_point(p['lat'],p['lon'],origin['latitude'],origin['longitude'])[:2] for p in geometry])
    for relation in raw['elements']:
        if relation['type']!='relation' or not standing(relation.get('tags',{})):continue
        members=relation.get('members',[]);claimed.update(str(m.get('ref')) for m in members if m.get('type')=='way')
        try:
            rings={'outer':[],'inner':[]}
            for member in members:
                if member.get('type')!='way':raise ValueError('Non-way relation member')
                role=member.get('role') or 'outer'
                if role not in rings:raise ValueError('Unsupported relation role')
                geometry=member.get('geometry',ways.get(str(member['ref']),{}).get('geometry',[]))
                if len(geometry)<2:raise ValueError('Incomplete member geometry')
                rings[role].append(line(geometry))
            polys={}
            for role,lines in rings.items():
                complete,cuts,dangles,invalid=polygonize_full(lines)
                if any(not g.is_empty for g in (cuts,dangles,invalid)):raise ValueError('Unclosed or invalid water rings')
                polys[role]=shapely.union_all(list(complete.geoms))
            if polys['outer'].is_empty or (not polys['inner'].is_empty and not polys['outer'].covers(polys['inner'])):raise ValueError('Invalid island containment')
            regions.append((f"osm_relation_{relation['id']}",polys['outer'].difference(polys['inner']),relation['tags']))
        except ValueError as error:skipped.append({'id':f"osm_relation_{relation['id']}",'reason':str(error)})
    for key,way in ways.items():
        if key in claimed or not standing(way.get('tags',{})):continue
        geometry=way.get('geometry',[])
        if len(geometry)<4 or geometry[0]!=geometry[-1]:
            skipped.append({'id':'osm_way_'+key,'reason':'Unclosed standing-water way'});continue
        polygon=shapely.Polygon(line(geometry))
        if not polygon.is_valid:
            skipped.append({'id':'osm_way_'+key,'reason':'Invalid standing-water polygon'});continue
        regions.append(('osm_way_'+key,polygon,way['tags']))
    return regions,skipped

def runs(mask):
    changes=np.diff(np.r_[False,np.asarray(mask,dtype=bool).ravel(),False].astype(np.int8))
    starts=np.flatnonzero(changes==1);ends=np.flatnonzero(changes==-1)
    return [[int(a),int(b-a)] for a,b in zip(starts,ends)]

def prepare(scene,raw):
    t=scene['terrain'];w,h=t['width'],t['height']
    bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    dx=(t['east_m']-t['west_m'])/(w-1);dy=(t['north_m']-t['south_m'])/(h-1)
    source=np.asarray(t['heights_m']).reshape(h,w)
    if not np.isfinite(source).all():raise ValueError('Nonfinite source elevation')
    regions,skipped=mapped_regions(raw,scene['origin']);bodies=[];holes=np.zeros((h,w),bool);accepted=shapely.Polygon()
    xs=np.linspace(t['west_m'],t['east_m'],w);ys=np.linspace(t['north_m'],t['south_m'],h)
    for identity,domain,tags in regions:
        water=domain.intersection(bounds)
        if water.is_empty:continue
        if water.area<100:skipped.append({'id':identity,'reason':'Water area below bounded prototype minimum of 100 square metres'});continue
        if water.intersection(accepted).area>.01:skipped.append({'id':identity,'reason':'Overlapping standing-water definitions'});continue
        interior=water.buffer(-max(2.,2*max(dx,dy)))
        if interior.is_empty:skipped.append({'id':identity,'reason':'No supported interior after shoreline erosion'});continue
        left,bottom,right,top=interior.bounds
        sx=np.linspace(left,right,min(129,max(3,int((right-left)/max(dx,1))+1)))
        sy=np.linspace(bottom,top,min(129,max(3,int((top-bottom)/max(dy,1))+1)))
        xx,yy=np.meshgrid(sx,sy);points=np.column_stack((xx.ravel(),yy.ravel()))
        points=points[shapely.contains_xy(interior,points[:,0],points[:,1])]
        if len(points)<32:skipped.append({'id':identity,'reason':'Fewer than 32 interior elevation probes'});continue
        z=terrain_heights(t,points);low,level,high=np.percentile(z,[10,50,90])
        if high-low>.15:skipped.append({'id':identity,'reason':'Interior DEM does not support a flat lake level','p90_minus_p10_m':float(high-low)});continue
        surface=mesh(water,step=2)
        if sum(len(b['vertices']) for b in bodies)+len(surface['vertices'])>1000000:raise ValueError('Standing water exceeds one million vertices')
        xy=np.asarray(surface['vertices'])[:,:2]
        # Cover retained partial shore cells even at the 1.55cm wave trough.
        # This is a declared rendering separation, not a new gauge estimate.
        rendered_level=float(level)+.04
        surface['vertices']=[[float(x),float(y),rendered_level] for x,y in xy]
        surface['shore_fade']=np.clip(shapely.distance(shapely.points(xy),water.boundary)/4,0,1).round(6).tolist()
        body={**surface,'id':identity,'water_type':tags.get('water','reservoir'),'water_level_local_m':rendered_level,'estimated_level_local_m':float(level),'render_surface_offset_m':.04,'area_m2':float(water.area),
              'regions':[{'exterior':[list(p) for p in polygon.exterior.coords], 'holes':[[list(p) for p in hole.coords] for hole in polygon.interiors]} for polygon in shapely.get_parts(water) if polygon.geom_type=='Polygon'],
              'level_evidence':{'method':'Median source DEM inside mapped, eroded standing-water polygon','samples':len(z),'p10_m':float(low),'p90_m':float(high),'p90_minus_p10_m':float(high-low)},
              'appearance':'Generic fresh-water preview; optical coefficients and waves are not measured for this lake'}
        from grade_roads import render_terrain
        boundary=water.boundary;station=boundary.project(shapely.Point(0,0));anchor=np.asarray(boundary.interpolate(station).coords[0])
        tangent=np.asarray(boundary.interpolate(min(boundary.length,station+1)).coords[0])-np.asarray(boundary.interpolate(max(0,station-1)).coords[0])
        if np.linalg.norm(tangent)>1e-6:
            normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
            if water.contains(shapely.Point(anchor+normal)):normal=-normal
            camera=anchor+normal*6;look=anchor-normal*35
            if bounds.contains(shapely.Point(camera)) and not water.covers(shapely.Point(camera)):
                height=float(terrain_heights(render_terrain(scene),camera[None,:])[0])+1.8
                body['inspection']={'camera_enu_m':[float(camera[0]),float(camera[1]),height],
                                    'look_at_enu_m':[float(look[0]),float(look[1]),rendered_level]}
        bodies.append(body);accepted=accepted.union(water)
        # Do not remove high ground/islands represented in the DEM, nor source
        # values below the estimated surface that may be actual lakebed data.
        for row,y in enumerate(ys):
            candidate=shapely.contains_xy(water,xs,np.full(w,y))
            holes[row]|=candidate & (np.abs(source[row]-level)<=.10)
    payload=runs(holes)
    layer={'version':1,'bodies':bodies,'skipped':skipped,
           'terrain_node_holes':{'width':w,'height':h,'runs':payload,'sha256':hashlib.sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest()},
           'source_dem_sha256':hashlib.sha256(source.astype('<f8').tobytes()).hexdigest(),
           'source_osm_sha256':scene.get('source',{}).get('raw_sha256'),
           'limitations':['Water levels are flat-interior DEM estimates, not gauges or a vertical transformation of OSM ele tags',
                          'Rendered plane is 4cm above the estimate to separate retained shore fragments from small wave troughs; exported rendered levels include this offset',
                          'Unknown bed: source water-surface fill within 10cm of the inferred level is hidden; no bathymetry is invented',
                          'Only mapped lake/pond/reservoir/basin polygons; rivers, intermittent water and unresolved geometry omitted',
                          'No lake currents, wind-fetch calibration, ice, wakes or vessel buoyancy coupling yet']}
    scene['inland_water']=layer;return layer

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    scene=json.loads(a.scene.read_text());payload=Path(scene['source']['raw_file']).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=scene['source']['raw_sha256']:raise ValueError('OSM source hash mismatch')
    raw=json.loads(payload) if payload.lstrip().startswith(b'{') else from_xml(payload)
    result=prepare(scene,raw);(a.output or a.scene).write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({'bodies':[{k:v for k,v in b.items() if k not in ('vertices','triangles','shore_fade')} for b in result['bodies']], 'skipped':result['skipped'],'hidden_terrain_nodes':sum(n for _,n in result['terrain_node_holes']['runs'])},indent=2))
