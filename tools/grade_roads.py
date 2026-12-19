"""Infer local road grades and sparse terrain cuts/fills; preserve source DEM.

This is an explicitly inferred near-field model, not surveyed civil engineering.
Road centre elevations come from a smoothed source DEM. A small crown replaces
arbitrary cross-road DEM bumps; crossings share one C2 elevation field.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from road_elevation import RoadElevation,prepare as smooth_dem
from refine_terrain_surface import terrain_heights
from par_v1 import pmap

def gradeable(road):
    tags=road.get('tags',{})
    return tags.get('bridge','no')=='no' and tags.get('tunnel','no')=='no' and tags.get('layer','0') in ('0',0)

class GradedRoadHeight:
    def __init__(self,scene):
        self.terrain=scene['terrain'];self.field=RoadElevation(scene['road_elevation'])
        regions=scene['road_elevation'].get('unchanged_layer_regions',[])
        self.exclusion=shapely.union_all([shapely.Polygon(p) for p in regions])

    def weight(self,points):
        if self.exclusion.is_empty:return np.ones(np.asarray(points).shape[:-1])
        distance=shapely.distance(shapely.points(np.asarray(points)[...,:2]),self.exclusion)
        weight=np.clip(distance/3,0,1)
        return weight**3*(10-15*weight+6*weight*weight)

    def height(self,points):
        original=terrain_heights(self.terrain,np.asarray(points));weight=self.weight(points)
        return original+(self.field.height(points)-original)*weight

def render_terrain(scene):
    source=scene['terrain'];values=list(source['heights_m'])
    for layer in ['terrain_bathymetry','inland_bathymetry','terrain_grading']:
        previous=-1
        for index,height in scene.get(layer,{}).get('vertex_overrides',[]):
            if not isinstance(index,(int,float)) or not np.isfinite(index) or index!=int(index) or not previous<index<len(values) or not np.isfinite(height) or abs(height)>12000:raise ValueError('Invalid derived terrain override')
            values[int(index)]=height;previous=int(index)
    return {**source,'heights_m':values}

def road_field(scene):
    terrain=scene['terrain'];base=smooth_dem(terrain,sigma_m=2.)
    sampler=RoadElevation(base);roads=[];widths=[];skipped=[];unchanged=[]
    for road in scene['roads']:
        if not gradeable(road):
            skipped.append(road['id'])
            line=shapely.LineString([p[:2] for p in road['points']])
            unchanged.append(list(line.buffer(road['width_m']/2+3,cap_style='square').exterior.coords));continue
        line=shapely.LineString([p[:2] for p in road['points']])
        if line.length<1:continue
        roads.append(line);widths.append(road['width_m'])
    if not roads:raise ValueError('No at-grade road centreline available')
    roads=np.array(roads,dtype=object);widths=np.array(widths);tree=shapely.STRtree(roads)
    xs=np.linspace(terrain['west_m'],terrain['east_m'],terrain['width'])
    ys=np.linspace(terrain['north_m'],terrain['south_m'],terrain['height'])
    xx,yy=np.meshgrid(xs,ys);points=np.column_stack((xx.ravel(),yy.ravel()))
    coefficients=np.array(base['heights_m'])
    def chunk(start):  # chunks touch disjoint grid points: threaded, same arithmetic per point
        p=points[start:start+65536];shape=shapely.points(p)
        pairs,distance=tree.query_nearest(shape,return_distance=True,all_matches=False)
        # query_nearest need not return an ordered index array.
        index,road=pairs;station=shapely.line_locate_point(roads[road],shape[index])
        projected=shapely.get_coordinates(shapely.line_interpolate_point(roads[road],station))
        centre=sampler.height(projected)
        crown=.02*(np.sqrt(distance*distance+.25)-.5)
        target=centre-crown
        # Keep the coefficients at least two source cells beyond paved edges;
        # only the road/sidewalk sampler consumes this inferred field.
        extent=widths[road]/2+4
        w=np.clip((extent+4-distance)/4,0,1);w=w*w*(3-2*w)
        positions=start+index;coefficients[positions]=coefficients[positions]*(1-w)+target*w
    pmap(chunk,range(0,len(points),65536))
    return {**base,'heights_m':coefficients.tolist(),'generator':'centreline_crown_v1','nominal_crown_slope':.02,
            'source':'Inferred C2 road grades from 2m-smoothed DEM centreline elevations and 2% crown; not surveyed geometry',
            'design_reference':'https://highways.dot.gov/field-offices/missouri/interchange-design-promptlist',
            'limitations':['Generic normal crown prior; no measured crossfall, country-specific profiles or curve superelevation'],
            'unsupported_layered_roads':skipped,'unchanged_layer_regions':unchanged}

def terrain_blend(scene):
    source=scene['terrain'];field=GradedRoadHeight(scene)
    meshes=scene['road_surfaces']
    # Dissolve the actual generated pavement, including intersections/sidewalks.
    footprints=[]
    for name in ('asphalt','sidewalk'):
        mesh=meshes[name]
        if mesh['vertices']:
            vertices=np.asarray(mesh['vertices']);faces=np.asarray(mesh['triangles']).reshape(-1,3)
            footprints.append(shapely.union_all(shapely.polygons(vertices[faces,:2])))
    footprint=shapely.union_all(footprints)
    # Coverage padding protects cells touched by pavement. Beyond that support,
    # preserve the measured bank within one additional source-cell diagonal.
    # A fixed 3m feather erased fine DEM cliffs/retaining banks; retain that cap
    # only for coarse sources. This is numerical blending, not a civil slope.
    dx=(source['east_m']-source['west_m'])/(source['width']-1)
    dy=(source['north_m']-source['south_m'])/(source['height']-1)
    padding=float(np.hypot(dx,dy));feather=min(3.,padding)
    protected=footprint.buffer(padding)
    xs=np.linspace(source['west_m'],source['east_m'],source['width']);ys=np.linspace(source['north_m'],source['south_m'],source['height'])
    xx,yy=np.meshgrid(xs,ys);points=np.column_stack((xx.ravel(),yy.ravel()))
    values=np.asarray(source['heights_m']);overrides=[];deltas=[]
    # Exact distances only where they can matter: an indexed (prepared) dwithin with a margin selects every point that
    # may lie within the feather, the same exact distance is computed for those; all others are > feather (inactive).
    shapely.prepare(protected);reach=feather*1.001+1e-6
    def chunk(start):
        p=points[start:start+65536];shape=shapely.points(p)
        distance=np.full(len(p),np.inf);near=shapely.dwithin(shape,protected,reach)
        if near.any():distance[near]=shapely.distance(shape[near],protected)
        active=distance<feather
        if not active.any():return []
        index=np.flatnonzero(active);weight=1-distance[active]/feather;weight=weight**3*(10-15*weight+6*weight*weight)
        target=field.height(p[active])-.02*field.weight(p[active])
        before=values[start+index];after=before+(target-before)*weight
        return [(int(i),round(float(z),7),float(d)) for i,z,d in zip(start+index,after,after-before) if abs(d)>1e-6]
    for part in pmap(chunk,range(0,len(points),65536)):
        for i,z,d in part:overrides.append([i,z]);deltas.append(d)
    payload=json.dumps(overrides,separators=(',',':')).encode()
    return {'schema_version':1,'generator':'road_cut_fill_v2','vertex_overrides':overrides,'sha256':hashlib.sha256(payload).hexdigest(),
            'source_heights_sha256':hashlib.sha256(np.asarray(source['heights_m'],dtype='<f8').tobytes()).hexdigest(),
            'road_subgrade_offset_m':-.02,'feather_m':feather,'coverage_padding_m':padding,'source_dem_preserved':True,
            'bank_transition_policy':'One source-cell diagonal beyond protected pavement cells, capped at 3m; original DEM banks retained outside that band before exact clearance corrections',
            'max_cut_m':max(0.,-min(deltas,default=0.)),'max_fill_m':max(0.,max(deltas,default=0.)),
            'limitations':['Inferred centreline elevations/crown/cut-fill, not surveyed road engineering','No bridge/tunnel separation, retaining-wall design, drainage or accessibility engineering']}

def prepare(scene):
    from generate_road_surfaces import surfaces
    from generate_curb_faces import generate
    if scene.get('connected_road_preparation'):raise ValueError('Rebuild connected road/traffic geometry together; this adapter currently handles native road packs')
    if not any(gradeable(road) for road in scene['roads']):
        scene.pop('road_elevation',None);scene.pop('terrain_grading',None)
        scene['road_surfaces']=surfaces(scene)
        scene['road_grading_status']='No at-grade roads; source terrain preserved'
        return {'status':'no_at_grade_roads','source_dem_preserved':True}
    scene['road_elevation']=road_field(scene)
    scene['road_surfaces']=surfaces(scene)
    scene['terrain_grading']=terrain_blend(scene)
    # Monotone local cuts enforce clearance against the actual runtime and
    # native LOD0 triangle meshes, including native resampling/quantization.
    from audit_graded_clearance import audit
    clearance=[]
    for native in (False,True):
        check=audit(scene,native=native,compute_cuts=True)
        edits=check.pop('lowering_m');derived=render_terrain(scene)['heights_m']
        changes=dict(scene['terrain_grading']['vertex_overrides'])
        for index,lower in edits:changes[index]=round(derived[index]-lower,7)
        scene['terrain_grading']['vertex_overrides']=sorted(changes.items())
        clearance.append({**check,'stage':'before correction','corrected_grid_vertices':len(edits),'max_additional_cut_m':max((v for _,v in edits),default=0.)})
    grading=scene['terrain_grading'];overrides=grading['vertex_overrides']
    grading['sha256']=hashlib.sha256(json.dumps(overrides,separators=(',',':')).encode()).hexdigest()
    delta=np.array([height-scene['terrain']['heights_m'][index] for index,height in overrides])
    grading['max_cut_m']=max(0.,-float(delta.min(initial=0.)));grading['max_fill_m']=max(0.,float(delta.max(initial=0.)))
    grading['clearance_corrections']=clearance
    grading['clearance_audits']=[audit(scene,native=native) for native in (False,True)]
    if not all(check['passed'] for check in grading['clearance_audits']):raise ValueError('Derived terrain still intersects pavement; scene was not published')
    # Curb bottoms use the derived terrain, while source samples stay untouched.
    scene['road_surfaces']['curbs']=generate({**scene,'terrain':render_terrain(scene)})
    scene['road_surfaces']['curbs']['source']='Inferred sidewalk boundaries; bottom embedded in derived road cut/fill terrain'
    return {k:v for k,v in scene['terrain_grading'].items() if k!='vertex_overrides'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    scene=json.loads(args.scene.read_text());audit=prepare(scene)
    (args.output or args.scene).write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps(audit,indent=2))
