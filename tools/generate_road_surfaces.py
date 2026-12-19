"""Joined road surfaces and sidewalks, without overlapping junction slabs.

All coordinates are ENU metres. Terrain draping happens in Unreal. Bridges and
tunnels require separate engineering; this stage only joins surface roads.
"""
import argparse
import json
import math
from pathlib import Path
import shapely
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from shapely.geometry.polygon import orient
from refine_terrain_surface import refine, terrain_heights


def polygons(geometry):
    if geometry.geom_type=='Polygon':yield geometry
    else:
        for item in getattr(geometry,'geoms',[]):yield from polygons(item)


def sidewalk_sides(tags):
    """Attached sidewalks in stored point order (left, right).

    OSM side-specific tags override :both, which overrides sidewalk=*.
    Separate pedestrian ways and pedestrian lanes must not create raised strips.
    Missing tags retain the existing urban-road prior; ambiguous sidewalk=yes
    uses the same explicitly inferred two-sided prior. Geometry preparation
    reverses oneway=-1 ways, so swap OSM sides for that stored orientation.
    https://wiki.openstreetmap.org/wiki/Key:sidewalk
    """
    inferred=tags.get('highway') in {'residential','living_street','tertiary','secondary','primary','unclassified'}
    value=tags.get('sidewalk')
    sides=list({None:(inferred,inferred),'yes':(True,True),'both':(True,True),
                'left':(True,False),'right':(False,True)}.get(value,(False,False)))
    if 'sidewalk:both' in tags:sides=[tags['sidewalk:both']=='yes']*2
    for i,side in enumerate(('left','right')):
        if 'sidewalk:'+side in tags:sides[i]=tags['sidewalk:'+side]=='yes'
    if tags.get('oneway')=='-1':sides.reverse()
    return tuple(sides)


def mesh(geometry, step=5):
    vertices=[];triangles=[];index={}
    if geometry.is_empty:return {'vertices':vertices,'triangles':triangles}
    xmin,ymin,xmax,ymax=geometry.bounds
    # Same tiles in the same x-major order; the intersects test and the clipping run as vectorised GEOS calls on a
    # prepared geometry (identical per-tile results, without one Python-level shapely call per 5 m tile).
    xs=range(math.floor(xmin/step),math.ceil(xmax/step));ys=range(math.floor(ymin/step),math.ceil(ymax/step))
    keys=[(x,y) for x in xs for y in ys]
    if not keys:return {'vertices':vertices,'triangles':triangles}
    k=np.asarray(keys,dtype=float);tiles=shapely.box(k[:,0]*step,k[:,1]*step,(k[:,0]+1)*step,(k[:,1]+1)*step)
    shapely.prepare(geometry);hit=np.flatnonzero(shapely.intersects(geometry,tiles))
    clipped=shapely.intersection(geometry,tiles[hit])  # geometry first, as geometry.intersection(tile)
    for piece in clipped:
            for poly in polygons(piece):
                if poly.area<1e-8:continue
                for triangle in shapely.constrained_delaunay_triangles(poly).geoms:
                    for px,py in list(orient(triangle,sign=1).exterior.coords)[:3]:
                        key=(round(px,6),round(py,6))
                        if key not in index:index[key]=len(vertices);vertices.append([*key,0])
                        triangles.append(index[key])
    return {'vertices':vertices,'triangles':triangles}


def conformed_paint(geometry,asphalt,terrain):
    """Intersect paint with each asphalt face so every marking is coplanar.

    Independently draping fine paint on a coarser asphalt surface can bury the
    paint or make it float, even if both pass the source-DEM tolerance test.
    """
    result={'vertices':[],'triangles':[],'baked_terrain_height':True};index={}
    if geometry.is_empty:return result
    v=np.asarray(asphalt['vertices']);faces=np.asarray(asphalt['triangles']).reshape(-1,3)
    heights=v[:,2] if asphalt.get('baked_terrain_height') else terrain_heights(terrain,v);polys=shapely.polygons(v[faces,:2])
    for fi in np.flatnonzero(shapely.intersects(polys,geometry)):
        a,b,c=v[faces[fi],:2];za,zb,zc=heights[faces[fi]]
        matrix=np.column_stack((b-a,c-a))
        if abs(np.linalg.det(matrix))<1e-12:continue  # degenerate (zero-area) asphalt triangle: nothing to drape on
        inverse=np.linalg.inv(matrix)
        for polygon in polygons(polys[fi].intersection(geometry)):
            if polygon.area<1e-10:continue
            for triangle in shapely.constrained_delaunay_triangles(polygon).geoms:
                for x,y in list(orient(triangle,sign=1).exterior.coords)[:3]:
                    key=(round(x,8),round(y,8))
                    if key not in index:
                        u,w=inverse@(np.array(key)-a);z=za+u*(zb-za)+w*(zc-za)
                        index[key]=len(result['vertices']);result['vertices'].append([*key,float(z)])
                    result['triangles'].append(index[key])
    return result


def surfaces(scene):
    roads=scene['roads'];pavements=[];walks=[];lines=[]
    for road in roads:
        line=LineString([p[:2] for p in road['points']]);tags=road.get('tags',{})
        if line.length<1:continue
        width=road['width_m'];pavement=line.buffer(width/2,cap_style='flat',join_style='round')
        pavements.append(pavement);lines.append((line,road))
        for sign,enabled in zip((1,-1),sidewalk_sides(tags)):
            if enabled:
                walks.append(line.buffer(sign*(width/2+1.5),single_sided=True,join_style='round'))
    for lane in scene.get('connected_lane_corridors',[]):
        if lane.get('internal',False):continue
        # The same lane paths drive the external traffic backend. Include their
        # inferred drivable envelopes, not an unrelated second road centreline.
        line=LineString(lane['points']);pavements.append(line.buffer(lane['width_m']/2,cap_style='flat',join_style='round'))
    junctions=[]
    for region in scene.get('connected_junction_surfaces',[]):
        polygon=Polygon(region['exterior'],region.get('holes',[]))
        if not polygon.is_valid:raise ValueError('Invalid junction pavement polygon')
        junctions.append(polygon);pavements.append(polygon)
    junction_area=unary_union(junctions)
    asphalt=unary_union(pavements)
    sidewalk=unary_union(walks).difference(asphalt)
    if 'terrain' in scene:
        t=scene['terrain'];bounds=box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
        asphalt=asphalt.intersection(bounds);sidewalk=sidewalk.intersection(bounds)
    # Clip markings out of crossings with other road corridors. Paint is a thin
    # mesh on the road surface, never a centimetre-high rectangular obstacle.
    paint=[]
    for i,(line,road) in enumerate(lines):
        if road.get('oneway') or road.get('tags',{}).get('highway') in {'service','living_street'}:continue
        nearby=unary_union([p for j,p in enumerate(pavements[:len(lines)]) if i!=j and p.intersects(line)])
        clear=asphalt.difference(nearby).difference(junction_area)
        for s in range(3,int(line.length)-3,10):
            a=line.interpolate(s);b=line.interpolate(min(s+3,line.length))
            paint.append(LineString([a,b]).buffer(.06,cap_style='flat').intersection(clear))
    result={'version':2,'source':'OSM widths and directional attached-sidewalk tags where present; inferred widths/sidewalks/markings otherwise; adaptive source-DEM draping, no engineered grades or bridge separation',
            'sidewalk_policy':{'reference':'https://wiki.openstreetmap.org/wiki/Key:sidewalk','width_m':1.5,'missing_tag_prior':'Both sides of residential, living_street, tertiary, secondary, primary and unclassified roads','ambiguous_yes_prior':'Both sides inferred; actual side unknown','separate_or_lane':'No additional raised strip; separate footway rendering remains a separate stage'},
            'asphalt':mesh(asphalt),'sidewalk':mesh(sidewalk),'markings':mesh(unary_union(paint))}
    if 'terrain' in scene:
        sampler=None
        if 'road_elevation' in scene:
            from road_elevation import RoadElevation
            sampler=RoadElevation(scene['road_elevation']).height
            if scene['road_elevation'].get('generator')=='centreline_crown_v1':
                from grade_roads import GradedRoadHeight
                sampler=GradedRoadHeight(scene).height
            result['source']+='; shared C2 inferred road grading'
            if scene.get('connected_lane_corridors'):result['source']+=' and connected lane corridors'
        for key in ('asphalt','sidewalk'):result[key]=refine(result[key],scene['terrain'],height_sampler=sampler)
        result['markings']=conformed_paint(unary_union(paint),result['asphalt'],scene['terrain'])
        from generate_curb_faces import generate
        result['curbs']=generate({'road_surfaces':result,'terrain':scene['terrain']})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);args=parser.parse_args()
    scene=json.loads(args.scene.read_text());scene['road_surfaces']=surfaces(scene)
    args.scene.write_text(json.dumps(scene,indent=2))
    print(json.dumps({k:len(v['triangles'])//3 for k,v in scene['road_surfaces'].items() if isinstance(v,dict)}))
