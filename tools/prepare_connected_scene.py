"""Create a separate experimental scene with shared traffic pavement and grades.

Original source packs remain untouched. This candidate is not published to the
GPS UI until dynamics, road contact, footprint and collision checks pass.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import LineString,Polygon
from shapely.ops import unary_union
import sumolib
from prepare_scene import local_point
from road_elevation import RoadElevation,prepare
from generate_road_surfaces import surfaces


def continuation_polygon(incoming,outgoing,in_width,out_width):
    """Road-edge loft across a short, straight crossing; never a turn envelope."""
    a=np.asarray(incoming,dtype=float);b=np.asarray(outgoing,dtype=float)
    u=a[-1]-a[-2];v=b[1]-b[0];u/=np.linalg.norm(u);v/=np.linalg.norm(v)
    if u@v<np.cos(np.radians(10)) or not .001<np.linalg.norm(b[0]-a[-1])<=8:return None
    right_a=np.array([-u[1],u[0]])*in_width/2;right_b=np.array([-v[1],v[0]])*out_width/2
    polygon=Polygon([a[-1]-right_a,b[0]-right_b,b[0]+right_b,a[-1]+right_a])
    return polygon if polygon.is_valid and polygon.area>=.01 else None


def build(scene_path,network_path,output):
    scene=json.loads(scene_path.read_text());terrain=scene['terrain']
    net=sumolib.net.readNet(str(network_path),withInternal=True)
    origin=scene['origin'];offset=np.asarray(net.getLocationOffset());projection=net.getGeoProj()
    east_scale=local_point(origin['latitude'],origin['longitude']+1,origin['latitude'],origin['longitude'],digits=None)[0]
    north_scale=local_point(origin['latitude']+1,origin['longitude'],origin['latitude'],origin['longitude'],digits=None)[1]
    lanes=[];corridors=[];junctions=[];degenerate_junctions=[]
    for edge in net.getEdges():
        for lane in edge.getLanes():
            if not lane.allows('passenger'):continue
            points=np.asarray(lane.getShape())-offset
            lon,lat=projection(points[:,0],points[:,1],inverse=True)
            enu=np.column_stack(((lon-origin['longitude'])*east_scale,(lat-origin['latitude'])*north_scale))
            line=LineString(enu).simplify(.005,preserve_topology=True)
            width=lane.getWidth()
            internal=edge.getFunction()=='internal'
            lanes.append({'id':lane.getID(),'width_m':width,'points':list(map(list,line.coords)),'internal':internal})
            if not internal:corridors.append(line.buffer(width/2,cap_style='flat'))
    scene['connected_lane_corridors']=lanes
    for node in net.getNodes():
        points=np.asarray(node.getShape())
        if len(points)<3:
            degenerate_junctions.append(node.getID());continue
        points=points[:,:2]-offset;lon,lat=projection(points[:,0],points[:,1],inverse=True)
        enu=np.column_stack(((lon-origin['longitude'])*east_scale,(lat-origin['latitude'])*north_scale))
        polygon=Polygon(enu)
        if polygon.area<.01:
            degenerate_junctions.append(node.getID());continue
        if not polygon.is_valid:raise ValueError('Invalid imported junction boundary: '+node.getID())
        junctions.append({'id':node.getID(),'exterior':list(map(list,polygon.exterior.coords)),'holes':[],'source':'SUMO junction boundary inferred from OSM roads; not surveyed curb geometry'})
        corridors.append(polygon)
    continuation_count=0
    for node in net.getNodes():
        if node.getID() not in degenerate_junctions:continue
        for edge in node.getIncoming():
            for lane in edge.getLanes():
                if not lane.allows('passenger'):continue
                for connection in lane.getOutgoing():
                    if connection.getDirection()!='s':continue
                    outgoing=connection.getToLane()
                    polygon=continuation_polygon(lane.getShape(),outgoing.getShape(),lane.getWidth(),outgoing.getWidth())
                    if polygon is None:continue
                    points=np.asarray(polygon.exterior.coords)-offset;lon,lat=projection(points[:,0],points[:,1],inverse=True)
                    enu=np.column_stack(((lon-origin['longitude'])*east_scale,(lat-origin['latitude'])*north_scale));polygon=Polygon(enu)
                    junctions.append({'id':node.getID()+'_'+lane.getID(),'exterior':list(map(list,polygon.exterior.coords)),'holes':[],'source':'Straight road-edge continuation across a degenerate junction; not derived from a turning vehicle path'})
                    corridors.append(polygon);continuation_count+=1
    scene['connected_junction_surfaces']=junctions
    scene['road_elevation']=prepare(terrain)
    sampler=RoadElevation(scene['road_elevation'])
    for road in scene['roads']:
        corridors.append(LineString([p[:2] for p in road['points']]).buffer(road['width_m']/2+1.5,cap_style='flat'))
    pavement=unary_union(corridors);shapely.prepare(pavement)
    # Blend inferred grades into terrain under the road and a 3 m shoulder,
    # preventing the unchanged source DEM from poking through the new pavement.
    x=np.linspace(terrain['west_m'],terrain['east_m'],terrain['width'])
    y=np.linspace(terrain['north_m'],terrain['south_m'],terrain['height'])
    original=np.asarray(terrain['heights_m']).reshape(terrain['height'],terrain['width']);graded=original.copy();changes=[]
    for row in range(0,len(y),64):
        xx,yy=np.meshgrid(x,y[row:row+64]);p=np.column_stack((xx.ravel(),yy.ravel()))
        distances=shapely.distance(shapely.points(p),pavement)
        t=np.clip(1-distances/3,0,1);weights=t*t*(3-2*t)
        selected=weights>0
        values=graded[row:row+len(yy)].reshape(-1)
        delta=(sampler.height(p[selected])-values[selected])*weights[selected]
        values[selected]+=delta;changes.extend(delta.tolist())
    terrain['heights_m']=graded.ravel().tolist()
    scene['road_surfaces']=surfaces(scene)
    report={'source_scene':str(scene_path.resolve()),'source_scene_sha256':hashlib.sha256(scene_path.read_bytes()).hexdigest(),'network_sha256':hashlib.sha256(network_path.read_bytes()).hexdigest(),'lane_corridors':len(lanes),'terrain_grade_max_change_m':float(np.max(np.abs(changes))),'terrain_grade_p95_change_m':float(np.percentile(np.abs(changes),95)),'limitations':['Inferred grade smoothing, not surveyed engineered roads','No bridges, tunnels, crossfall, drainage or superelevation','Connected lanes are inferred geometry; footprint and collision checks required','Existing OSM centre markings need replacement with lane-derived markings']}
    scene['connected_road_preparation']=report
    report['junction_surfaces']=len(junctions)
    report['straight_road_continuations']=continuation_count
    report['pavement_boundary_model']='OSM road corridors, external lane corridors and imported junction polygons; internal vehicle paths do not widen pavement'
    report['degenerate_junctions_using_lane_corridors']=degenerate_junctions
    report['limitations'].append('Junction surfaces are inferred boundaries; traffic islands and surveyed curb returns remain unresolved')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(scene,separators=(',',':')))
    output.with_suffix('.roads.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('network',type=Path);p.add_argument('output',type=Path);a=p.parse_args();build(a.scene,a.network,a.output)
