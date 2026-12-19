"""Independent footprint, collision and rendered pavement-height checks."""
import argparse
import json
import math
from pathlib import Path
import struct
import numpy as np
import shapely
from shapely.geometry import LineString,Polygon
from shapely.ops import unary_union


def records(path):
    with path.open('rb') as stream:
        magic,version,count,ticks,step=struct.unpack('<4sIIId',stream.read(24))
        if magic!=b'TTT1' or version!=1:raise ValueError('Unsupported traffic clip')
        for tick in range(ticks):
            active=struct.unpack('<I',stream.read(4))[0]
            yield tick*step,[struct.unpack('<I7d',stream.read(60)) for _ in range(active)]


def audit(scene_path,clip_path):
    scene=json.loads(scene_path.read_text());clip=json.loads(clip_path.read_text())
    polygons=[]
    for road in scene['roads']:
        polygons.append(LineString([p[:2] for p in road['points']]).buffer(road['width_m']/2,cap_style='flat',join_style='round'))
    for lane in scene.get('connected_lane_corridors',[]):
        if lane.get('internal',False):continue
        polygons.append(LineString(lane['points']).buffer(lane['width_m']/2,cap_style='flat',join_style='round'))
    for region in scene.get('connected_junction_surfaces',[]):polygons.append(Polygon(region['exterior'],region.get('holes',[])))
    pavement=unary_union(polygons)
    poses=[];pose_times=[];footprints=[];collision_examples=[];collision_count=0
    for tick,(time,rows) in enumerate(records(Path(clip['binary_file']))):
        if not rows:continue
        a=np.asarray(rows);yaw=a[:,7];forward=np.column_stack((np.cos(yaw),np.sin(yaw)));right=np.column_stack((-np.sin(yaw),np.cos(yaw)))
        corners=np.array([a[:,1:3]+x*2.2*forward+y*.9*right for x,y in [(1,1),(1,-1),(-1,-1),(-1,1)]]).transpose(1,0,2)
        bodies=shapely.polygons(corners);tree=shapely.STRtree(bodies);pairs=tree.query(bodies,predicate='intersects')
        for i,j in zip(*pairs):
            if i>=j:continue
            area=bodies[i].intersection(bodies[j]).area
            if area>.001:
                collision_count+=1
                if len(collision_examples)<20:collision_examples.append({'time_s':time,'vehicles':[int(a[i,0]),int(a[j,0])],'overlap_area_m2':float(area)})
        if tick%10==0:
            poses.extend(a.tolist());pose_times.extend([time]*len(a));footprints.extend(bodies)
    if not poses:raise ValueError('No poses to audit')
    poses=np.asarray(poses);body_area=4.4*1.8
    coverage=shapely.area(shapely.intersection(footprints,pavement))/body_area
    outside=int(np.sum(~shapely.covers(pavement,shapely.points(poses[:,1:3]))))
    # Compare the actual triangulated/baked pavement, not just the spline used
    # to generate it. Its 4 cm render offset and 75 cm body half-height matter.
    surface=scene['road_surfaces']['asphalt'];contact=None
    if surface.get('baked_terrain_height'):
        v=np.asarray(surface['vertices']);faces=np.asarray(surface['triangles']).reshape(-1,3);triangles=v[faces]
        tree=shapely.STRtree(shapely.polygons(triangles[:,:,:2]));pairs=tree.query(shapely.points(poses[:,1:3]),predicate='intersects')
        heights=np.full(len(poses),np.nan)
        for index,face in zip(*pairs):
            p=triangles[face];u,w=np.linalg.solve(np.column_stack((p[1,:2]-p[0,:2],p[2,:2]-p[0,:2])),poses[index,1:3]-p[0,:2])
            heights[index]=p[0,2]+u*(p[1,2]-p[0,2])+w*(p[2,2]-p[0,2])
        error=np.abs(poses[:,3]-(heights+.79));missing=int(np.sum(~np.isfinite(error)))
        contact={'samples':len(poses),'outside_rendered_mesh':missing,'maximum_centre_height_error_m':float(np.nanmax(error)),'height_tolerance_m':.02,'passed':missing==0 and bool(np.all(error<=.02)),'scope':'Body-centre height versus rendered pavement; wheel contact/suspension not certified'}
    network_match=scene.get('connected_road_preparation',{}).get('network_sha256')==clip['network_sha256']
    examples=[{'time_s':pose_times[i],'vehicle_id':int(poses[i,0]),'centre_enu_m':poses[i,1:4].tolist(),'yaw_enu_rad':float(poses[i,7]),'coverage_fraction':float(coverage[i])} for i in np.argsort(coverage)[:20] if coverage[i]<.999]
    return {'scene':scene['name'],'poses_checked_at_10_hz':len(poses),'collision_check_hz':100,'body_overlap_samples':collision_count,'collision_examples':collision_examples,'centres_outside_road_surface':outside,'body_footprints_not_fully_covered':int(np.sum(coverage<.999)),'minimum_body_coverage_fraction':float(coverage.min()),'minimum_required_coverage_fraction':.999,'footprint_failure_examples':examples,'rendered_contact':contact,'shared_network_sha256_matches':network_match,'passed':outside==0 and bool(np.all(coverage>=.999)) and collision_count==0 and network_match and contact is not None and contact['passed'],'scope':'Current 4.4 x 1.8 m passenger body in XY; bridges/other vehicle envelopes not covered'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('clip',type=Path);p.add_argument('--report',type=Path,required=True);a=p.parse_args();r=audit(a.scene,a.clip);a.report.write_text(json.dumps(r,indent=2));print(json.dumps(r));raise SystemExit(0 if r['passed'] else 1)
