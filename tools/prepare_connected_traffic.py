"""Prepare a deterministic SUMO trajectory clip for Unreal rendering and truth.

TTT1 is little endian: magic, uint32 version/count/ticks, float64 step seconds;
then per tick uint32 active count and records (uint32 vehicle index, 7 float64:
ENU position, ENU velocity, ENU yaw radians). Only fully terrain-covered poses
are published. Velocity is derived from position, including bumper rotation.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import shutil
import time
import xml.etree.ElementTree as ET
import numpy as np
import sumolib
import traci
from evaluate_sumo_traffic import routes
from prepare_sumo_network import prepare
from prepare_scene import local_point

ROOT=Path(__file__).resolve().parents[1]
STEP=.01
VERSION=1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip(scene_path, output, count, duration, seed, status, smooth_geometry=False,join_junctions=True):
    if not 1<=count<=500 or not .1<=duration<=3600 or not math.isfinite(duration):
        raise ValueError('Invalid traffic count or duration')
    ticks=math.ceil(duration/STEP)+2
    if ticks*count*129>512*1024**2:
        raise ValueError('This clip exceeds the 512 MiB preparation limit; reduce duration/count until chunked streaming is implemented')
    scene=json.loads(scene_path.read_text())
    status('Preparing connected road network')
    # Splitting every OSM shape point was evaluated separately and introduced
    # additional join discontinuities. Keep the audited base network until a
    # curvature-continuous lane reconstruction replaces both import variants.
    source=prepare(scene_path,join_junctions=join_junctions)
    net_path=Path(source['network_file'])
    output.mkdir(parents=True,exist_ok=True)
    # Preserve exact network input alongside every prepared clip. Later location
    # preparation must not silently replace the provenance of an existing run.
    if smooth_geometry:
        from smooth_sumo_network import smooth
        geometry=smooth(net_path,output/'network.net.xml')
        source['lane_speed_overrides_mps']={lane:min(speed,geometry['lanes'][lane]['curvature_speed_mps']) for lane,speed in source['lane_speed_overrides_mps'].items()}
        source['limitations']+=geometry['limitations']
    else:shutil.copyfile(net_path,output/'network.net.xml')
    net_path=output/'network.net.xml';source['network_sha256']=digest(net_path)
    net=sumolib.net.readNet(str(net_path),withInternal=True)
    if smooth_geometry:
        from road_coordinates import RoadCoordinates
        road_coordinates=RoadCoordinates(net)
    demand=ET.Element('routes')
    ET.SubElement(demand,'vType',id='truth_car',vClass='passenger',carFollowModel='IDM',length='4.4',width='1.8',height='1.5',accel='1.8',decel='2.5',emergencyDecel='6',tau='1.6',minGap='2.5',speedFactor='1',speedDev='0',jmStoplineGapMinor='1',jmAdvance='0')
    if smooth_geometry:demand.find('vType').attrib.update(lcAccelLat='.5',maxSpeedLat='.8',latAlignment='center',emergencyDecel='5')
    for i,route in enumerate(routes(net,count,seed)):
        ET.SubElement(demand,'route',id=f'route_{i}',edges=' '.join(route))
        ET.SubElement(demand,'vehicle',id=f'vehicle_{i:04d}',type='truth_car',route=f'route_{i}',depart=str(i*.2),departLane='best',departPos='random_free',departSpeed='0')
    route_path=output/'demand.rou.xml'
    ET.ElementTree(demand).write(route_path,encoding='utf-8',xml_declaration=True)
    command=[sumolib.checkBinary('sumo'),'-n',str(net_path),'-r',str(route_path),'--step-length',str(STEP),'--seed',str(seed),'--no-step-log','true','--duration-log.disable','true','--collision.check-junctions','true','--collision.action','warn','--time-to-teleport','-1']
    if smooth_geometry:command+=['--lateral-resolution','.8','--lanechange-output',str(output/'lane_changes.xml'),'--lanechange-output.started','true','--lanechange-output.ended','true']
    # NaN means absent/outside the bounded terrain; never clamp such actors to
    # the tile edge. Retain an extra final sample for the interpolation bracket.
    poses=np.full((ticks,count,4),np.nan,dtype=np.float64)
    lane_ids={};source_lanes=np.full((ticks,count),-1,dtype=np.int32) if smooth_geometry else None
    lane_distances=np.full((ticks,count),np.nan,dtype=np.float64) if smooth_geometry else None
    lateral_positions=np.full((ticks,count),np.nan,dtype=np.float64) if smooth_geometry else None
    maximum_coordinate_correction=0.
    terrain=scene['terrain'];grid=np.asarray(terrain['heights_m']).reshape(terrain['height'],terrain['width'])
    def height(e,n):
        x=(e-terrain['west_m'])/(terrain['east_m']-terrain['west_m'])*(terrain['width']-1)
        y=(terrain['north_m']-n)/(terrain['north_m']-terrain['south_m'])*(terrain['height']-1)
        ix=min(int(x),terrain['width']-2);iy=min(int(y),terrain['height']-2);fx=x-ix;fy=y-iy
        return (grid[iy,ix]*(1-fx)+grid[iy,ix+1]*fx)*(1-fy)+(grid[iy+1,ix]*(1-fx)+grid[iy+1,ix+1]*fx)*fy
    if 'road_elevation' in scene:
        from road_elevation import RoadElevation
        road_height=RoadElevation(scene['road_elevation'])
        # Batch the continuous road-height evaluation after SUMO. Repeated
        # scalar 4x4 spline evaluations otherwise dominate preparation time.
        def height(e,n):return 0.
    label='truth_clip_'+str(os.getpid())
    with (output/'sumo.log').open('w') as log:
        traci.start(command,label=label,stdout=log,doSwitch=False)
        conn=traci.getConnection(label)
        try:
            for lane,speed in source['lane_speed_overrides_mps'].items():conn.lane.setMaxSpeed(lane,speed)
            body_limits={};lane_limits={};lane_modes={}
            for tick in range(1,ticks):
                conn.simulationStep()
                if conn.simulation.getCollidingVehiclesIDList() or conn.simulation.getStartingTeleportIDList():
                    raise ValueError(f'SUMO collision or teleport at {tick*STEP:.2f}s; clip not published')
                if tick%500==0:status(f'Simulating connected traffic: {min(100,round(100*tick/ticks))}%')
                for vid in conn.vehicle.getIDList():
                    i=int(vid.removeprefix('vehicle_'))
                    if smooth_geometry:
                        # SUMO's lane limit applies at the front-bumper reference.
                        # Keep a bend's limit until the complete body has left it;
                        # otherwise the front can accelerate on the next straight
                        # while the rear is still rotating through a tight bend.
                        lane=conn.vehicle.getLaneID(vid);distance=conn.vehicle.getDistance(vid)
                        if lane not in lane_ids:lane_ids[lane]=len(lane_ids)
                        source_lanes[tick,i]=lane_ids[lane];lane_distances[tick,i]=conn.vehicle.getLanePosition(vid)
                        lateral_positions[tick,i]=conn.vehicle.getLateralLanePosition(vid)
                        if not lane.startswith(':') and abs(lateral_positions[tick,i])<.01 and abs(conn.vehicle.getLateralSpeed(vid))<.01:
                            remaining=net.getLane(lane).getLength()-lane_distances[tick,i]
                            # Reserve an approach zone for route positioning.
                            # Keep strategic lane changes and safety gaps; avoid
                            # starting discretionary overtakes/keep-right shifts
                            # that cannot finish before the junction boundary.
                            approach=max(15.,6*conn.vehicle.getSpeed(vid)+4.4)
                            mode=1537 if remaining<approach else 1621
                            if lane_modes.get(vid)!=mode:conn.vehicle.setLaneChangeMode(vid,mode);lane_modes[vid]=mode
                        if lane not in lane_limits:lane_limits[lane]=conn.lane.getMaxSpeed(lane)
                        previous,held=body_limits.get(vid,(lane,[]))
                        held=[item for item in held if item[1]>distance]
                        if previous!=lane:held.append((lane_limits[previous],distance+4.4))
                        body_limits[vid]=(lane,held)
                        conn.vehicle.setMaxSpeed(vid,min([lane_limits[lane]]+[limit for limit,until in held]))
                    x,y=conn.vehicle.getPosition(vid);yaw=math.radians(90-conn.vehicle.getAngle(vid))
                    if smooth_geometry:
                        mapped=road_coordinates.position(lane,lane_distances[tick,i],lateral_positions[tick,i])
                        maximum_coordinate_correction=max(maximum_coordinate_correction,float(np.linalg.norm(mapped-[x,y])))
                        x,y=mapped
                    if not smooth_geometry:
                        x-=2.2*math.cos(yaw);y-=2.2*math.sin(yaw)
                    lon,lat=net.convertXY2LonLat(x,y)
                    e,n,_=local_point(lat,lon,scene['origin']['latitude'],scene['origin']['longitude'],digits=None)
                    # SUMO angles use the projected network axes, not ENU true
                    # north. Transform the direction as well as the position.
                    lon2,lat2=net.convertXY2LonLat(x+math.cos(yaw),y+math.sin(yaw))
                    e2,n2,_=local_point(lat2,lon2,scene['origin']['latitude'],scene['origin']['longitude'],digits=None)
                    yaw=math.atan2(n2-n,e2-e)
                    if smooth_geometry:
                        poses[tick,i]=[e,n,0,yaw]
                        continue
                    # Keep the complete car envelope inside the raster.
                    if not (terrain['west_m']+3<=e<=terrain['east_m']-3 and terrain['south_m']+3<=n<=terrain['north_m']-3):continue
                    poses[tick,i]=[e,n,height(e,n)+.79,yaw]  # .75 body half-height + .04 pavement
        finally:conn.close()
    status('Validating and publishing trajectory clip')
    steering_angles=[]
    if smooth_geometry:
        from vehicle_pose import reconstruct
        np.savez_compressed(output/'source_front.npz',front=poses,lanes=source_lanes,lane_distance_m=lane_distances,lateral_position_m=lateral_positions,lane_ids=np.array(list(lane_ids)),step_s=STEP)
        for i in range(count):
            changes=np.diff(np.r_[False,np.isfinite(poses[:,i,0]),False].astype(np.int8))
            for start,end in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
                centre,yaw=reconstruct(poses[start:end,i,:2],poses[start,i,3],STEP)
                poses[start:end,i,:2]=centre;poses[start:end,i,3]=yaw
                if end-start>2:
                    v=np.gradient(centre,STEP,axis=0);omega=np.gradient(yaw,STEP)
                    rear_speed=v[:,0]*np.cos(yaw)+v[:,1]*np.sin(yaw)
                    moving=rear_speed>.2
                    steering_angles.extend(np.abs(np.degrees(np.arctan2(2.65*omega[moving],rear_speed[moving]))).tolist())
        inside=(poses[:,:,0]>=terrain['west_m']+3)&(poses[:,:,0]<=terrain['east_m']-3)&(poses[:,:,1]>=terrain['south_m']+3)&(poses[:,:,1]<=terrain['north_m']-3)
        poses[~inside]=np.nan
        if 'road_elevation' not in scene:
            for t,i in zip(*np.nonzero(inside)):poses[t,i,2]=height(*poses[t,i,:2])+.79
    active=np.isfinite(poses[:,:,0]);velocity=np.zeros((ticks,count,3));intervals={}
    if 'road_elevation' in scene:poses[:,:,2][active]=road_height.height(poses[active,:2])+.79
    for i in range(count):
        changes=np.diff(np.r_[False,active[:,i],False].astype(np.int8))
        starts=np.flatnonzero(changes==1);ends=np.flatnonzero(changes==-1)
        segments=[]
        for start,end in zip(starts,ends):
            if end-start<2:
                active[start:end,i]=False;continue
            velocity[start:end,i]=np.gradient(poses[start:end,i,:3],STEP,axis=0,edge_order=1)
            segments.append([round(start*STEP,8),round((end-1)*STEP,8)])
        if segments:intervals[f'vehicle_{i:04d}']=segments
    if not intervals:raise ValueError('No vehicle trajectories inside the scene extent')
    binary=output/'traffic.bin';temporary=binary.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        stream.write(struct.pack('<4sIIId',b'TTT1',VERSION,count,ticks,STEP))
        for tick in range(ticks):
            ids=np.flatnonzero(active[tick]);stream.write(struct.pack('<I',len(ids)))
            for i in ids:
                stream.write(struct.pack('<I7d',int(i),*poses[tick,i,:3],*velocity[tick,i],poses[tick,i,3]))
    os.replace(temporary,binary)
    speed=np.linalg.norm(velocity[active],axis=1)
    adjacent=active[1:] & active[:-1]
    acceleration=np.linalg.norm(np.diff(velocity,axis=0)[adjacent]/STEP,axis=1)
    kinematics={'passed':bool(np.all(acceleration<=6)), 'acceleration_limit_mps2':6,
                'max_acceleration_mps2':float(acceleration.max()) if len(acceleration) else 0,
                'violations':int(np.sum(acceleration>6)),
                'scope':'100 Hz reconstructed centre acceleration; not a full vehicle dynamics or roadway alignment certificate'}
    elevation_model='shared C2 inferred road grade' if 'road_elevation' in scene else 'bilinear source DEM'
    report={'schema_version':1,'scene':scene['name'],'scene_sha256':digest(scene_path),'network_sha256':source['network_sha256'],'binary_sha256':digest(binary),'binary_file':str(binary.resolve()),'duration_s':duration,'step_s':STEP,'requested_count':count,'seed':seed,'target_intervals':intervals,'record_count':int(active.sum()),'max_centre_speed_mps':float(speed.max()),'backend':'Eclipse SUMO 100 Hz prepared trajectory; cubic Hermite playback','limitations':source['limitations']+['Synthetic demand and departures',f'Vehicle centre follows {elevation_model} plus 0.79 m; wheel/suspension fit is pending','Car-centre velocity derives from adjacent positions; lane transitions need dynamics validation','Scene-boundary visibility creates variable target lifetimes','RGB exposure integration is not implemented'],'command':command,'vehicle_type':demand.find('vType').attrib}
    report['kinematic_audit']=kinematics
    if smooth_geometry:
        maximum=max(steering_angles,default=0)
        report['steering_audit']={'maximum_angle_deg':maximum,'limit_deg':35,'violations':sum(a>35 for a in steering_angles),'passed':maximum<=35,'scope':'Kinematic 2.65 m wheelbase assumption for current passenger envelope; includes buffered off-tile motion'}
        report['body_pose_model']={'name':'no-slip rear axle, prescribed front-bumper path, RK4 at 100 Hz','front_to_rear_axle_m':3.4,'front_to_centre_m':2.2,'wheelbase_m':2.65,'limitations':['No tire-force or suspension dynamics','Steering feasibility audited separately','Body envelope rechecked after reconstruction']}
    report['experimental_smooth_geometry']=smooth_geometry
    report['route_policy']='Seeded forward destination trips; no implicit U-turn at a dead end. Explicit turnarounds/reversing remain unsupported.'
    report['junctions_joined']=join_junctions
    if smooth_geometry:
        report['bend_speed_policy']='Conservative lane curvature limit retained until the full 4.4 m body clears the bend; SUMO still controls following and junction braking'
        report['source_front_sha256']=digest(output/'source_front.npz')
        report['road_coordinates']={'model':'Common edge distance and absolute lateral ribbon coordinate','revision':road_coordinates.revision,'station_model':'C2 spatial warp with unit longitudinal metric at edge boundaries','maximum_difference_from_sumo_position_m':maximum_coordinate_correction,'limitations':['Body footprint/collision checks must be repeated after spatial mapping','Connector transitions during lateral manoeuvres need separate validation','Physical/logical speed variation within offset curves still needs a metric-aware speed envelope']}
        report['junction_approach_policy']={'distance_m':'max(15, 6*speed_mps + 4.4)','mode_near_junction':1537,'mode_elsewhere':1621,'active_manoeuvres_preserved':True,'intent':'Retain strategic route changes and safety gaps; suppress new discretionary changes near junctions','longitudinal_emergency_deceleration_mps2':5,'combined_acceleration_limit_mps2':6}
    report['network_file']=str(net_path.resolve())
    pending_manifest=output/'manifest.pending.json'
    pending_manifest.write_text(json.dumps(report,indent=2))
    if 'connected_road_preparation' in scene:
        from audit_connected_scene import audit
        status('Checking body footprints, collisions and rendered pavement contact')
        report['road_alignment_audit']=audit(scene_path,pending_manifest)
    else:report['road_alignment_audit']={'passed':False,'reason':'Scene has no shared connected lane pavement/grade preparation'}
    report['acceptance_audits_passed']=all(report.get(key,{}).get('passed',False) for key in ('kinematic_audit','steering_audit','road_alignment_audit'))
    pending_manifest.write_text(json.dumps(report,indent=2));os.replace(pending_manifest,output/'manifest.json')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,required=True);p.add_argument('--duration',type=float,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--smooth-geometry',action='store_true');p.add_argument('--unmerged-junctions',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    def status(message,state='preparing'):
        path=a.output/'status.json';temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps({'state':state,'message':message,'updated_unix_s':time.time()}));os.replace(temp,path)
    try:
        result=clip(a.scene,a.output,a.count,a.duration,a.seed,status,a.smooth_geometry,not a.unmerged_junctions)
        status('Connected traffic ready','complete')
        print(json.dumps({k:result[k] for k in ('record_count','max_centre_speed_mps','binary_sha256')}))
    except Exception as error:
        status(str(error),'failed');raise
