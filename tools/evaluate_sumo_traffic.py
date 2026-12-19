"""Evaluate connected SUMO traffic without claiming Unreal integration.

Creates deterministic synthetic demand, obeys generated junction controls, and
records collision/teleport events plus georeferenced vehicle-centre tracks.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time
import xml.etree.ElementTree as ET
import numpy as np
import sumolib
import traci
from prepare_scene import local_point

ROOT=Path(__file__).resolve().parents[1]

def routes(net,count,seed):
    rng=random.Random(seed)
    edges=[e for e in net.getEdges() if e.getFunction()!='internal' and e.allows('passenger') and e.getLength()>15]
    result=[]
    for _ in range(count):
        best=[]
        for attempt in range(40):
            edge=rng.choice(edges);path=[edge];length=edge.getLength()
            for hop in range(150):
                # Default synthetic demand represents forward destination trips.
                # Do not invent an asphalt turning area or a reverse manoeuvre
                # merely because a road ends. Explicit turnarounds need their
                # own vehicle-feasible plan and supporting road geometry.
                options=[e for e,connections in edge.getOutgoing().items() if e.allows('passenger') and e.getToNode()!=edge.getFromNode() and any(c.getDirection()!='t' and c.getFromLane().allows('passenger') and c.getToLane().allows('passenger') for c in connections)]
                if not options:break
                edge=rng.choice(options);path.append(edge);length+=edge.getLength()
                if length>2500:break
            if len(path)>len(best):best=path
            if length>1000:break
        if len(best)<2:raise RuntimeError('Cannot generate a connected route')
        result.append([e.getID() for e in best])
    return result

def evaluate(name,count,duration,seed):
    directory=ROOT/'data/traffic'/name
    source=json.loads((directory/'manifest.json').read_text())
    net_path=Path(source['network_file']);scene=json.loads(Path(source['scene_file']).read_text())
    if hashlib.sha256(net_path.read_bytes()).hexdigest()!=source['network_sha256']:raise ValueError('Network changed after preparation')
    net=sumolib.net.readNet(str(net_path),withInternal=True)
    output=ROOT/'artifacts/traffic'/f'{name}_seed{seed}';output.mkdir(parents=True,exist_ok=True)
    root=ET.Element('routes')
    # Leave a one-metre buffer at non-priority waiting lines. Geometry itself
    # must still pass the vehicle-envelope check in network preparation.
    ET.SubElement(root,'vType',id='truth_car',vClass='passenger',carFollowModel='IDM',length='4.4',width='1.8',height='1.5',accel='1.8',decel='2.5',emergencyDecel='6',tau='1.6',minGap='2.5',speedFactor='1',speedDev='0',jmStoplineGapMinor='1',jmAdvance='0')
    for i,route in enumerate(routes(net,count,seed)):
        ET.SubElement(root,'route',id=f'route_{i}',edges=' '.join(route))
        ET.SubElement(root,'vehicle',id=f'vehicle_{i:04d}',type='truth_car',route=f'route_{i}',depart=str(i*.2),departLane='best',departPos='random_free',departSpeed='0')
    route_path=output/'demand.rou.xml';ET.ElementTree(root).write(route_path,encoding='utf-8',xml_declaration=True)
    log_path=output/'sumo.log';track_path=output/'tracks.csv'
    command=[sumolib.checkBinary('sumo'),'-n',str(net_path),'-r',str(route_path),'--step-length','0.01','--seed',str(seed),'--no-step-log','true','--duration-log.disable','true','--collision.check-junctions','true','--collision.action','warn','--time-to-teleport','-1','--no-warnings','false']
    terrain=scene['terrain'];grid=np.asarray(terrain['heights_m']).reshape(terrain['height'],terrain['width'])
    def height(east,north):
        x=np.clip((east-terrain['west_m'])/(terrain['east_m']-terrain['west_m'])*(terrain['width']-1),0,terrain['width']-1)
        y=np.clip((terrain['north_m']-north)/(terrain['north_m']-terrain['south_m'])*(terrain['height']-1),0,terrain['height']-1)
        ix=min(int(x),terrain['width']-2);iy=min(int(y),terrain['height']-2);fx=x-ix;fy=y-iy
        return float((grid[iy,ix]*(1-fx)+grid[iy,ix+1]*fx)*(1-fy)+(grid[iy+1,ix]*(1-fx)+grid[iy+1,ix+1]*fx)*fy)
    collisions=[];teleports=[];seen=set();rows=0;max_speed=0;started=time.perf_counter()
    label='truth_eval_'+name
    with log_path.open('w') as log,track_path.open('w',newline='') as stream:
        traci.start(command,label=label,stdout=log,doSwitch=False)
        conn=traci.getConnection(label)
        try:
            for lane,speed in source['lane_speed_overrides_mps'].items():conn.lane.setMaxSpeed(lane,speed)
            writer=csv.writer(stream);writer.writerow(['time_s','target_id','east_m','north_m','up_m','speed_mps','yaw_enu_deg','acceleration_mps2','road_id','lane_id','within_dem'])
            for step in range(round(duration*100)):
                conn.simulationStep()
                collisions.extend({'time_s':conn.simulation.getTime(),'target_id':v} for v in conn.simulation.getCollidingVehiclesIDList())
                teleports.extend({'time_s':conn.simulation.getTime(),'target_id':v} for v in conn.simulation.getStartingTeleportIDList())
                if step%10!=9:continue
                for vehicle in conn.vehicle.getIDList():
                    seen.add(vehicle);x,y=conn.vehicle.getPosition(vehicle);angle=90-conn.vehicle.getAngle(vehicle);theta=math.radians(angle)
                    # SUMO reports the centre of the front bumper; dataset tracks
                    # refer to vehicle centre, as does the Unreal native model.
                    length=conn.vehicle.getLength(vehicle);x-=length*.5*math.cos(theta);y-=length*.5*math.sin(theta)
                    lon,lat=net.convertXY2LonLat(x,y);east,north,_=local_point(lat,lon,scene['origin']['latitude'],scene['origin']['longitude'])
                    inside=terrain['west_m']<=east<=terrain['east_m'] and terrain['south_m']<=north<=terrain['north_m']
                    up=height(east,north)+.96 if inside else ''
                    speed=conn.vehicle.getSpeed(vehicle);max_speed=max(max_speed,speed)
                    writer.writerow([f'{conn.simulation.getTime():.2f}',vehicle,east,north,up,speed,angle,conn.vehicle.getAcceleration(vehicle),conn.vehicle.getRoadID(vehicle),conn.vehicle.getLaneID(vehicle),int(inside)]);rows+=1
        finally:conn.close()
    report={'scene':name,'backend':'SUMO external evaluation, not yet driving UE actors','duration_s':duration,'seed':seed,'requested_vehicles':count,'observed_vehicles':len(seen),'rows':rows,'simulation_hz':100,'export_hz':10,'elapsed_s':round(time.perf_counter()-started,2),'max_speed_mps':max_speed,'collision_events':collisions,'teleport_events':teleports,'tracks_sha256':hashlib.sha256(track_path.read_bytes()).hexdigest(),'output':str(output),'network_sha256':source['network_sha256'],'passed':not collisions and not teleports and len(seen)==count,'limitations':source['limitations']+['Synthetic routes and departures, not measured demand','DEM-conformed centre heights only inside raster; missing heights elsewhere are blank','No claim of physical RGB/track synchronization or Unreal integration']}
    report['vehicle_type']=root.find('vType').attrib
    report['command']=command
    report['network_waiting_repairs']=len(source.get('waiting_position_repairs',[]))
    (ROOT/'reports'/f'sumo_{name}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ('scene','passed','observed_vehicles','rows','elapsed_s')}),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('--count',type=int,default=64);p.add_argument('--duration',type=float,default=60);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    raise SystemExit(0 if evaluate(a.scene,a.count,a.duration,a.seed)['passed'] else 1)
