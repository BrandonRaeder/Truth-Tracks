"""Build a bounded connected road network from the preserved OSM XML extract.

SUMO is an optional external backend. Network geometry and signal timings are
generated assumptions, not a claim that OSM contains surveyed lane geometry or
the real traffic controller programs. Never modifies the source OSM or UE pack.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import sumolib
from shapely.geometry import LineString, Polygon

ROOT=Path(__file__).resolve().parents[1]


def waiting_position_overrides(network,car_length=4.4,car_width=1.8):
    """Hold before the junction if an inferred internal wait overlaps a foe.

    Geometric fleet-envelope check, independent of location and simulation seed.
    Keep internal driving lanes, but disable the unsafe intermediate waiting
    point through SUMO's documented contPos=0 connection override.
    """
    root=ET.parse(network).getroot()
    lanes={lane.get('id'):lane for edge in root.findall('edge') for lane in edge.findall('lane')}
    connections=root.findall('connection')
    by_edge={}
    for connection in connections:by_edge.setdefault(connection.get('from'),[]).append(connection)
    result=[]
    def shape(lane):return [tuple(map(float,p.split(',')))[:2] for p in lane.get('shape').split()]
    for junction in root.findall('junction'):
        jid=junction.get('id');links={}
        for connection in connections:
            if connection.get('from','').startswith(':'):continue
            match=re.fullmatch(':'+re.escape(jid)+r'_(\d+)_(\d+)',connection.get('via',''))
            if match:links[int(match[1])]=connection
        for request in junction.findall('request'):
            if request.get('cont')!='1':continue
            connection=links.get(int(request.get('index')))
            if connection is None:continue
            lane=lanes[connection.get('via')];points=shape(lane)
            a,b=points[-2:];dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
            if length<1e-6:continue
            dx,dy=dx/length,dy/length;rx,ry=dy*car_width*.5,-dx*car_width*.5
            body=Polygon([(b[0]+rx,b[1]+ry),(b[0]-rx,b[1]-ry),(b[0]-dx*car_length-rx,b[1]-dy*car_length-ry),(b[0]-dx*car_length+rx,b[1]-dy*car_length+ry)])
            unsafe=[]
            for index,bit in enumerate(reversed(request.get('response',''))):
                if bit!='1' or index not in links:continue
                foe=links[index];via=foe.get('via');foe_points=[];visited=set()
                while via and via not in visited:
                    visited.add(via);foe_points.extend(shape(lanes[via]))
                    edge_id=via.rsplit('_',1)[0]
                    following=next((c for c in by_edge.get(edge_id,[]) if c.get('to')==foe.get('to')),None)
                    via=following.get('via') if following is not None else None
                if len(foe_points)>1 and body.intersection(LineString(foe_points).buffer(car_width*.5+.1)).area>.01:unsafe.append(index)
            if unsafe:
                result.append({'junction':jid,'connection':{k:connection.get(k) for k in ('from','to','fromLane','toLane')},'conflicting_priority_links':unsafe})
    return result

def prepare(scene_path,resolve_corners=False,join_junctions=True):
    scene=json.loads(scene_path.read_text());source=Path(scene['source']['raw_file'])
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',scene['name']):raise ValueError('Invalid scene name for traffic preparation')
    payload=source.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=scene['source']['raw_sha256']:raise ValueError('Cached OSM checksum mismatch')
    if ET.fromstring(payload).tag!='osm':raise ValueError('SUMO import needs preserved OSM XML; this source is not XML')
    directory=ROOT/'data/traffic'/(scene['name']+('_corners' if resolve_corners else '')+('' if join_junctions else '_unmerged'));directory.mkdir(parents=True,exist_ok=True)
    network_path=directory/'network.net.xml';staged=directory/'network.staging.net.xml'
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude'];radius=scene['radius_m']*1.25
    dy=radius/111000;dx=dy/math.cos(math.radians(lat))
    command=[sumolib.checkBinary('netconvert'),'--osm-files',str(source),'--output-file',str(staged),'--keep-edges.in-geo-boundary',f'{lon-dx},{lat-dy},{lon+dx},{lat+dy}','--keep-edges.by-vclass','passenger','--remove-edges.isolated','true','--geometry.remove','true','--junctions.join','true','--roundabouts.guess','true','--junctions.corner-detail','8','--junctions.internal-link-detail','16','--junctions.limit-turn-speed','2.5','--osm.turn-lanes','true','--osm.all-attributes','true','--osm.annotate-defaults','true','--output.original-names','true']
    if resolve_corners:
        command[command.index('--geometry.remove')+1]='false'
        command+=['--geometry.split','true']
    if not join_junctions:
        command[command.index('--junctions.join')+1]='false'
        command+=['--precision','8','--junctions.small-radius','4']
    result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
    (directory/'netconvert.log').write_text(result.stdout)
    if result.returncode:raise RuntimeError('netconvert failed; see '+str(directory/'netconvert.log'))
    waiting_repairs=waiting_position_overrides(staged)
    repair_command=None
    if waiting_repairs:
        repairs=ET.Element('connections')
        for item in waiting_repairs:ET.SubElement(repairs,'connection',**item['connection'],contPos='0')
        repair_path=directory/'waiting_positions.con.xml';ET.ElementTree(repairs).write(repair_path,encoding='utf-8',xml_declaration=True)
        repaired=directory/'network.repaired.net.xml'
        repair_command=[command[0],'--sumo-net-file',str(staged),'--connection-files',str(repair_path),'--output-file',str(repaired),'--junctions.corner-detail','8','--junctions.internal-link-detail','16','--junctions.limit-turn-speed','2.5']
        repair_result=subprocess.run(repair_command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
        (directory/'junction_repair.log').write_text(repair_result.stdout)
        if repair_result.returncode:raise RuntimeError('Junction waiting repair failed')
        repaired.replace(staged)
    net=sumolib.net.readNet(str(staged),withInternal=True,withPrograms=True)
    edges=net.getEdges();external=[e for e in edges if e.getFunction()!='internal']
    if not external:raise RuntimeError('No drivable edges in the requested extract')
    policies={}
    for road in scene['roads']:
        match=re.search(r'osm_way_(\d+)',road['id'])
        if match and 'traffic' in road:policies[match[1]]=road
    overrides={}
    for edge in external:
        edge_id=edge.getID();match=re.match(r'(-?)(\d+)',edge_id)
        if not match or match[2] not in policies:continue
        road=policies[match[2]]
        stored_reversed=road.get('tags',{}).get('oneway')=='-1'
        direction='backward' if bool(match[1]) ^ stored_reversed else 'forward'
        speed=road['traffic'][direction]['desired_speed_mps']
        for lane in edge.getLanes():overrides[lane.getID()]=speed
    staged.replace(network_path)
    report={'backend':'Eclipse SUMO','netconvert_version':subprocess.check_output([command[0],'--version'],text=True).splitlines()[0],'license':'EPL-2.0 with GPL-2.0-or-later secondary option','scene':scene['name'],'scene_file':str(scene_path.resolve()),'network_file':str(network_path.resolve()),'raw_osm_sha256':scene['source']['raw_sha256'],'network_sha256':hashlib.sha256(network_path.read_bytes()).hexdigest(),'command':command,'external_edges':len(external),'internal_edges':len(edges)-len(external),'junctions':len(net.getNodes()),'traffic_light_systems':len(net.getTrafficLights()),'lane_speed_overrides_mps':overrides,'limitations':['Lane connectivity/geometry inferred where absent in OSM','Signal locations imported; controller phase timings synthesized by SUMO, not measured','Traffic demand is not calibrated to observed counts','Boundary buffer may contain full roads crossing the requested extent','Imported road elevation has not yet been conformed to the UE DEM']}
    report['waiting_position_repairs']=waiting_repairs
    report['shape_corners_as_junctions']=resolve_corners
    report['junctions_joined']=join_junctions
    report['repair_command']=repair_command
    report['vehicle_envelope_m']={'length':4.4,'width':1.8,'clearance':.1}
    report['limitations'].append('Internal waiting geometry checked for current car envelope only; revalidate for wider or longer vehicles')
    (directory/'manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ('scene','external_edges','internal_edges','junctions','traffic_light_systems')}),flush=True)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);args=parser.parse_args();prepare(args.scene)
