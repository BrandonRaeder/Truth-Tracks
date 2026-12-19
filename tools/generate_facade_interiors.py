"""Infer curtain-wall bays and contained, non-overlapping window room volumes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shapely
from shapely.geometry import Polygon,Point,LineString

def room_polygon(ring,index,room):
    a=ring[index];b=ring[(index+1)%len(ring)];length=math.hypot(b[0]-a[0],b[1]-a[1]);u=((b[0]-a[0])/length,(b[1]-a[1])/length);inside=(-u[1],u[0])
    return Polygon([(a[0]+u[0]*x+inside[0]*d,a[1]+u[1]*x+inside[1]*d) for x,d in [(room['x0'],.18),(room['x1'],.18),(room['x1'],.18+room['depth_m']),(room['x0'],.18+room['depth_m'])]])

def enrich(scene):
    for b in scene['buildings']:
        f=b['facade_detail'];ring=b['roof_detail']['wall_ring'];footprint=Polygon([p[:2] for p in b['footprint']]);interior=footprint.buffer(-.025)
        f['version']=2;f['system']='curtain_wall' if f['material']=='glass' and f['use'] not in {'canopy','garage'} else 'punched_windows'
        if f['system']=='curtain_wall':
            for i,e in enumerate(f['edges']):
                count=max(1,round((e['length_m']-.16)/1.5));spacing=(e['length_m']-.16)/count;e['openings']=[]
                if spacing<.65:continue
                for floor in range(f['floors']):
                    for j in range(count):
                        entry=floor==0 and i==f['entry_edge'] and j==count//2
                        bottom=floor*f['floor_height_m']+(0 if entry else .15 if floor==0 else .65)
                        top=min((floor+1)*f['floor_height_m']-.18,min(e['top_a_m'],e['top_b_m'])-.2)
                        if entry:top=min(top,bottom+2.3)
                        if top-bottom<.6:continue
                        e['openings'].append({'x0':.08+j*spacing+.025,'x1':.08+(j+1)*spacing-.025,'z0':bottom,'z1':top,'kind':'door' if entry else 'curtain'})
        occupied={}
        for i,e in enumerate(f['edges']):
            floor_openings={}
            for hole in e['openings']:
                hole.pop('room',None);floor_openings.setdefault(math.floor((hole['z0']+.001)/f['floor_height_m']),[]).append(hole)
            groups=[]
            for floor,holes in floor_openings.items():
                local=[]
                for hole in holes:
                    if hole['kind']=='curtain' and local and local[-1][-1]['kind']=='curtain' and len(local[-1])<3 and hole['x0']-local[-1][-1]['x1']<.1:local[-1].append(hole)
                    else:local.append([hole])
                groups.extend((floor,group) for group in local)
            for j,(floor,group) in enumerate(groups):
                o=group[0]
                if o['kind'] not in {'window','curtain'}:continue
                existing=occupied.setdefault(floor,[])
                same=floor_openings[floor]
                center=(o['x0']+o['x1'])/2;left=[(h['x0']+h['x1'])/2 for h in same if h['x1']<o['x0']];right=[(h['x0']+h['x1'])/2 for h in same if h['x0']>o['x1']]
                x0=max(.08,(max(left)+center)/2+.025 if left else o['x0']-.5)
                x1=min(e['length_m']-.08,(min(right)+center)/2-.025 if right else o['x1']+.5)
                # Avoid rounding a compartment inside its own aperture by a few ulps.
                x0=min(x0,o['x0']);x1=max(x1,o['x1'])
                if o['kind']=='curtain':x0=o['x0'];x1=group[-1]['x1']
                room={'x0':x0,'x1':x1,'z0':floor*f['floor_height_m']+.025,'z1':max(o['z1']+.05,min((floor+1)*f['floor_height_m']-.1,o['z0']+2.2))}
                variant=int(hashlib.sha256(f"{b['id']}/{i}/{j}/room".encode()).hexdigest()[:8],16)%3
                for depth in (3.,2.5,2.,1.5,1.,.5,.25):
                    room['depth_m']=depth;poly=room_polygon(ring,i,room)
                    if not interior.covers(poly) or (existing and shapely.intersects(existing,poly).any()):continue
                    room['variant']=variant
                    for index,hole in enumerate(group):hole['room']={**room,'owner':index==0}
                    existing.append(poly);break
        f['interior_source']='Inferred exterior-view room compartments, not surveyed floor plans; footprint-contained with no overlapping compartments on a floor'
        f['glazing_model']='Thin translucent single sheet when a room fits; opaque fallback otherwise; uncalibrated generic transmittance'
    # Prefer a mapped curtain wall for inspection where one exists. Keep ordinary
    # residential inspection points unchanged in places without this evidence.
    tree=shapely.STRtree([Polygon([p[:2] for p in b['footprint']]) for b in scene['buildings']]);candidates=[]
    for b in scene['buildings']:
        f=b['facade_detail']
        if f['system']!='curtain_wall':continue
        ring=b['roof_detail']['wall_ring']
        for i,e in enumerate(f['edges']):
            if not any('room' in o and o['z0']<1 for o in e['openings']):continue
            a,c=ring[i],ring[(i+1)%len(ring)];length=e['length_m'];mid=[(a[0]+c[0])/2,(a[1]+c[1])/2];normal=[(c[1]-a[1])/length,-(c[0]-a[0])/length]
            camera=[mid[j]+normal[j]*max(7,min(12,length*.4)) for j in range(2)]
            if len(tree.query(Point(camera).buffer(.5),predicate='intersects')):continue
            if len(tree.query(LineString([camera,[mid[j]+normal[j]*.2 for j in range(2)]]),predicate='intersects')):continue
            candidates.append((math.hypot(*mid),{'building_id':b['id'],'camera_xy_m':camera,'look_xy_m':mid,'look_height_m':2.1}))
    if candidates:scene['building_inspection']=min(candidates,key=lambda p:p[0])[1]
    return scene

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();s=enrich(json.loads(a.scene.read_text()));(a.output or a.scene).write_text(json.dumps(s,separators=(',',':')))
    print(json.dumps({'buildings':len(s['buildings']),'curtain_walls':sum(b['facade_detail']['system']=='curtain_wall' for b in s['buildings']),'rooms':sum(o.get('room',{}).get('owner',False) for b in s['buildings'] for e in b['facade_detail']['edges'] for o in e['openings'])}))
