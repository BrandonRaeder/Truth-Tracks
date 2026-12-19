"""Experimental shared lane geometry. Does not alter the original OSM network.

Quintic Hermite spans match position, unit tangent and zero curvature at knots.
Connected lane endpoints share a tangent; external road directions take priority
over inferred internal junction geometry. SUMO receives the same sampled curves
used to derive road corridors and conservative curvature speed bounds.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from shapely.geometry import LineString
from shapely.ops import substring


def unit(v):
    length=np.linalg.norm(v)
    if length<1e-9:raise ValueError('Degenerate lane tangent')
    return v/length


def span(a,b,ta,tb,step=.025):
    """Quintic with endpoint first derivatives and zero second derivatives."""
    length=np.linalg.norm(b-a)
    if length<1e-8:raise ValueError('Zero-length curve span')
    # Hermite endpoint constraints in normalized t; chord-scaled derivatives.
    d0=ta*length;d1=tb*length;delta=b-a
    c3=10*delta-6*d0-4*d1
    c4=-15*delta+8*d0+7*d1
    c5=6*delta-3*d0-3*d1
    straight=np.linalg.norm(ta-unit(delta))<1e-8 and np.linalg.norm(tb-ta)<1e-8
    count=1 if straight else max(8,math.ceil(length/step))
    t=np.linspace(0,1,count+1)[:,None]
    p=a+t*d0+t**3*c3+t**4*c4+t**5*c5
    d=d0+3*t**2*c3+4*t**3*c4+5*t**4*c5
    dd=6*t*c3+12*t**2*c4+20*t**3*c5
    speed=np.linalg.norm(d,axis=1)
    if speed.min()<length*.05:raise ValueError('Curve cusp or near-cusp')
    curvature=np.abs(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/speed**3
    return p,curvature


def curve(points,start_tangent=None,end_tangent=None):
    points=np.asarray(points,dtype=float)
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    if np.any(lengths<1e-6):raise ValueError('Duplicate lane vertices')
    directions=np.diff(points,axis=0)/lengths[:,None]
    tangents=[start_tangent if start_tangent is not None else directions[0]]
    for a,b in zip(directions[:-1],directions[1:]):tangents.append(unit(a+b))
    tangents.append(end_tangent if end_tangent is not None else directions[-1])
    parts=[];curvatures=[]
    for i in range(len(points)-1):
        p,k=span(points[i],points[i+1],tangents[i],tangents[i+1])
        parts.append(p if i==0 else p[1:]);curvatures.append(k if i==0 else k[1:])
    return np.concatenate(parts),np.concatenate(curvatures)


def round_corners(points,start_tangent,end_tangent,maximum_offset=.5):
    """Local G2 fillets with a bounded shift, leaving long straights straight."""
    points=np.asarray(points);directions=np.diff(points,axis=0)
    lengths=np.linalg.norm(directions,axis=1);directions/=lengths[:,None]
    parts=[];curvatures=[];previous=points[0];tangent=start_tangent
    def append(a,b,ta,tb):
        if np.linalg.norm(b-a)<1e-8:return
        p,k=span(a,b,ta,tb)
        parts.append(p if not parts else p[1:]);curvatures.append(k if len(parts)==1 else k[1:])
    for i in range(1,len(points)-1):
        incoming,outgoing=directions[i-1:i+1]
        if incoming@outgoing>1-1e-10:continue
        trim=min(8.,lengths[i-1]*.4,lengths[i]*.4)
        # Displacement scales exactly with trim; determine it with a unit fillet.
        sample,_=span(-incoming,outgoing,incoming,outgoing,step=.05)
        base=LineString([-incoming,[0,0],outgoing])
        shift=base.hausdorff_distance(LineString(sample))
        trim=min(trim,maximum_offset/max(shift,1e-9))
        a=points[i]-incoming*trim;b=points[i]+outgoing*trim
        append(previous,a,tangent,incoming);append(a,b,incoming,outgoing)
        previous=b;tangent=outgoing
    append(previous,points[-1],tangent,end_tangent)
    return np.concatenate(parts),np.concatenate(curvatures)


def expand_collapsed_links(shapes,links,transfer_m=1.):
    """Transfer approach/departure geometry into zero-length internal links.

    Keep every graph connection, traffic-light link index and conflict request.
    The geometric path is unchanged before subsequent curve construction; only
    its allocation between lanes changes. All incident internal lanes receive
    the same moved endpoint, so shared endpoints cannot tear apart.
    """
    zero={lid for lid,p in shapes.items() if np.linalg.norm(np.diff(p,axis=0),axis=1).sum()<1e-6}
    parents={};children={}
    for a,b in links:parents.setdefault(b,[]).append(a);children.setdefault(a,[]).append(b)
    trims={};repairs=[]
    for lid in sorted(zero):
        before=parents.get(lid,[]);after=children.get(lid,[])
        if not lid.startswith(':') or len(before)!=1 or len(after)!=1 or before[0].startswith(':') or after[0].startswith(':'):
            raise ValueError(f'Collapsed link {lid} needs explicit topology reconstruction')
        for endpoint in [(before[0],1),(after[0],0)]:
            length=LineString(shapes[endpoint[0]]).length
            amount=min(transfer_m,length*.2)
            if amount<.01:raise ValueError('Insufficient adjacent lane length for collapsed-link repair')
            trims[endpoint]=amount
        repairs.append({'lane':lid,'incoming':before[0],'outgoing':after[0]})
    original={lid:p.copy() for lid,p in shapes.items()}
    for lid in {lid for lid,end in trims}:
        line=LineString(original[lid]);start=trims.get((lid,0),0);end=line.length-trims.get((lid,1),0)
        shapes[lid]=np.asarray(substring(line,start,end).coords)
    for a,b in links:
        if (a,1) in trims:
            if not b.startswith(':'):raise ValueError('Cannot trim a direct external-to-external connection')
            shapes[b]=np.vstack((shapes[a][-1],shapes[b]))
        if (b,0) in trims:
            if not a.startswith(':'):raise ValueError('Cannot trim a direct external-to-external connection')
            shapes[a]=np.vstack((shapes[a],shapes[b][0]))
    for lid,p in shapes.items():
        keep=np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-8]
        shapes[lid]=p[keep]
        if len(shapes[lid])<2:raise ValueError(f'Unresolved collapsed lane {lid}')
    for repair in repairs:
        repair['approach_transfer_m']=trims[(repair['incoming'],1)]
        repair['departure_transfer_m']=trims[(repair['outgoing'],0)]
    return repairs


def smooth(source,destination):
    tree=ET.parse(source);root=tree.getroot()
    lanes={l.get('id'):l for e in root.findall('edge') for l in e.findall('lane')}
    shapes={lid:np.array([list(map(float,p.split(',')))[:2] for p in l.get('shape').split()]) for lid,l in lanes.items()}
    links=[]
    for c in root.findall('connection'):
        a=c.get('from')+'_'+c.get('fromLane');b=c.get('via') or c.get('to')+'_'+c.get('toLane')
        if np.linalg.norm(shapes[a][-1]-shapes[b][0])>1e-5:raise ValueError('Disconnected source lane endpoints')
        links.append((a,b))
    repairs=expand_collapsed_links(shapes,links)
    # Endpoint union by actual graph connections, not merely equal coordinates.
    parent={(lid,end):(lid,end) for lid in lanes for end in (0,1)}
    def find(k):
        if parent[k]!=k:parent[k]=find(parent[k])
        return parent[k]
    def union(a,b):parent[find(a)]=find(b)
    for a,b in links:
        if np.linalg.norm(shapes[a][-1]-shapes[b][0])>1e-5:raise ValueError('Disconnected source lane endpoints')
        union((a,1),(b,0))
    groups={}
    for endpoint in parent:groups.setdefault(find(endpoint),[]).append(endpoint)
    tangents={}
    for group in groups.values():
        preferred=[p for p in group if not p[0].startswith(':')] or group
        vectors=[unit(shapes[lid][1]-shapes[lid][0]) if end==0 else unit(shapes[lid][-1]-shapes[lid][-2]) for lid,end in preferred]
        direction=unit(np.sum(vectors,axis=0))
        if any(np.dot(direction,v)<.5 for v in vectors):raise ValueError('Ambiguous connecting lane directions')
        for endpoint in group:tangents[endpoint]=direction
    metrics={};total=0
    for lid,lane in lanes.items():
        original=LineString(shapes[lid])
        # Remove sub-decimetre import noise before constructing differentiable
        # geometry; retain endpoints exactly and record the actual displacement.
        controls=np.asarray(original.simplify(.15,preserve_topology=True).coords) if lid.startswith(':') else shapes[lid]
        function=curve if lid.startswith(':') else round_corners
        p,k=function(controls,tangents[(lid,0)],tangents[(lid,1)])
        length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
        lane.set('shape',' '.join(f'{x:.7f},{y:.7f}' for x,y in p))
        lane.set('length',f'{length:.7f}')
        distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        max_k=float(k.max())
        rate=float(np.max(np.abs(np.gradient(k,distance))))
        # A front-bumper reference offset from the body centre introduces
        # angular-acceleration terms. Bound those as well as lateral acceleration
        # rather than assuming v^2*k alone describes the reconstructed body.
        angular_limit=math.sqrt(2.0/max(max_k+2.2*rate+2.2*max_k**2,1e-8))
        limit=min(math.sqrt(1.5/max(max_k,1e-8)),angular_limit)
        old_speed=float(lane.get('speed'));lane.set('speed',f'{min(old_speed,limit):.7f}')
        metrics[lid]={'length_m':length,'maximum_curvature_per_m':max_k,'maximum_curvature_rate_per_m2':rate,'curvature_speed_mps':limit,'source_speed_mps':old_speed,'maximum_displacement_m':float(original.hausdorff_distance(LineString(p))),'vertices':len(p)}
        total+=len(p)
    # SUMO retains longitudinal lane position when changing lanes. All lanes
    # of an edge therefore need the same logical longitudinal parameter, even
    # though offset curves have different physical arc lengths on bends.
    for edge in root.findall('edge'):
        if edge.get('function')=='internal':continue
        edge_lanes=edge.findall('lane')
        common=sum(metrics[l.get('id')]['length_m'] for l in edge_lanes)/len(edge_lanes)
        for lane in edge_lanes:
            lane.set('length',f'{common:.7f}');metrics[lane.get('id')]['logical_edge_length_m']=common
    destination.parent.mkdir(parents=True,exist_ok=True)
    tree.write(destination,encoding='utf-8',xml_declaration=True)
    report={'schema_version':1,'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),'network_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'network_file':str(destination.resolve()),'lanes':metrics,'vertices':total,'connections':len(links),'lateral_acceleration_design_mps2':1.5,'limitations':['Experimental geometry, not surveyed lane boundaries','Conservative per-lane bend speed; upcoming junction braking requires validation','Conflict matrix inherited from source network; revalidate collisions and waiting envelopes','Pavement and vertical alignment not yet rebuilt']}
    report['collapsed_link_repairs']=repairs
    report['longitudinal_parameter']='Shared logical edge length; lane shapes retain physical arc length'
    destination.with_suffix('.geometry.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    r=smooth(a.source,a.destination)
    print(json.dumps({'lanes':len(r['lanes']),'vertices':r['vertices'],'max_displacement_m':max(l['maximum_displacement_m'] for l in r['lanes'].values())}))
