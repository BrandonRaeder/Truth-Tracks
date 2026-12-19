"""Independent cutout-boundary and interpolation-support checks."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import shapely


def evaluate(scene,native=False):
    t=scene['terrain'];w,h=t['width'],t['height'];holes=np.zeros(w*h,bool)
    for start,count in scene['inland_water']['terrain_node_holes']['runs']:holes[start:start+count]=True
    holes=holes.reshape(h,w)
    if native:
        size=63*max(1,min(32,math.ceil((max(w,h)-1)/63)))+1
        x=np.floor(np.linspace(0,w-1,size)+.5).astype(int);y=np.floor(np.linspace(0,h-1,size)+.5).astype(int)
        holes=holes[y[:,None],x[None,:]];w=h=size
    dx=(t['east_m']-t['west_m'])/(w-1);dy=(t['north_m']-t['south_m'])/(h-1)
    water=shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for b in scene['inland_water']['bodies'] for r in b['regions']])
    y,x=np.where(holes);points=shapely.points(t['west_m']+x*dx,t['north_m']-y*dy)
    clearance=shapely.distance(points,water.boundary)
    outside_nodes=int(np.count_nonzero(~shapely.intersects(points,water)))
    count=holes[:-1,:-1].astype(int)+holes[1:,:-1]+holes[:-1,1:]+holes[1:,1:]
    y,x=np.where((count>0)&(count<4));segments=[]
    offsets=(((0,0),(1,0),(1,1)),((0,0),(1,1),(0,1))) if native else (((0,0),(0,1),(1,0)),((1,0),(0,1),(1,1)))
    for corners in offsets:
        flags=np.stack([holes[y+b,x+a] for a,b in corners],axis=1)
        coords=np.stack([np.column_stack((t['west_m']+(x+a)*dx,t['north_m']-(y+b)*dy)) for a,b in corners],axis=1)
        for f,p in zip(flags,coords):
            if f.all() or not f.any():continue
            crossings=[(p[i]+p[j])*.5 for i,j in ((0,1),(1,2),(2,0)) if f[i]!=f[j]]
            segments.append(crossings)
    outside=float(shapely.length(shapely.difference(shapely.linestrings(segments),water)).sum()) if segments else 0
    margin=float(clearance.min()) if len(clearance) else None
    # A full incident cell lies within one cell diagonal of its hidden node.
    # This stronger bound also covers bilinear native visibility thresholds.
    proof=outside_nodes==0 and (margin is None or margin>=math.hypot(dx,dy)-1e-7)
    return {'native':native,'hidden_nodes':len(points),'hidden_nodes_outside_water':outside_nodes,'minimum_hidden_node_water_clearance_m':margin,'cell_diagonal_m':math.hypot(dx,dy),
            'half_threshold_boundary_outside_water_m':outside,'full_incident_cell_containment_proved':proof,
            'passed':proof and outside<1e-7,
            'scope':'Exact runtime binary-mask edge interpolation; native resampling plus conservative whole-cell support bound, not GPU visibility readback'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=json.loads(a.scene.read_text());results=[evaluate(scene,n) for n in (False,True)]
    report={'passed':all(r['passed'] for r in results),'results':results};a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
