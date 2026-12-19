"""Terrain-supported inferred stone clusters; no surveyed talus or rockfall claim."""
import copy
import hashlib
import math
import random
import numpy as np
import shapely
from grade_roads import render_terrain
from prepare_surface_mask import ground_exclusions
from refine_terrain_surface import terrain_heights


def projected_footprint(item, dimensions):
    """Project the fully tilted/yawed 3D bounds, in the runtime ENU convention."""
    x,y,z=dimensions;normal=np.asarray(item['normal_enu']);vx,vy=-normal[1],normal[0]
    skew=np.array([[0.,0.,vy],[0.,0.,-vx],[-vy,vx,0.]])
    align=np.eye(3)+skew+skew@skew/(1+normal[2])
    angle=math.radians(-item['yaw_deg']);c,s=math.cos(angle),math.sin(angle)
    rotation=align@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    corners=np.array([[a,b,h] for a in (-x/2,x/2) for b in (-y/2,y/2) for h in (0,z)])
    world=(corners*item['scale'])@rotation.T+item['position_enu_m']
    return shapely.MultiPoint(world[:,:2]).convex_hull


def add_clusters(scene, layer, mask, variants, maximum_instances=30000):
    if not 1 <= maximum_instances <= 30000:raise ValueError('Invalid rock instance budget')
    if len(variants)!=3 or any(len(v['dimensions_m'])!=3 or not all(math.isfinite(x) and x>0 for x in v['dimensions_m']) for v in variants):
        raise ValueError('Expected three positive finite rock bounds')
    result=copy.deepcopy(layer)
    if len(result['instances'])>maximum_instances:raise ValueError('Primary rocks exceed budget')
    result['version']=2;result['variants']=variants
    primary_dims=variants[0]['dimensions_m']
    primary_radius=math.sqrt((primary_dims[0]/2)**2+(primary_dims[1]/2)**2+primary_dims[2]**2)
    for item in result['instances']:
        item['variant']=0
        # The original sparse layer stored only its horizontal bound. Expand
        # occupancy to include tilted tall corners before placing small stones.
        item['footprint_radius_m']=max(item['footprint_radius_m'],primary_radius*item['scale'])
    t=scene['terrain'];surface=render_terrain(scene);surface['heights_m']=np.asarray(surface['heights_m'])
    height,width=mask.shape[:2]
    bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    blocked=shapely.union_all(ground_exclusions(scene));shapely.prepare(blocked)
    offsets=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[.707,.707],[-.707,.707],[.707,-.707],[-.707,-.707]])
    occupied={};cell_m=2.;largest=0.
    def insert(item):
        nonlocal largest
        e,n=item['position_enu_m'][:2];r=item['footprint_radius_m'];largest=max(largest,r)
        polygon=projected_footprint(item,variants[item['variant']]['dimensions_m'])
        occupied.setdefault((math.floor(e/cell_m),math.floor(n/cell_m)),[]).append((e,n,r,polygon))
    for item in result['instances']:insert(item)
    candidates=[]
    for parent in result['instances']:
        key=parent['id']+':debris_v1';rng=random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big'))
        downhill=np.asarray(parent['normal_enu'][:2],dtype=float);slope=math.degrees(math.acos(parent['normal_enu'][2]))
        if slope<8:
            angle=rng.uniform(0,2*math.pi);downhill=np.array([math.cos(angle),math.sin(angle)])
        else:downhill/=np.linalg.norm(downhill)
        across=np.array([-downhill[1],downhill[0]]);extent=3.5*parent['scale']
        for number in range(rng.randint(24,50)):
            angle=rng.uniform(-math.pi,math.pi);radius=extent*math.sqrt(rng.random())
            shift=extent*.55 if slope>=8 else 0.
            p=np.asarray(parent['position_enu_m'][:2])+downhill*(shift+radius*math.cos(angle))+across*(radius*math.sin(angle)*(.65 if slope>=8 else 1.))
            variant=1 if rng.random()<.6 else 2;scale=rng.uniform(.6,1.8) if variant==1 else rng.uniform(.8,2.)
            identifier=key+':'+str(number)
            candidates.append((hashlib.sha256(identifier.encode()).digest(),identifier,p,variant,scale,rng.uniform(0,360),parent['id']))
    # Hash order spreads any budget reduction geographically, rather than
    # exhausting it at the first row or the nearest camera position.
    considered=0
    for _,identifier,p,variant,scale,yaw,parent_id in sorted(candidates,key=lambda c:c[0]):
        if len(result['instances'])>=maximum_instances:break
        considered+=1;dims=variants[variant]['dimensions_m']
        # Sphere about the normalized mesh origin contains tilted corners,
        # including the height's horizontal projection on sloping terrain.
        radius=math.sqrt((dims[0]/2)**2+(dims[1]/2)**2+dims[2]**2)*scale
        footprint=shapely.Point(p).buffer(radius+.5)
        if not bounds.covers(footprint) or blocked.intersects(footprint):continue
        points=p+offsets*radius
        ix=np.floor((points[:,0]-t['west_m'])/(t['east_m']-t['west_m'])*width).astype(int)
        iy=np.floor((t['north_m']-points[:,1])/(t['north_m']-t['south_m'])*height).astype(int)
        samples=mask[iy,ix]
        if np.min(samples[:,0])<64 or np.max(samples[:,1])>20:continue
        z=terrain_heights(surface,points);matrix=np.column_stack((points-p,np.ones(len(points))))
        a,b,c=np.linalg.lstsq(matrix,z,rcond=None)[0];normal=np.array([-a,-b,1.]);normal/=np.linalg.norm(normal)
        relief=float(np.max(abs(matrix@np.array([a,b,c])-z)))
        if normal[2]<math.cos(math.radians(35)) or relief>.15*dims[2]*scale:continue
        position=np.array([p[0],p[1],c])-normal*(.25*dims[2]*scale)
        e,n=position[:2];cx,cy=math.floor(e/cell_m),math.floor(n/cell_m);reach=math.ceil((radius+largest+.025)/cell_m)
        item={'id':identifier,'parent_id':parent_id,'variant':variant,'position_enu_m':position.tolist(),
              'normal_enu':normal.tolist(),'scale':scale,'yaw_deg':yaw,'footprint_radius_m':radius,'terrain_fit_max_error_m':relief}
        # Circles alone leave a conspicuous empty ring around elongated rocks.
        # Use them only for broad-phase culling, then compare projected boxes.
        polygon=projected_footprint(item,dims)
        neighbours=(old for x in range(cx-reach,cx+reach+1) for y in range(cy-reach,cy+reach+1) for old in occupied.get((x,y),()))
        if any(math.hypot(e-x,n-y)<radius+r+.025 and polygon.distance(other)<.025 for x,y,r,other in neighbours):continue
        result['instances'].append(item);insert(item)
    result['clusters']={'version':1,'candidates':len(candidates),'considered':considered,
                        'added_instances':len(result['instances'])-len(layer['instances']),
                        'maximum_instances':maximum_instances,'budget_reached':len(result['instances'])>=maximum_instances,
                        'model':'Deterministic irregular stone clusters around supported boulders; downslope elongation above 8 degrees; 3D bounds clearance and fitted terrain embedding',
                        'geometry_source':'Two CC0 small-stone scans at 0.6–2 times measured source scale; no fabricated cliff meshes'}
    result['limitations']=['Inferred debris distribution, not observed talus or a rockfall simulation',
                          'Three reusable scans; local imagery colour is not regional geological identification',
                          'No collision or rock dynamics; fitted 25 percent embedding, not contact mechanics',
                          'Natural-surface classification is checked at nine footprint samples; exclusions use buffered geometry']
    return result
