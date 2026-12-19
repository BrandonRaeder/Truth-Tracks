"""Fit inferred open rock-face scans to both rendered terrain representations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np
from PIL import Image
from pyproj import Transformer
import shapely
from grade_roads import render_terrain
from prepare_scene import local_point
from prepare_surface_mask import ground_exclusions
from rock_clusters import projected_footprint
from generate_rocks import tint_from_imagery
from rendered_terrain_height import RenderedHeight

ROOT=Path(__file__).resolve().parents[1]

def rotation(normal,yaw):
    vx,vy=-normal[1],normal[0];skew=np.array([[0.,0.,vy],[0.,0.,-vx],[-vy,vx,0.]])
    align=np.eye(3)+skew+skew@skew/(1+normal[2]);angle=math.radians(-yaw);c,s=math.cos(angle),math.sin(angle)
    return align@np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def support_geometry(data):
    vertices=np.array(data['vertices_ue_local_m'],dtype=float,copy=True);vertices[:,1]*=-1
    # Weld coincident import seam vertices only to identify true open edges.
    _,first,inverse=np.unique(np.round(vertices,5),axis=0,return_index=True,return_inverse=True)
    vertices=vertices[first];faces=inverse[np.asarray(data['triangles']).reshape(-1,3)]
    edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    edges,counts=np.unique(edges,axis=0,return_counts=True)
    if not np.any(counts==1):raise ValueError('Expected an open rock-face mesh')
    # This scan also has two tiny non-manifold rim edges. Treat every edge
    # without exactly two incident faces as a seam that must be buried.
    boundary=edges[counts!=2]
    triangles=vertices[faces];areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
    return vertices,faces,boundary,areas

def fit_surface(vertices,faces,boundary,areas,normal,yaw,scale,xy,terrains):
    transformed=(vertices*scale)@rotation(normal,yaw).T;transformed[:,:2]+=xy
    edges=transformed[boundary];levels=[];probe_counts=[]
    for terrain in terrains:
        clearance,count=terrain.edge_clearance(edges);levels.append(float(clearance.min()));probe_counts.append(count)
    z=min(levels)-.03;transformed[:,2]+=z
    centroids=transformed[faces].mean(axis=1)
    heights=np.maximum.reduce([terrain.height(centroids[:,:2]) for terrain in terrains])
    exposed=centroids[:,2]>heights+.03
    fraction=float(areas[exposed].sum()/areas.sum())
    ground=np.maximum.reduce([terrain.height(transformed[:,:2]) for terrain in terrains])
    relief=transformed[:,2]-ground;highest=int(np.argmax(relief))
    return {'position_enu_m':[float(xy[0]),float(xy[1]),z],'normal_enu':normal.tolist(),'yaw_deg':yaw,'scale':scale,
            'boundary_clearance_m':[level-z for level in levels],'boundary_probes':probe_counts,
            'exposed_area_fraction':fraction,'maximum_exposed_relief_m':float(relief[highest]),
            'inspection_target_enu_m':transformed[highest].tolist()},transformed

def generate(scene,mask,catalog,data,maximum=128,spacing=24,seed=109,alternatives=None):
    if not 1<=maximum<=128:raise ValueError('Invalid outcrop budget')
    surface=render_terrain(scene);surface['heights_m']=np.asarray(surface['heights_m']);t=scene['terrain']
    terrains=[RenderedHeight(surface,native=native) for native in (False,True)]
    variants=[(catalog,data)]+list(alternatives or [])
    if len(variants)>4:raise ValueError('Outcrop palette exceeds four shared scans')
    geometry=[support_geometry(source) for _,source in variants];height,width=mask.shape[:2]
    bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    forbidden=shapely.union_all(ground_exclusions(scene));shapely.prepare(forbidden)
    obstacles=[];rocks=scene.get('rocks',{})
    for item in rocks.get('instances',[]):
        dims=rocks['variants'][item['variant']]['dimensions_m'] if rocks.get('version')==2 else rocks['source_dimensions_m']
        obstacles.append(projected_footprint(item,dims))
    obstacle_tree=shapely.STRtree(obstacles)
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude'];zone=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+zone
    project=Transformer.from_crs(4326,epsg,always_xy=True);unproject=Transformer.from_crs(epsg,4326,always_xy=True)
    center=project.transform(lon,lat);radius=scene['radius_m']*1.4;candidates=[]
    for gx in range(math.floor((center[0]-radius)/spacing),math.ceil((center[0]+radius)/spacing)):
        for gy in range(math.floor((center[1]-radius)/spacing),math.ceil((center[1]+radius)/spacing)):
            key=f'{epsg}:{gx}:{gy}:{seed}';digest=hashlib.sha256(key.encode()).digest();rng=random.Random(int.from_bytes(digest[:8],'big'))
            if rng.random()>.65:continue
            longitude,latitude=unproject.transform((gx+.5+rng.uniform(-.18,.18))*spacing,(gy+.5+rng.uniform(-.18,.18))*spacing)
            e,n,_=local_point(latitude,longitude,lat,lon)
            candidates.append((digest,key,np.array([e,n]),rng.uniform(.8,1.25),rng.uniform(0,360)))
    offsets=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[.707,.707],[-.707,.707],[.707,-.707],[-.707,-.707]])
    instances=[];footprints=[];considered=0
    ordered=sorted(candidates,key=lambda row:row[0])
    if alternatives and ordered:
        # Give steep exposed terrain a share of the fixed instance budget.
        # Otherwise gentle foreground cells exhaust it before cliffs are tried.
        inside=[row for row in ordered if bounds.contains(shapely.Point(row[2]))]
        centres=np.asarray([row[2] for row in inside])
        if len(centres):
            probe=centres[:,None,:]+np.array([[4,0],[-4,0],[0,4],[0,-4]])
            heights=terrains[0].height(probe.reshape(-1,2)).reshape(-1,4)
            slope=np.hypot((heights[:,0]-heights[:,1])/8,(heights[:,2]-heights[:,3])/8)
            steep=[row for row,value in zip(inside,slope) if value>=1]
            gentle=[row for row,value in zip(inside,slope) if value<1]
            ordered=[]
            for i in range(max(len(steep),len(gentle))):
                if i<len(steep):ordered.append(steep[i])
                if i<len(gentle):ordered.append(gentle[i])
    def classify(points):
        ix=np.floor((points[:,0]-t['west_m'])/(t['east_m']-t['west_m'])*width).astype(int)
        iy=np.floor((t['north_m']-points[:,1])/(t['north_m']-t['south_m'])*height).astype(int)
        return mask[iy,ix]
    for _,key,xy,scale,yaw in ordered:
        if len(instances)>=maximum:break
        considered+=1
        variant=int.from_bytes(hashlib.sha256((key+':shape').encode()).digest()[:4],'big')%len(variants)
        vertices,faces,boundary,areas=geometry[variant]
        radius=float(np.linalg.norm(np.max(abs(vertices),axis=0)))*scale
        circle=shapely.Point(xy).buffer(radius+.5)
        if not bounds.covers(circle) or forbidden.intersects(circle):continue
        samples=classify(xy[None,:])
        if samples[0,0]<180 or samples[0,1]>20:continue
        points=xy+offsets*radius;z=terrains[0].height(points)
        a,b,_=np.linalg.lstsq(np.column_stack((points-xy,np.ones(len(points)))),z,rcond=None)[0]
        normal=np.array([-a,-b,1.]);normal/=np.linalg.norm(normal)
        if normal[2]<(math.cos(math.radians(75)) if alternatives else .5):continue
        transformed=(vertices*scale)@rotation(normal,yaw).T;transformed[:,:2]+=xy
        footprint=shapely.MultiPoint(transformed[:,:2]).convex_hull
        if len(obstacle_tree.query(footprint.buffer(.15),predicate='intersects')) or any(p.distance(footprint)<.3 for p in footprints):continue
        samples=classify(transformed[:,:2])
        if np.min(samples[:,0])<180 or np.max(samples[:,1])>20:continue
        item,transformed=fit_surface(vertices,faces,boundary,areas,normal,yaw,scale,xy,terrains)
        if item['exposed_area_fraction']<.12 or item['maximum_exposed_relief_m']<.12 or item['maximum_exposed_relief_m']>2.:continue
        item.update(id=key,footprint_radius_m=radius)
        if alternatives:item['variant']=variant
        instances.append(item);footprints.append(footprint)
    result={'version':1,'asset_provenance':catalog,'instances':instances,'source_geometry_unchanged':True,
            'placement':{'grid_m':spacing,'seed':seed,'candidates':len(candidates),'considered':considered,'maximum_instances':maximum,
                         'boundary_margin_m':.03,'terrain_models':['runtime_exact_grid','native_landscape_LOD0'],
                         'model':'Rigidly posed rim-tapered scan; every open edge embedded below both rendered terrain triangulations at all grid/diagonal crossings'},
            'limitations':['Inferred outcrop geometry and orientation, not surveyed geology','Source DEM remains unchanged; added surface relief is not measured at this location',
                           'No collision or dynamic rock physics','Source scan has a derived 0.6m rim taper; interior vertices and UVs are retained',
                           'Native boundary proof requires Landscape LOD0; scene builder enforces it when outcrops are present']}
    if alternatives:
        result['version']=2;result.pop('asset_provenance');result['variants']=[asset for asset,_ in variants]
        result['placement']['maximum_surface_slope_deg']=75
        result['placement']['budget_order']='Interleave deterministic >=45-degree and gentler candidate queues; shared fixed instance budget'
        result['limitations'].append('Palette diversity is deterministic inferred relief, not regional lithology classification')
    for item in sorted(instances,key=lambda v:sum(x*x for x in v['position_enu_m'][:2])):
        p=np.asarray(item['position_enu_m']);direction=np.asarray(item['normal_enu'][:2]);length=np.linalg.norm(direction)
        direction=direction/length if length>.1 else np.array([-1,-1])/math.sqrt(2)
        camera=p[:2]+direction*10
        if bounds.contains(shapely.Point(camera)) and not forbidden.covers(shapely.Point(camera)):
            z=max(float(terrain.height(camera[None,:])[0]) for terrain in terrains)+1.7
            result['inspection']={'camera_enu_m':[*camera,z],'look_at_enu_m':item['inspection_target_enu_m']};break
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--diverse',action='store_true');args=parser.parse_args()
    scene=json.loads(args.scene.read_text());spec=scene.get('ground_materials',{}).get('natural_surfaces')
    if spec:
        path=ROOT/spec['mask_file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']
        catalog=json.loads((ROOT/'data/assets/prepared/rock_face_01/catalog.json').read_text());support=ROOT/catalog['support_geometry']['file']
        assert hashlib.sha256(support.read_bytes()).hexdigest()==catalog['support_geometry']['sha256']
        alternatives=[]
        if args.diverse:
            second=json.loads((ROOT/'data/assets/prepared/rock_face_02/catalog.json').read_text());support2=ROOT/second['support_geometry']['file']
            assert hashlib.sha256(support2.read_bytes()).hexdigest()==second['support_geometry']['sha256']
            alternatives.append((second,json.loads(support2.read_text(encoding='utf-8-sig'))))
        layer=generate(scene,np.asarray(Image.open(path)),catalog,json.loads(support.read_text(encoding='utf-8-sig')),alternatives=alternatives)
        layer['mask_sha256']=spec['sha256'];tint_from_imagery(scene,layer);scene['outcrops']=layer
        if args.diverse:
            layer['appearance']['runtime_material']='World-space ground palette and scene wetness; imported scan colour is diagnostic only'
            layer['appearance']['instance_tint_used_by_default']=False
    else:scene.pop('outcrops',None)
    (args.output or args.scene).write_text(json.dumps(scene,separators=(',',':')))
    print('outcrops',len(scene.get('outcrops',{}).get('instances',[])))
