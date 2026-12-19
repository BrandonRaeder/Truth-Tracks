"""Independent line/triangle intersection proof of buried imported scan edges."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import shapely
from audit_graded_clearance import height
from grade_roads import render_terrain
from landscape_height_encoding import height_scale,quantize
from refine_terrain_surface import terrain_heights
from generate_outcrops import support_geometry
from rock_clusters import projected_footprint

ROOT=Path(__file__).resolve().parents[1]

def pose(vertices,item):
    # Construct the UE quaternion independently, then reflect back to ENU.
    n=np.asarray(item['normal_enu'])*[1,-1,1]
    q=np.array([-n[1],n[0],0,1+n[2]]);q/=np.linalg.norm(q)
    x,y,z,w=q
    matrix=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    angle=math.radians(item['yaw_deg']);c,s=math.cos(angle),math.sin(angle)
    yaw=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    return ((vertices*[1,-1,1])@yaw.T@matrix.T)*[1,-1,1]*item['scale']+item['position_enu_m']

def edge_audit(edges,terrain,native):
    w,h=terrain['width'],terrain['height']
    if native:w=h=63*max(1,min(32,math.ceil((max(w,h)-1)/63)))+1
    west,east,south,north=(terrain[k] for k in ('west_m','east_m','south_m','north_m'))
    xy=edges[:,:,:2].reshape(-1,2)
    uv=np.column_stack(((xy[:,0]-west)/(east-west)*(w-1),(north-xy[:,1])/(north-south)*(h-1)))
    left,top=np.maximum(0,np.floor(uv.min(axis=0)).astype(int)-1)
    right,bottom=np.minimum([w-2,h-2],np.ceil(uv.max(axis=0)).astype(int)+1)
    xx,yy=np.meshgrid(np.arange(left,right+1),np.arange(top,bottom+1))
    a=yy.ravel()*w+xx.ravel()
    indices=(np.column_stack((a,a+w+1,a+1,a,a+w,a+w+1)) if native else np.column_stack((a,a+w,a+1,a+1,a+w,a+w+1))).reshape(-1,3)
    coords=np.column_stack((west+(indices.ravel()%w)/(w-1)*(east-west),north-(indices.ravel()//w)/(h-1)*(north-south)))
    if native:z=quantize(terrain_heights(terrain,coords),height_scale(terrain['heights_m']))
    else:z=np.asarray(terrain['heights_m']).ravel()[indices.ravel()]
    triangles=np.column_stack((coords,z)).reshape(-1,3,3)
    shapes=shapely.polygons(triangles[:,:,:2]);lines=shapely.linestrings(edges[:,:,:2])
    li,ti=shapely.STRtree(shapes).query(lines,predicate='intersects')
    points,owner=shapely.get_coordinates(shapely.intersection(lines[li],shapes[ti]),return_index=True)
    segment=edges[li[owner]];delta=segment[:,1]-segment[:,0]
    denominator=np.sum(delta[:,:2]**2,axis=1);valid=denominator>1e-16
    points=points[valid];segment=segment[valid];delta=delta[valid];owner=owner[valid]
    parameter=np.sum((points-segment[:,0,:2])*delta[:,:2],axis=1)/denominator[valid]
    clearance=height(triangles[ti[owner]],points)-(segment[:,0,2]+parameter*delta[:,2])
    assert len(clearance)>0 and clearance.min()>=.03-1e-7,float(clearance.min())
    return float(clearance.min()),len(clearance)

def audit(name):
    path=ROOT/f'data/scenes/{name}_outcrops_candidate.json';scene=json.loads(path.read_text())
    original=json.loads((ROOT/f'data/scenes/{name}_clusters_candidate.json').read_text())
    layer=scene.pop('outcrops');assert scene==original
    catalog=json.loads((ROOT/'data/assets/prepared/rock_face_01/catalog.json').read_text());assert layer['asset_provenance']==catalog
    support=ROOT/catalog['support_geometry']['file'];assert hashlib.sha256(support.read_bytes()).hexdigest()==catalog['support_geometry']['sha256']
    data=json.loads(support.read_text(encoding='utf-8-sig'));assert data['mesh_revision_guid']==catalog['mesh_revision_guid']
    vertices,faces,boundary,areas=support_geometry(data);terrain=render_terrain(scene)
    forbidden=[shapely.Polygon([p[:2] for p in b['footprint']]) for b in scene.get('buildings',[])]
    forbidden += [shapely.Polygon(r['exterior'],r['holes']) for b in scene.get('inland_water',{}).get('bodies',[]) for r in b.get('regions',[])]
    for role in ('asphalt','sidewalk'):
        mesh=scene.get('road_surfaces',{}).get(role,{})
        if mesh.get('vertices'):forbidden.append(shapely.union_all(shapely.polygons(np.asarray(mesh['vertices'])[np.asarray(mesh['triangles']).reshape(-1,3),:2])))
    forbidden=shapely.union_all(forbidden)
    rocks=scene['rocks'];rock_shapes=[projected_footprint(i,rocks['variants'][i['variant']]['dimensions_m']) for i in rocks['instances']]
    tree=shapely.STRtree(rock_shapes);polygons=[];minimum=[None,None];probes=[0,0]
    t=scene['terrain'];bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    for item in layer['instances']:
        transformed=pose(vertices,item);polygon=shapely.MultiPoint(transformed[:,:2]).convex_hull
        assert bounds.covers(polygon) and not forbidden.intersects(polygon)
        assert not len(tree.query(polygon.buffer(.15-1e-8),predicate='intersects'))
        assert all(p.distance(polygon)>=.3-1e-8 for p in polygons);polygons.append(polygon)
        for mode in (0,1):
            value,count=edge_audit(transformed[boundary],terrain,bool(mode));probes[mode]+=count
            minimum[mode]=min(minimum[mode],value) if minimum[mode] is not None else value
            assert abs(value-item['boundary_clearance_m'][mode])<1e-7
    return {'scene':name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'instances':len(polygons),'all_other_scene_fields_unchanged':True,
            'projected_geometry_clear_of_pavements_buildings_water_and_rocks':True,'minimum_boundary_clearance_m':minimum,
            'line_triangle_intersection_vertices_checked':probes,'terrain_order':['runtime','native_LOD0'],'mesh_revision_guid':catalog['mesh_revision_guid']}

if __name__=='__main__':
    report={'passed':True,'scenes':[audit(n) for n in ('swiss','alpine')],'scope':'Independent UE quaternion reconstruction and Shapely line/terrain-triangle intersections; imported LOD0 scan and native terrain LOD0.'}
    (ROOT/'reports/outcrops_geometry.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
