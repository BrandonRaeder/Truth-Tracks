"""Exact piecewise-linear terrain/pavement clearance at overlap vertices.

The difference of two triangle planes is linear over their intersection, so
its extrema occur at intersection vertices. Native mode reconstructs the
authoring adapter's resampling and uint16 height quantization (LOD0 only).
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import shapely
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights
from landscape_height_encoding import height_scale, quantize
from par_v1 import pmap

def height(triangles,xy):
    a=triangles[:,0];u=triangles[:,1]-a;v=triangles[:,2]-a;d=xy-a[:,:2]
    determinant=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    b=(d[:,0]*v[:,1]-d[:,1]*v[:,0])/determinant
    c=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/determinant
    return a[:,2]+b*u[:,2]+c*v[:,2]

def candidate_cells(triangles,terrain,w,h):
    """Conservative grid bins: reject only cells outside every road XY bound."""
    minimum=triangles[:,:,:2].min(axis=1);maximum=triangles[:,:,:2].max(axis=1)
    west,east=terrain['west_m'],terrain['east_m'];south,north=terrain['south_m'],terrain['north_m']
    intersects=(maximum[:,0]>=west)&(minimum[:,0]<=east)&(maximum[:,1]>=south)&(minimum[:,1]<=north)
    minimum=minimum[intersects];maximum=maximum[intersects]
    # One full-cell margin retains exact-edge contacts and rounding cases.
    left=np.clip(np.floor((minimum[:,0]-west)/(east-west)*(w-1)).astype(int)-1,0,w-2)
    right=np.clip(np.floor((maximum[:,0]-west)/(east-west)*(w-1)).astype(int)+1,0,w-2)
    top=np.clip(np.floor((north-maximum[:,1])/(north-south)*(h-1)).astype(int)-1,0,h-2)
    bottom=np.clip(np.floor((north-minimum[:,1])/(north-south)*(h-1)).astype(int)+1,0,h-2)
    mask=np.zeros((h-1,w-1),dtype=bool)
    for a,b,c,d in zip(left,right,top,bottom):mask[c:d+1,a:b+1]=True
    return np.flatnonzero(mask.ravel())

def audit(scene,native=False,compute_cuts=False):
    terrain=render_terrain(scene);w=terrain['width'];h=terrain['height']
    if native:w=h=63*max(1,min(32,math.ceil((max(w,h)-1)/63)))+1
    x,y=np.meshgrid(np.linspace(terrain['west_m'],terrain['east_m'],w),np.linspace(terrain['north_m'],terrain['south_m'],h))
    xy=np.column_stack((x.ravel(),y.ravel()))
    z=terrain_heights(terrain,xy) if native else np.asarray(terrain['heights_m'])
    if native:
        scale=height_scale(terrain['heights_m']);quantum=scale/12800
        z=quantize(z,scale)
    vertices=np.column_stack((xy,z))
    mesh=scene['road_surfaces']['asphalt'];road=np.asarray(mesh['vertices'],dtype=float).copy()
    if not mesh.get('baked_terrain_height'):road[:,2]=terrain_heights(terrain,road)
    road[:,2]+=.04;triangles=road[np.asarray(mesh['triangles']).reshape(-1,3)]
    u=triangles[:,1,:2]-triangles[:,0,:2];v=triangles[:,2,:2]-triangles[:,0,:2]
    valid=abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])>1e-12;triangles=triangles[valid]
    road_shapes=shapely.polygons(triangles[:,:,:2]);tree=shapely.STRtree(road_shapes)
    excluded=np.zeros((h-1)*(w-1),dtype=bool)
    if not native:
        for start,count in scene.get('water_surfaces',{}).get('terrain_quad_exclusions',{}).get('runs',[]):excluded[start:start+count]=True
    minimum=float('inf');maximum=-float('inf');probes=0;worst=None
    lowering=np.zeros(w*h)
    candidates=candidate_cells(triangles,terrain,w,h)
    def chunk(start):
        q=candidates[start:start+8192];q=q[~excluded[q]]
        a=(q//(w-1))*w+q%(w-1)
        # UE LandscapeRender.cpp uses the NW-SE diagonal (i00-i11).
        # Our runtime procedural mesh uses the opposite NE-SW diagonal.
        indices=(np.column_stack((a,a+w+1,a+1,a,a+w,a+w+1)) if native else
                 np.column_stack((a,a+w,a+1,a+1,a+w,a+w+1))).reshape(-1,3)
        terrain_triangles=vertices[indices];terrain_shapes=shapely.polygons(terrain_triangles[:,:,:2])
        ti,ri=tree.query(terrain_shapes,predicate='intersects')
        if not len(ti):return None
        overlap=shapely.intersection(terrain_shapes[ti],road_shapes[ri])
        points,owner=shapely.get_coordinates(overlap,return_index=True)
        difference=height(triangles[ri[owner]],points)-height(terrain_triangles[ti[owner]],points)
        return indices,ti,owner,points,difference
    # Chunks are independent geometry (threads, GEOS releases the GIL); reduced below in chunk order as before.
    for result_chunk in pmap(chunk,range(0,len(candidates),8192)):
        if result_chunk is None:continue
        indices,ti,owner,points,difference=result_chunk
        if compute_cuts:
            needed=np.maximum(0.,.015-difference);bad=needed>1e-8
            # Lower all three terrain corners by at least the required amount.
            # With nonnegative barycentric weights this satisfies every active
            # plane constraint simultaneously and cannot create new intrusions.
            corners=indices[ti[owner[bad]]]
            np.maximum.at(lowering,corners.ravel(),np.repeat(needed[bad]+1e-5,3))
        probes+=len(difference)
        if len(difference):
            i=int(np.argmin(difference))
            if difference[i]<minimum:minimum=float(difference[i]);worst=points[i].tolist()
            maximum=max(maximum,float(difference.max()))
    result={'scene':scene['name'],'terrain_model':'native_landscape_LOD0' if native else 'runtime_exact_grid','intersection_vertices_checked':probes,
            'minimum_asphalt_clearance_m':minimum,'maximum_asphalt_clearance_m':maximum,'minimum_clearance_xy_m':worst,
            'passed':probes>0 and minimum>=-.001,'scope':'All triangle-overlap vertices against rendered asphalt; native mode excludes coarser Landscape LODs and evaluates the documented import reconstruction'}
    if compute_cuts:
        if native:
            active=np.flatnonzero(lowering);source_w=terrain['width'];source_h=terrain['height']
            u=(active%w)*(source_w-1)/(w-1);v=(active//w)*(source_h-1)/(h-1)
            ix=np.minimum(u.astype(int),source_w-2);iy=np.minimum(v.astype(int),source_h-2);fx=u-ix;fy=v-iy
            original=np.zeros(source_w*source_h)
            # Native nodes are bilinear combinations of source nodes. Lower all
            # contributing source nodes, with one quantization step of margin.
            for dx,dy,weight in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
                valid=weight>1e-12;indices=(iy+dy)*source_w+ix+dx
                np.maximum.at(original,indices[valid],lowering[active[valid]]+quantum)
            lowering=original
        result['lowering_m']=[[int(i),float(lowering[i])] for i in np.flatnonzero(lowering)]
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--native',action='store_true');p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    result=audit(json.loads(args.scene.read_text()),args.native);args.report.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 1)
