"""Potential inundation from dated stage above actual display triangles.

No terrain edits, flat-level substitution, source-mask extrapolation or flood
routing claim. Shore contours follow triangle/linear-head intersections.
"""
import argparse,hashlib,json,math,struct,zlib
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon
from eden_stage import ROOT,Sampler,compatible
from grade_roads import render_terrain
from rendered_terrain_height import RenderedHeight
from refine_terrain_surface import refine
from wetland_stage_surface import height as display_stage

MAGIC=b'TTFLOOD1'

def grid_mesh(terrain,native=False):
    sampler=RenderedHeight(terrain,native);w,h=sampler.w,sampler.h
    x=np.linspace(terrain['west_m'],terrain['east_m'],w);y=np.linspace(terrain['north_m'],terrain['south_m'],h)
    xx,yy=np.meshgrid(x,y);xy=np.column_stack((xx.ravel(),yy.ravel()));z=sampler.height(xy)
    vertices=np.column_stack((xy,z));a=(np.arange(h-1)[:,None]*w+np.arange(w-1)).ravel();b=a+1;c=a+w;d=c+1
    faces=np.concatenate((np.column_stack((a,b,d if native else c)),np.column_stack((a if native else b,d,c))))
    # A completely supported regular grid has only these domain-boundary edges.
    top=np.arange(w-1);bottom=np.arange((h-1)*w,h*w-1);left=np.arange(0,(h-1)*w,w);right=left+w-1
    boundary=np.concatenate([np.column_stack((top,top+1)),np.column_stack((bottom,bottom+1)),np.column_stack((left,left+w)),np.column_stack((right,right+w))])
    return vertices,faces,boundary

def wet_regions(vertices,faces,head,boundary=None,minimum_area=.25,classify=None):
    vertices=np.asarray(vertices,dtype=float);faces=np.asarray(faces,dtype=np.int64).reshape(-1,3);head=np.asarray(head)
    supported=np.isfinite(head);valid=supported[faces].all(axis=1);triangles=faces[valid]
    if not len(triangles):return shapely.GeometryCollection(),dict(input_triangles=len(faces),supported_triangles=0,shore_segments=0,area_m2=0.)
    depth=head-vertices[:,2];wet=depth>0;mixed=wet[triangles].any(axis=1)&~wet[triangles].all(axis=1);selected=triangles[mixed]
    points=np.zeros((len(selected),2,2));counts=np.zeros(len(selected),int)
    for i,j in ((0,1),(1,2),(2,0)):
        a=selected[:,i];b=selected[:,j];cross=wet[a]!=wet[b];rows=np.flatnonzero(cross)
        fraction=depth[a[rows]]/(depth[a[rows]]-depth[b[rows]])
        p=vertices[a[rows],:2]+(vertices[b[rows],:2]-vertices[a[rows],:2])*fraction[:,None]
        points[rows,counts[rows]]=p;counts[rows]+=1
    if (counts!=2).any():raise ValueError('Invalid inundation triangle crossing')
    if boundary is None or not valid.all():
        edges=np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]]);edges.sort(axis=1)
        unique,count=np.unique(edges,axis=0,return_counts=True)
        if (count>2).any():raise ValueError('Nonmanifold input display mesh')
        boundary=unique[count==1]
    # Close potential water at valid-data and display-mesh domain boundaries.
    a,b=boundary.T;keep=wet[a]|wet[b];a,b=a[keep],b[keep]
    borders=np.stack((vertices[a,:2],vertices[b,:2]),axis=1);cross=wet[a]!=wet[b];indices=np.flatnonzero(cross)
    fraction=depth[a[indices]]/(depth[a[indices]]-depth[b[indices]])
    p=vertices[a[indices],:2]+(vertices[b[indices],:2]-vertices[a[indices],:2])*fraction[:,None]
    borders[indices,np.where(wet[a[indices]],1,0)]=p
    segments=np.concatenate((points,borders));segments=np.round(segments,6)
    segments=segments[np.linalg.norm(segments[:,1]-segments[:,0],axis=1)>1e-7]
    if len(segments)>1000000:raise ValueError('Inundation shoreline exceeds segment budget')
    if not len(segments):return shapely.GeometryCollection(),dict(input_triangles=len(faces),supported_triangles=len(triangles),shore_segments=0,area_m2=0.)
    lines=shapely.linestrings(segments);polygons=list(shapely.get_parts(shapely.polygonize(lines)))
    # Representative points are classified on the submitted triangle surfaces.
    # A triangle index is used only for these relatively few contour regions.
    polygons=[p for p in polygons if p.area>=minimum_area]
    if not polygons:return shapely.GeometryCollection(),dict(input_triangles=len(faces),supported_triangles=len(triangles),shore_segments=len(segments),area_m2=0.)
    representatives=shapely.get_coordinates(shapely.point_on_surface(polygons))
    if classify is not None:
        depths=np.asarray(classify(representatives));accepted=[p for p,d in zip(polygons,depths) if np.isfinite(d) and d>0]
        result=shapely.union_all(accepted) if accepted else shapely.GeometryCollection()
        if not result.is_valid:raise ValueError('Invalid derived inundation topology')
        return result,dict(input_triangles=len(faces),supported_triangles=len(triangles),shore_segments=len(segments),
            contour_regions=len(polygons),selected_regions=len(accepted),area_m2=result.area,coordinate_rounding_m=1e-6,minimum_puddle_area_m2=minimum_area)
    # Index only triangles near the level: large fully submerged/dry interiors
    # need their source triangle too, so use the complete supported mesh here.
    geometry=shapely.polygons(vertices[triangles,:2]);index=shapely.STRtree(geometry)
    p_indices,t_indices=index.query(shapely.points(representatives),predicate='covered_by');chosen={}
    for pi,ti in zip(p_indices,t_indices):
        if int(pi) in chosen:continue
        ids=triangles[ti];v=vertices[ids,:2];delta=representatives[pi]-v[0];e1=v[1]-v[0];e2=v[2]-v[0]
        determinant=e1[0]*e2[1]-e1[1]*e2[0]
        if abs(determinant)<1e-12:continue
        u=(delta[0]*e2[1]-delta[1]*e2[0])/determinant;vweight=(e1[0]*delta[1]-e1[1]*delta[0])/determinant
        value=depth[ids[0]]*(1-u-vweight)+depth[ids[1]]*u+depth[ids[2]]*vweight
        chosen[int(pi)]=value>0
    accepted=[polygon for i,polygon in enumerate(polygons) if chosen.get(i,False)]
    result=shapely.union_all(accepted) if accepted else shapely.GeometryCollection()
    if not result.is_valid:raise ValueError('Invalid derived inundation topology')
    return result,dict(input_triangles=len(faces),supported_triangles=len(triangles),shore_segments=len(segments),
                       contour_regions=len(polygons),selected_regions=len(accepted),area_m2=result.area,
                       coordinate_rounding_m=1e-6,minimum_puddle_area_m2=minimum_area)

def encode(vertices,faces):
    vertices=np.asarray(vertices,dtype='<f4').reshape(-1,4);faces=np.asarray(faces,dtype='<u4').reshape(-1,3)
    if len(vertices)>1000000 or len(faces)>2000000 or not np.isfinite(vertices).all() or faces.size and faces.max()>=len(vertices):raise ValueError('Water mesh exceeds schema/budget')
    raw=vertices.tobytes()+faces.tobytes()
    return MAGIC+struct.pack('<II',len(vertices),len(faces))+zlib.compress(raw,9)

def decode(payload):
    if len(payload)<16 or payload[:8]!=MAGIC:raise ValueError('Invalid inundation mesh header')
    count,faces=struct.unpack('<II',payload[8:16])
    if count>1000000 or faces>2000000:raise ValueError('Inundation mesh size exceeds cap')
    size=count*16+faces*12;decoder=zlib.decompressobj();raw=decoder.decompress(payload[16:],size+1)
    if len(raw)!=size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:raise ValueError('Invalid inundation mesh payload')
    vertices=np.frombuffer(raw,dtype='<f4',count=count*4).reshape(-1,4);indices=np.frombuffer(raw,dtype='<u4',offset=count*16).reshape(-1,3)
    if not np.isfinite(vertices).all() or (vertices[:,3]<0).any() or (vertices[:,3]>1).any() or indices.size and indices.max()>=count:raise ValueError('Invalid inundation mesh values')
    return vertices,indices

def prepare(scene):
    if not compatible(scene) or not scene.get('wetland_hydrology'):
        scene.pop('wetland_water',None);return scene
    sampler=Sampler(scene['wetland_hydrology'],scene['origin']);terrain=render_terrain(scene);altitude=scene['origin']['altitude_m']
    def stage(points):
        shape=np.asarray(points).shape[:-1];values=display_stage(scene,np.asarray(points)[...,:2].reshape(-1,2),sampler)
        if not np.isfinite(values).all():raise ValueError('Water tessellation crossed unsupported stage data')
        return values.reshape(shape)
    # Context is already a bounded, graded, seam-fitted display mesh. Clip only
    # where the dated stage has support; never change its elevation source.
    context=None
    if scene.get('surroundings',{}).get('meshes',{}).get('land'):
        spec=scene['surroundings']['meshes']['land'];payload=(ROOT/spec['file']).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=spec['sha256']:raise ValueError('Context identity mismatch')
        magic,version,count,length=struct.unpack('<4sIII',payload[:16])
        if magic!=b'TTC1' or version!=1:raise ValueError('Unsupported context mesh')
        v=np.frombuffer(payload,dtype='<f4',offset=16,count=count*4).reshape(-1,4)[:,:3].astype(float)
        f=np.frombuffer(payload,dtype='<u4',offset=16+count*16).reshape(-1,3)
        a=v[f[:,1],:2]-v[f[:,0],:2];b=v[f[:,2],:2]-v[f[:,0],:2]
        f=f[(a[:,0]*b[:,1]-a[:,1]*b[:,0])!=0]
        head=display_stage(scene,v[:,:2],sampler);context=wet_regions(v,f,head)
    water_specs={};geometry_checks={}
    existing=shapely.union_all([Polygon(r['exterior'],r['holes']) for body in scene.get('inland_water',{}).get('bodies',[]) for r in body['regions']])
    for native in (False,True):
        label='native' if native else 'runtime';v,f,boundary=grid_mesh(terrain,native);head=sampler.sample(v[:,:2])-altitude
        surface=RenderedHeight(terrain,native)
        regions,checks=wet_regions(v,f,head,boundary,classify=lambda xy:sampler.sample(xy)-altitude-surface.height(xy))
        if context is not None:regions=shapely.union_all([regions,context[0]])
        if not existing.is_empty:regions=regions.difference(existing)
        if regions.is_empty:water_specs[label]=dict(status='no_positive_supported_stage');continue
        if not regions.is_valid:raise ValueError('Invalid combined inundation topology')
        # Preserve contour vertices/holes. Only internal head approximation is
        # adaptively refined, against the same native model grid.
        triangles=shapely.get_parts(shapely.constrained_delaunay_triangles(regions))
        points=shapely.get_coordinates(triangles).reshape(-1,4,2)[:,:3].copy()
        e1=points[:,1]-points[:,0];e2=points[:,2]-points[:,0];reverse=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]<0
        points[reverse]=points[reverse][:,[0,2,1]]
        unique,inverse=np.unique(np.round(points.reshape(-1,2),6),axis=0,return_inverse=True)
        result=dict(vertices=np.column_stack((unique,np.zeros(len(unique)))).tolist(),triangles=inverse.tolist())
        result=refine(result,terrain,tolerance=.001,max_iterations=20,height_sampler=stage,max_edge_length=sampler.spec['nominal_spacing_m'])
        vertices=np.asarray(result['vertices']);faces=np.asarray(result['triangles'],dtype=np.uint32).reshape(-1,3)
        if not np.isfinite(vertices).all():raise ValueError('Nonfinite inundation vertices')
        # Shore fade affects optical ripples only; the dated surface is static.
        distance=shapely.distance(shapely.points(vertices[:,:2]),regions.boundary)
        fade=np.clip(distance/.5,0,1);packed=np.column_stack((vertices,fade))
        data=encode(packed,faces);sha=hashlib.sha256(data).hexdigest();folder=ROOT/'data/hydrology';folder.mkdir(parents=True,exist_ok=True)
        path=folder/(sha[:20]+'.ttflood');path.write_bytes(data)
        water_specs[label]=dict(status='ready',file=path.relative_to(ROOT).as_posix(),sha256=sha,bytes=len(data),vertices=len(vertices),triangles=len(faces),
                                area_m2=regions.area,height_refinement=result['terrain_refinement'])
        geometry_checks[label]=checks
    source=scene['wetland_hydrology']
    scene['wetland_water']=dict(schema_version=1,stage_sha256=source['sha256'],surface_day=source['surface_day'],origin_altitude_m=altitude,
        source_rendered_dem_sha256=hashlib.sha256(np.asarray(terrain['heights_m'],dtype='<f8').tobytes()).hexdigest(),
        source_context_sha256=scene.get('surroundings',{}).get('meshes',{}).get('land',{}).get('sha256'),meshes=water_specs,
        geometry_checks=geometry_checks,context_geometry_checks=context[1] if context is not None else None,
        stage_nominal_spacing_m=source['nominal_spacing_m'],quality=source['source']['status'],
        geometry_model='Dated model head above submitted terrain triangles; contour positions rounded to 1 micrometre; no terrain/vegetation edits or routing solution.',
        optics='Unmeasured freshwater optical/ripple appearance priors; no new measured water-quality claim',
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        refinement_sha256=hashlib.sha256((ROOT/'tools/refine_terrain_surface.py').read_bytes()).hexdigest(),
        display_coordinate_sha256=hashlib.sha256((ROOT/'tools/wetland_stage_surface.py').read_bytes()).hexdigest(),
        display_coordinate_model='Core planar; context directional second-order WGS84 curvature and existing seam/collar coordinate blends; orthometric/geoid approximation, not geodetic truth. Terrain source bias/grades are not applied to water.',
        limitations=['Potential inundation from asynchronous terrain/stage evidence, not observed extent or a hydrodynamic simulation.',
            'Known mapped lakes retain their independently prepared surfaces. Unsupported stage triangles and puddles below 0.25 square metres are omitted.',
            'Native and runtime terrain triangles are meshed independently. Context uses its actual coarse display heights; stage coverage bounds still apply.'])
    return scene

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=prepare(json.loads(a.scene.read_bytes()));temporary=a.output.with_suffix('.flood.tmp');temporary.write_text(json.dumps(result,separators=(',',':')))
    from prepare_location import replace_with_retry
    replace_with_retry(temporary,a.output);print(json.dumps(result.get('wetland_water',{'status':'no compatible stage'}),indent=2),flush=True)
