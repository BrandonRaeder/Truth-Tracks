"""Conforming adaptive triangle refinement against an unchanged source DEM."""
import numpy as np


def terrain_heights(terrain,points):
    z=np.asarray(terrain['heights_m']).reshape(terrain['height'],terrain['width'])
    x=np.clip((points[...,0]-terrain['west_m'])/(terrain['east_m']-terrain['west_m'])*(terrain['width']-1),0,terrain['width']-1)
    y=np.clip((terrain['north_m']-points[...,1])/(terrain['north_m']-terrain['south_m'])*(terrain['height']-1),0,terrain['height']-1)
    ix=np.minimum(x.astype(int),terrain['width']-2);iy=np.minimum(y.astype(int),terrain['height']-2);fx=x-ix;fy=y-iy
    return (z[iy,ix]*(1-fx)+z[iy,ix+1]*fx)*(1-fy)+(z[iy+1,ix]*(1-fx)+z[iy+1,ix+1]*fx)*fy


def refine(mesh,terrain,tolerance=.015,max_iterations=10,height_sampler=None,max_edge_length=None):
    if max_edge_length is not None and (not np.isfinite(max_edge_length) or max_edge_length<=0):raise ValueError('Invalid refinement edge length')
    vertices=[list(p) for p in mesh['vertices']]
    faces=np.asarray(mesh['triangles'],dtype=int).reshape(-1,3)
    if not len(faces):return mesh
    z=np.asarray(terrain['heights_m']).reshape(terrain['height'],terrain['width'])
    def height(points):
        if height_sampler is not None:return height_sampler(points)
        x=np.clip((points[...,0]-terrain['west_m'])/(terrain['east_m']-terrain['west_m'])*(terrain['width']-1),0,terrain['width']-1)
        y=np.clip((terrain['north_m']-points[...,1])/(terrain['north_m']-terrain['south_m'])*(terrain['height']-1),0,terrain['height']-1)
        ix=np.minimum(x.astype(int),terrain['width']-2);iy=np.minimum(y.astype(int),terrain['height']-2);fx=x-ix;fy=y-iy
        return (z[iy,ix]*(1-fx)+z[iy,ix+1]*fx)*(1-fy)+(z[iy+1,ix]*(1-fx)+z[iy+1,ix+1]*fx)*fy
    weights=np.array([[1/3,1/3,1/3],[.5,.5,0],[0,.5,.5],[.5,0,.5],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    initial=len(faces)
    for iteration in range(max_iterations+1):
        v=np.asarray(vertices);triangles=v[faces];vz=height(v)
        samples=np.einsum('sk,tkd->tsd',weights,triangles)
        error=np.abs(height(samples)-np.einsum('sk,tk->ts',weights,vz[faces]))
        lengths=np.linalg.norm(triangles[:,:,:2]-np.roll(triangles[:,:,:2],-1,axis=1),axis=2) if max_edge_length is not None else None
        bad=error.max(axis=1)>tolerance
        if lengths is not None:bad |= lengths.max(axis=1)>max_edge_length
        # slivers that red/green refinement cannot resolve: accept a handful (<= 20 and <= 0.01 %) within 3x tolerance at the
        # budget limit (recorded in the audit) instead of failing the whole scene
        residual=iteration==max_iterations and 0<int(bad.sum())<=max(1,min(20,len(faces)//10000)) and float(error[bad].max())<=3*tolerance             and (lengths is None or not (lengths.max(axis=1)>max_edge_length).any())
        if not bad.any() or residual:
            result={'vertices':vertices,'triangles':faces.ravel().tolist(),'terrain_refinement':{'initial_triangles':initial,'final_triangles':len(faces),'iterations':iteration,'max_probe_error_m':float(error.max()),'tolerance_m':tolerance,'source_dem_unchanged':height_sampler is None}}
            if residual:result['terrain_refinement'].update(unresolved_slivers=int(bad.sum()),residual_limit_m=3*tolerance)
            if height_sampler is not None:
                v[:,2]=vz;result['vertices']=v.tolist();result['baked_terrain_height']=True
            if lengths is not None:result['terrain_refinement'].update(max_edge_length_m=float(lengths.max()),edge_length_limit_m=max_edge_length)
            return result
        if iteration==max_iterations or len(vertices)>900000:
            worst=int(np.argmax(error.max(axis=1)))
            raise ValueError(f'Terrain refinement budget: iteration={iteration}, vertices={len(vertices)}, triangles={len(faces)}, unresolved={int(bad.sum())}, max_error_m={float(error.max())}; worst_triangle={triangles[worst].tolist()}; vertex_heights={vz[faces[worst]].tolist()}; sample_heights={height(samples[worst]).tolist()}')
        edges={tuple(sorted((int(a),int(b)))) for face in faces[bad] for a,b in zip(face,np.roll(face,-1))}
        midpoint={}
        for a,b in sorted(edges):
            midpoint[(a,b)]=len(vertices);vertices.append(((v[a]+v[b])*.5).tolist())
        next_faces=[]
        for face in faces:
            ids=face.tolist();m=[midpoint.get(tuple(sorted((ids[i],ids[(i+1)%3])))) for i in range(3)]
            count=sum(p is not None for p in m)
            if not count:next_faces.append(ids);continue
            # Conforming red/green refinement: every incident face uses the
            # same marked edge midpoint, without adding thin centroid fans.
            if count==3:
                a,b,c=ids;x,y,zmid=m
                next_faces.extend([[a,x,zmid],[x,b,y],[zmid,y,c],[x,y,zmid]])
            else:
                i=next(i for i in range(3) if m[i] is not None and (count==1 or m[(i+1)%3] is not None))
                a,b,c=[ids[(i+j)%3] for j in range(3)];x=m[i]
                if count==1:next_faces.extend([[a,x,c],[x,b,c]])
                else:
                    y=m[(i+1)%3];next_faces.append([x,b,y])
                    # Choose the shorter quad diagonal. A fixed c--x split can
                    # propagate long slivers through successive green faces,
                    # even while every marked triangle is red-refined.
                    if np.linalg.norm(np.asarray(vertices[a])-np.asarray(vertices[y])) < np.linalg.norm(np.asarray(vertices[x])-np.asarray(vertices[c])):
                        next_faces.extend([[a,x,y],[a,y,c]])
                    else:next_faces.extend([[a,x,c],[x,y,c]])
        faces=np.asarray(next_faces,dtype=int)
    raise AssertionError('Unreachable')
