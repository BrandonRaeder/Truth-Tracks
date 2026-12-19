"""Verified original FBX hull, refined without changing its triangulated surface."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_hull(model_id):
    if model_id not in ('Workboat', 'CargoShip'):
        raise ValueError('No verified hydrodynamic hull for model')
    path = ROOT/'data/dynamics/hulls'/(model_id+'.json')
    data = json.loads(path.read_bytes())
    catalog = json.loads((ROOT/'data/assets/vehicles/fleet_catalog.json').read_bytes())
    part = catalog['models'][model_id]['parts']['Body']
    if (data['source_fbx'] != part['file'] or data['source_fbx_sha256'] != part['sha256'] or
        digest(ROOT/part['file']) != part['sha256']):
        raise ValueError('Hydrodynamic hull no longer matches prepared FBX')
    data['hull_file'] = path.relative_to(ROOT).as_posix()
    data['hull_sha256'] = digest(path)
    return data


def load_motion_hull(model_id, visual=None):
    """Original exact hulls, or an explicitly registered scenario approximation.

    A downloaded model never acquires a pressure hull merely from its name or
    bounding box. Its reviewed catalog entry must opt in to a separately hashed
    proxy, bound to that exact converted FBX and its declared waterline origin.
    """
    if model_id in ('Workboat', 'CargoShip'):
        return load_hull(model_id)
    catalog = json.loads((ROOT/'data/assets/vehicles/fleet_catalog.json').read_bytes())
    registered = catalog.get('models', {}).get(model_id, {})
    visual = registered if visual is None else visual
    spec = registered.get('hydrodynamic_hull', {})
    if (visual.get('hydrodynamic_hull') != spec or
        spec.get('geometry_match') != 'parametric_scenario_proxy' or
        spec.get('allow_scenario_proxy') is not True or
        spec.get('operating_mode') != 'surface_displacement'):
        raise ValueError('No explicitly registered surface-displacement hull proxy for model')
    path = (ROOT/spec.get('file', '')).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file() or path.stat().st_size > 1024*1024 or digest(path) != spec.get('sha256'):
        raise ValueError('Unsafe, missing or stale scenario hull proxy')
    from marine_hull_profiles import load_proxy
    data = load_proxy(path, allow_scenario_proxy=True)
    part = registered.get('parts', {}).get('Body', {})
    if (data.get('model_id') != model_id or data['source_fbx'] != part.get('file') or
        data['source_fbx_sha256'] != part.get('sha256')):
        raise ValueError('Scenario hull proxy does not bind the selected prepared visual')
    if abs(data['draft_m']-registered.get('draft_m', -1)) > 1e-9:
        raise ValueError('Scenario hull and visual waterline drafts differ')
    return data

def refined_surface(data, spacing):
    """Conforming planar subdivision of each actual source triangle.

    Shared-edge points use the same subdivisions. Interior points lie on the
    original plane; this changes quadrature resolution, never hull shape.
    """
    if not math.isfinite(spacing) or not .15 <= spacing <= 10:
        raise ValueError('Unsupported hull panel spacing')
    source = np.asarray(data['vertices_m'], dtype=float)
    vertices = []; indices = {}; faces = []
    for triangle_index,triangle in enumerate(data['triangles']):
        a,b,c = source[triangle]
        x = b-a; x /= np.linalg.norm(x)
        normal = np.cross(b-a,c-a); area2 = np.linalg.norm(normal)
        if area2 < 1e-10:
            raise ValueError('Degenerate source hull face')
        normal /= area2; y = np.cross(normal,x)
        local = np.array([[0,0], [np.linalg.norm(b-a),0], [(c-a)@x,(c-a)@y]])
        points = [];global_points=[];point_keys=[]
        for ia,ib in zip(triangle,triangle[1:]+triangle[:1]):
            lo,hi=sorted((ia,ib));edge=source[hi]-source[lo]
            n=max(1,math.ceil(np.linalg.norm(edge)/spacing))
            for i in range(n):
                canonical=i if ia==lo else n-i
                v=source[lo]+edge*canonical/n
                points.append(np.array([(v-a)@x,(v-a)@y]));global_points.append(v)
                key=('vertex',lo if canonical==0 else hi) if canonical in (0,n) else ('edge',lo,hi,canonical,n)
                point_keys.append(key)
        inverse = np.linalg.inv(np.column_stack((local[1],local[2])))
        for yy in np.arange(spacing*.6, local[:,1].max(), spacing*.75):
            for xx in np.arange(local[:,0].min()+spacing*.5, local[:,0].max(), spacing*.85):
                uv = inverse @ [xx,yy]
                if uv.min() > .02 and uv.sum() < .98:
                    points.append(np.array([xx,yy]))
                    global_points.append(a+x*xx+y*yy);point_keys.append(('interior',triangle_index,len(point_keys)))
        points = np.asarray(points)
        local_indices = []
        for v,key in zip(global_points,point_keys,strict=True):
            if key not in indices:
                indices[key] = len(vertices); vertices.append(tuple(v))
            local_indices.append(indices[key])
        for tri in Delaunay(points).simplices:
            p,q,r = points[tri]
            cross = np.cross(np.r_[q-p,0],np.r_[r-p,0])[2]
            if abs(cross) < 1e-12:
                continue
            tri = tri if cross > 0 else tri[::-1]
            faces.append([local_indices[i] for i in tri])
    vertices = np.asarray(vertices); faces = np.asarray(faces,dtype=int)
    edges = np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    _, counts = np.unique(edges,axis=0,return_counts=True)
    if (counts != 2).any():
        raise ValueError('Refinement lost closed-manifold connectivity')
    signed_volume = np.einsum('ij,ij->i',vertices[faces[:,0]],np.cross(vertices[faces[:,1]],vertices[faces[:,2]])).sum()/6
    if signed_volume <= 0:
        raise ValueError('Hull normals are not outward')
    return vertices,faces

def make_body(data, spacing):
    import capytaine as cpt
    v,f = refined_surface(data,spacing)
    mesh = cpt.Mesh(vertices=v,faces=quad_panels(v,f),name=data['model_id']).immersed_part()
    # Scenario loading prior: CG above the actual buoyancy centre, 0.1 draft
    # above waterline. Source triangulation has a small transverse asymmetry;
    # matching its CB horizontally defines an upright equilibrium.
    cb = mesh.center_of_buoyancy
    cg = np.array([cb[0],cb[1],.1*data['draft_m']])
    lid=mesh.generate_lid(z=-.01*data['draft_m'],faces_max_radius=spacing*.8)
    body = cpt.FloatingBody(mesh=mesh, lid_mesh=lid, dofs=cpt.rigid_body_dofs(only=['Heave','Roll','Pitch'],rotation_center=cg),
                            center_of_mass=cg,mass=1025.*mesh.volume,name=data['model_id'])
    return body

def quad_panels(vertices, triangles):
    """Merge only coplanar adjacent triangles into convex quadrangle panels.

    Reduces dense BEM storage/solve cost without smoothing the authored hull.
    The original triangle surface remains the geometric authority.
    """
    v=vertices;f=triangles;edges={};candidates=[]
    cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    normals=cross/np.linalg.norm(cross,axis=1)[:,None]
    for i,face in enumerate(f):
        for a,b in zip(face,np.roll(face,-1)):
            edge=tuple(sorted((int(a),int(b))))
            if edge not in edges:
                edges[edge]=i;continue
            j=edges[edge]
            if normals[i]@normals[j] < 1-1e-12:
                continue
            ids=sorted(set(f[i])|set(f[j]))
            if len(ids)!=4:
                continue
            points=v[ids];centre=points.mean(axis=0);normal=normals[i]
            if abs((points-centre)@normal).max()>1e-8:
                continue
            x=points[0]-centre;x/=np.linalg.norm(x);y=np.cross(normal,x)
            order=np.argsort(np.arctan2((points-centre)@y,(points-centre)@x))
            ids=np.asarray(ids)[order];p=v[ids];e=np.roll(p,-1,axis=0)-p
            if (np.cross(e,np.roll(e,-1,axis=0))@normal<=1e-12).any():
                continue
            area=np.linalg.norm(cross[[i,j]],axis=1).sum()*.5
            quality=np.square(e).sum()/area
            if quality<20:
                candidates.append((quality,i,j,ids.tolist()))
    used=set();panels=[]
    for _,i,j,ids in sorted(candidates):
        if i not in used and j not in used:
            used.update((i,j));panels.append(ids)
    panels.extend([*face,int(face[-1])] for i,face in enumerate(f) if i not in used)
    return np.asarray(panels,dtype=int)
