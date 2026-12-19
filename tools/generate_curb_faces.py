"""Close exposed sidewalk edges without changing any drivable surface.

Boundary edges come from the conforming sidewalk triangle mesh, including
holes. Heights retain the existing 18 cm sidewalk offset. These are inferred
vertical curb/retaining faces, not surveyed curbs or accessible curb ramps.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from refine_terrain_surface import terrain_heights


def boundary_loops(mesh):
    vertices=np.asarray(mesh['vertices'],dtype=float)
    faces=np.asarray(mesh['triangles'],dtype=np.int64).reshape(-1,3)
    edges={};next_in_face={}
    for face in faces:
        # Existing meshing rounds XY to micrometres. A narrow sliver may
        # collapse during that rounding; it has no surface boundary to close.
        a,b,c=vertices[face,:2]
        if abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))<1e-12:continue
        for i,(a,b) in enumerate(zip(face,np.roll(face,-1))):
            a,b=int(a),int(b)
            if a==b:raise ValueError('Degenerate sidewalk edge')
            key=tuple(sorted((a,b)))
            edges.setdefault(key,[]).append((a,b))
            if (a,b) in next_in_face:raise ValueError('Repeated oriented sidewalk edge')
            next_in_face[(a,b)]=(b,int(face[(i+2)%3]))
    boundary=set()
    for incident in edges.values():
        if len(incident)==2:
            if incident[0]!=incident[1][::-1]:raise ValueError('Inconsistent sidewalk winding')
            continue
        if len(incident)!=1:raise ValueError('Non-manifold sidewalk mesh')
        boundary.add(incident[0])
    # Follow each triangle fan at a boundary vertex. Point-touching polygons
    # can share an index but must retain separate loops rather than crossing
    # arbitrarily to another outgoing edge at that point.
    following={}
    for edge in boundary:
        candidate=next_in_face[edge];visited=set()
        while candidate not in boundary:
            if candidate in visited or candidate[::-1] not in next_in_face:raise ValueError('Open sidewalk triangle fan')
            visited.add(candidate);candidate=next_in_face[candidate[::-1]]
        following[edge]=candidate
    if len(set(following.values()))!=len(boundary):raise ValueError('Ambiguous sidewalk boundary fans')
    loops=[]
    while boundary:
        start=min(boundary);edge=start;loop=[]
        while True:
            boundary.remove(edge);loop.append(edge);edge=following[edge]
            if edge==start:break
        if len(loop)<3:raise ValueError('Invalid sidewalk boundary loop')
        # Ignore zero-length XY edges only by rejecting malformed source data.
        if any(np.linalg.norm(vertices[b,:2]-vertices[a,:2])<1e-8 for a,b in loop):
            raise ValueError('Zero-length sidewalk boundary')
        loops.append(loop)
    return loops


def generate(scene):
    sidewalk=scene['road_surfaces']['sidewalk'];terrain=scene['terrain']
    result={'vertices':[],'triangles':[],'uv_m':[],'baked_terrain_height':True,
            'absolute_height':True,'source':'Exposed boundary of inferred sidewalk mesh; 18 cm sidewalk top, base embedded 2 cm into source DEM',
            'limitations':['Vertical inferred faces; no surveyed curb profile, bevels, gutters or ramps','Road grading can expose retaining faces; terrain excavation/fill is not implemented','Bridge/tunnel separation is still pending in the road generator']}
    if not sidewalk['vertices']:
        result['audit']={'loops':0,'boundary_edges':0,'side_triangles':0,'max_face_height_m':0}
        return result
    v=np.asarray(sidewalk['vertices'],dtype=float)
    ground=terrain_heights(terrain,v)
    top=(v[:,2] if sidewalk.get('baked_terrain_height') else ground)+.18
    bottom=np.minimum(ground-.02,top-.02)
    loops=boundary_loops(sidewalk);length=0
    for loop in loops:
        distance=0.
        for a,b in loop:
            span=float(np.linalg.norm(v[b,:2]-v[a,:2]));start=len(result['vertices'])
            result['vertices'].extend([[*v[a,:2],top[a]],[*v[a,:2],bottom[a]],
                                       [*v[b,:2],bottom[b]],[*v[b,:2],top[b]]])
            result['uv_m'].extend([[distance,-top[a]],[distance,-bottom[a]],
                                  [distance+span,-bottom[b]],[distance+span,-top[b]]])
            result['triangles'].extend([start,start+1,start+2,start,start+2,start+3])
            distance+=span
        length+=distance
    result['audit']={'loops':len(loops),'boundary_edges':sum(map(len,loops)),
                     'boundary_length_m':length,'side_triangles':len(result['triangles'])//3,
                     'max_face_height_m':float((top-bottom).max()),
                     'sidewalk_geometry_sha256':hashlib.sha256(json.dumps(sidewalk,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    return result


def prepare(path):
    scene=json.loads(path.read_text())
    scene['road_surfaces']['curbs']=generate(scene)
    path.write_text(json.dumps(scene,separators=(',',':')))
    return scene['road_surfaces']['curbs']['audit']


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);args=parser.parse_args()
    print(json.dumps(prepare(args.scene)))
