"""Original scene-bound street-level human camera with terrain/building checks.

Finite-time geometry only; actual native frames remain the visibility gate.
Does not modify the human clip, scene, native code or existing camera outputs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point,Polygon,LineString
from scipy.spatial.transform import Rotation

from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights
from rendered_terrain_height import RenderedHeight

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SceneOcclusion:
    def __init__(self,scene):
        self.terrain=render_terrain(scene);self.rendered=RenderedHeight(self.terrain,native=True)
        self.polygons=[];self.prisms=[]
        for building in scene.get('buildings',[]):
            roof=building.get('roof_detail',{});ring=roof.get('wall_ring',building['footprint'])
            polygon=Polygon([p[:2] for p in ring]).buffer(.08)
            heights=terrain_heights(self.terrain,np.asarray(ring)[:,:2])
            base=float(max(heights));roof_z=max((p[2] for p in roof.get('vertices',[])),default=building['height_m'])
            self.polygons.append(polygon)
            self.prisms.append(dict(id=building['id'],bottom_m=float(min(heights)-.2),top_m=base+roof_z+.3))
        self.tree=shapely.STRtree(self.polygons)
        self.trunks=np.asarray([x['position'][:2] for x in scene.get('vegetation',{}).get('instances',[])],dtype=float).reshape(-1,2)

    def camera_ground(self,xy):
        t=self.terrain;x,y=xy
        if not(t['west_m']+.5<x<t['east_m']-.5 and t['south_m']+.5<y<t['north_m']-.5):return None
        if len(self.tree.query(Point(x,y).buffer(.4),predicate='intersects')):return None
        if len(self.trunks) and np.min(np.linalg.norm(self.trunks-xy,axis=1))<.65:return None
        return float(self.rendered.height(np.asarray([xy]))[0])

    def building_blockers(self,eye,targets):
        blockers=[]
        for target in targets:
            line=LineString([eye[:2],target[:2]]);direction=target-eye;den=float(direction[:2]@direction[:2])
            if den<1e-12:continue
            for index in self.tree.query(line,predicate='intersects'):
                hit=line.intersection(self.polygons[index]);prism=self.prisms[index]
                parts=list(hit.geoms) if hasattr(hit,'geoms') else [hit]
                for part in parts:
                    if part.is_empty:continue
                    coordinates=list(part.coords)
                    q=[float((np.asarray(p[:2])-eye[:2])@direction[:2]/den) for p in coordinates]
                    z=[eye[2]+u*direction[2] for u in (min(q),max(q))]
                    if max(z)>=prism['bottom_m'] and min(z)<=prism['top_m']:
                        blockers.append(prism['id']);break
        return sorted(set(blockers))

    def terrain_clearance(self,eye,targets):
        segments=np.stack([np.broadcast_to(eye,targets.shape),targets],axis=1)
        probes=self.rendered.segment_probes(segments)
        clearance=probes[:,2]-self.rendered.height(probes[:,:2])
        return float(clearance.min()),len(probes)


def project(eye,target,points,focal=28.):
    forward=target-eye;forward/=np.linalg.norm(forward)
    left=np.cross([0.,0.,1.],forward);left/=np.linalg.norm(left);up=np.cross(forward,left)
    delta=points-eye;depth=delta@forward
    if np.any(depth<=0):return math.inf,None
    x=(delta@left)/(depth*(18/focal));y=(delta@up)/(depth*((18*9/16)/focal))
    # Add a15cm body/head envelope beyond landmark centres.
    margin=.15/(depth*((18*9/16)/focal))
    maximum=float(np.max(np.maximum(abs(x),abs(y))+margin))
    rotation=Rotation.from_matrix(np.column_stack((forward,left,up))).as_quat().tolist()
    return maximum,rotation


def prepare(scene,clip):
    occlusion=SceneOcclusion(scene)
    frames=clip['frames'];indices=np.linspace(0,len(frames)-1,97,dtype=int)
    data=np.asarray([[p['joints'] for p in frames[i]['actors']] for i in indices])
    points=data.reshape(-1,3);target=(points.min(axis=0)+points.max(axis=0))*.5
    target[2]=float(np.median(points[:,2]))
    visible=[clip['joint_names'].index(n) for n in ('head','pelvis','ankle_left','ankle_right')]
    targets=data[:,:,visible,:].copy();targets[:,:,2:,2]+=.07
    targets=targets.reshape(-1,3)
    coarse=targets.reshape(97,-1,3)[::12].reshape(-1,3)
    candidates=[];rejected=dict(camera_containment=0,framing=0,building=0,terrain=0)
    for distance in (18.,25.,35.,45.,55.,70.):
        for angle in np.arange(0,360,15):
            r=math.radians(float(angle));xy=target[:2]+distance*np.array([math.cos(r),math.sin(r)])
            ground=occlusion.camera_ground(xy)
            if ground is None:rejected['camera_containment']+=1;continue
            eye=np.r_[xy,ground+2.3]
            maximum,rotation=project(eye,target,points)
            if maximum>.87:rejected['framing']+=1;continue
            if occlusion.building_blockers(eye,coarse):rejected['building']+=1;continue
            clearance,_=occlusion.terrain_clearance(eye,coarse)
            if clearance<.025:rejected['terrain']+=1;continue
            blockers=occlusion.building_blockers(eye,targets)
            if blockers:rejected['building']+=1;continue
            clearance,probes=occlusion.terrain_clearance(eye,targets)
            if clearance<.025:rejected['terrain']+=1;continue
            candidate=dict(position_enu_m=eye.tolist(),look_at_enu_m=target.tolist(),orientation_xyzw_enu=rotation,
                focal_length_mm=28.,aspect_ratio=16/9,camera_ground_height_m=ground,camera_height_above_native_terrain_m=2.3,
                maximum_absolute_ndc_with_15cm_margin=maximum,minimum_native_terrain_los_clearance_m=clearance,
                terrain_ray_probes=probes,building_los_blockers=blockers,building_containment=False,
                horizontal_distance_to_population_centre_m=distance)
            candidates.append(candidate)
        if candidates:break
    if not candidates:raise ValueError('No clear bounded street-level camera; choose a different corridor or camera policy')
    # Prefer greater projected size while preserving verified framing/clearance.
    selected=max(candidates,key=lambda x:x['maximum_absolute_ndc_with_15cm_margin'])
    pose=dict(position_enu_m=selected['position_enu_m'],orientation_xyzw_enu=selected['orientation_xyzw_enu'])
    path=dict(version=1,duration_s=clip['duration_s'],start=pose,end=pose)
    return path,dict(passed=True,selected=selected,sampled_times=97,los_targets=len(targets),rejected_candidates=rejected,
        scope='Camera point outside conservatively buffered mapped building volumes/trunks; actual native LOD0 terrain grid and building extrusions tested to head/pelvis/ankles at97 times. Terrain rays include every triangle-boundary crossing. Openings are conservatively treated opaque; facade furniture, vegetation canopy, imported mesh body bounds and GPU visibility still require native image review.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--clip',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise ValueError('Preserve previous camera output')
    scene=json.loads(args.scene.read_bytes());clip=json.loads(args.clip.read_bytes())
    assert sha(args.scene)==clip['scene_sha256']
    path,report=prepare(scene,clip);args.output.write_text(json.dumps(path,indent=2)+'\n',encoding='utf-8')
    report.update(scene_sha256=sha(args.scene),clip_sha256=sha(args.clip),camera_file=args.output.resolve().relative_to(ROOT).as_posix(),camera_sha256=sha(args.output),
        source_sha256={Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))})
    args.output.with_name('camera_clearance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
