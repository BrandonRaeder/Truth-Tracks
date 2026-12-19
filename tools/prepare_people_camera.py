"""Original bounded camera for chosen people on explicit native/runtime terrain.

Reuses the unchanged scene occlusion/projection helpers. This only creates new
camera/report files; full population remains active in the referenced clip.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

from prepare_human_camera import ROOT,SceneOcclusion,project,sha
from prepare_scene_people import Support
from rendered_terrain_height import RenderedHeight
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights
from people_context_obstacles import context_building_obstacles,dependency


class PeopleSceneOcclusion(SceneOcclusion):
    """Current people camera only: unchanged core prisms plus admitted context.

    Cache this private DEM once before repeated core-building height queries.
    The legacy camera constructor and original scene remain unchanged.
    """
    def __init__(self,scene,validated_context=None):
        self.terrain=render_terrain(scene)
        self.terrain['heights_m']=np.asarray(self.terrain['heights_m'])
        self.rendered=RenderedHeight(self.terrain,native=True)
        self.polygons=[];self.prisms=[]
        for building in scene.get('buildings',[]):
            roof=building.get('roof_detail',{});ring=roof.get('wall_ring',building['footprint'])
            polygon=Polygon([p[:2] for p in ring]).buffer(.08)
            heights=terrain_heights(self.terrain,np.asarray(ring)[:,:2])
            base=float(max(heights));roof_z=max((p[2] for p in roof.get('vertices',[])),default=building['height_m'])
            self.polygons.append(polygon)
            self.prisms.append(dict(id=building['id'],bottom_m=float(min(heights)-.2),top_m=base+roof_z+.3))
        if validated_context is None:
            _,validated_context=context_building_obstacles(scene,root=ROOT)
        self.context_receipt=validated_context
        self.context_prism_count=0
        if validated_context['enabled']:
            raw,receipt=dependency(scene['surroundings']['features'],'data/context_features',ROOT)
            if receipt!=validated_context['features']:raise ValueError('Camera context changed after support validation')
            for building in json.loads(raw)['buildings']:
                rings=building['wall_rings']
                polygon=Polygon([p[:2] for p in rings[0]],[[p[:2] for p in ring] for ring in rings[1:]]).buffer(.08)
                heights=[p[2] for ring in rings for p in ring];tops=[p[3] for ring in rings for p in ring]
                roof=building.get('roof_vertices',[])
                if not isinstance(roof,list) or len(roof)>50000:raise ValueError('Invalid context roof LOS bounds')
                for vertex in roof:
                    if not isinstance(vertex,list) or len(vertex)!=3 or not all(isinstance(x,(int,float)) and math.isfinite(x) and abs(x)<=50000 for x in vertex):
                        raise ValueError('Invalid context roof LOS vertex')
                self.polygons.append(polygon)
                self.prisms.append(dict(id=building['id'],bottom_m=min(heights)-.2,top_m=max(tops+[p[2] for p in roof])+.3))
                self.context_prism_count+=1
        self.tree=shapely.STRtree(self.polygons)
        self.trunks=np.asarray([x['position'][:2] for x in scene.get('vegetation',{}).get('instances',[])],dtype=float).reshape(-1,2)


def prepare(scene,clip,target_ids,terrain_mode):
    if terrain_mode not in ('native','runtime'):raise ValueError('Explicit terrain mode required')
    if clip.get('support',{}).get('terrain_mode')!=terrain_mode:
        raise ValueError('Camera/clip terrain mode mismatch')
    identities=[actor['id'] for actor in clip['actors']]
    if not target_ids or len(set(target_ids))!=len(target_ids) or any(x not in identities for x in target_ids):
        raise ValueError('Choose distinct actual clip actors')
    selected_indices=[identities.index(x) for x in target_ids]
    camera_support=Support(scene,'terrain',terrain_mode)
    occlusion=PeopleSceneOcclusion(scene,camera_support.context_obstacle_receipt)
    occlusion.rendered=RenderedHeight(occlusion.terrain,native=terrain_mode=='native')
    occlusion.terrain['heights_m']=occlusion.rendered.z
    frames=clip['frames'];indices=np.linspace(0,len(frames)-1,97,dtype=int)
    data=np.asarray([[frames[i]['actors'][j]['joints'] for j in selected_indices] for i in indices])
    points=data.reshape(-1,3);target=(points.min(axis=0)+points.max(axis=0))*.5
    target[2]=float(np.median(points[:,2]))
    visible=[clip['joint_names'].index(n) for n in ('head','pelvis','ankle_left','ankle_right')]
    targets=data[:,:,visible,:].copy();targets[:,:,2:,2]+=.07
    targets=targets.reshape(-1,3);coarse=targets.reshape(97,-1,3)[::12].reshape(-1,3)
    raw_los_targets=len(targets)
    # Exact duplicate endpoints are identical rays; retain every distinct pose.
    targets=np.unique(targets,axis=0);coarse=np.unique(coarse,axis=0)
    rejected=dict(camera_containment=0,framing=0,building=0,terrain=0)
    candidates=[]
    for distance in (18.,25.,35.,45.,55.,70.,90.,120.):
        for angle in np.arange(0,360,15):
            radians=math.radians(float(angle));xy=target[:2]+distance*np.array([math.cos(radians),math.sin(radians)])
            ground=occlusion.camera_ground(xy)
            if ground is None or not camera_support.walkable(float(xy[0]),float(xy[1]),.4):
                rejected['camera_containment']+=1;continue
            eye=np.r_[xy,ground+2.3];maximum,rotation=project(eye,target,points)
            if maximum>.84:rejected['framing']+=1;continue
            if occlusion.building_blockers(eye,coarse):rejected['building']+=1;continue
            clearance,_=occlusion.terrain_clearance(eye,coarse)
            if clearance<.025:rejected['terrain']+=1;continue
            blockers=occlusion.building_blockers(eye,targets)
            if blockers:rejected['building']+=1;continue
            clearance,probes=occlusion.terrain_clearance(eye,targets)
            if clearance<.025:rejected['terrain']+=1;continue
            candidates.append(dict(position_enu_m=eye.tolist(),look_at_enu_m=target.tolist(),orientation_xyzw_enu=rotation,
                focal_length_mm=28.,aspect_ratio=16/9,camera_ground_height_m=ground,camera_height_above_rendered_terrain_m=2.3,
                maximum_absolute_ndc_with_15cm_margin=maximum,minimum_rendered_terrain_los_clearance_m=clearance,
                terrain_ray_probes=probes,building_los_blockers=blockers,building_containment=False,
                known_ground_obstacle_containment=False,horizontal_distance_to_target_centre_m=distance))
        if candidates:break
    if not candidates:raise ValueError('No clear bounded camera for supplied targets')
    selected=max(candidates,key=lambda item:item['maximum_absolute_ndc_with_15cm_margin'])
    pose=dict(position_enu_m=selected['position_enu_m'],orientation_xyzw_enu=selected['orientation_xyzw_enu'])
    camera=dict(version=1,duration_s=clip['duration_s'],start=pose,end=pose)
    return camera,dict(passed=True,selected=selected,terrain_mode=terrain_mode,target_actor_ids=target_ids,
        active_actor_ids=identities,other_actor_visibility_guaranteed=False,sampled_times=97,los_targets=len(targets),
        distinct_sampled_times=len(np.unique(indices)),raw_los_targets=raw_los_targets,
        context_occlusion=dict(dependencies=occlusion.context_receipt,prisms=occlusion.context_prism_count,xy_wall_margin_m=.08,vertical_margin_m=[.2,.3],courtyard_holes_preserved=True),
        rejected_candidates=rejected,scope='Explicit rendered LOD0 terrain triangle crossings and core/admitted-context building extrusions checked to target head/pelvis/ankles at97 sampled times. Exact duplicate ray endpoints evaluated once. Camera outside known ground obstacle footprints; context courtyard holes preserved, facade openings conservatively opaque. Full population remains active; only selected targets are framed. Vegetation canopy, unrepresented furniture, body skin bounds and actual GPU visibility require native image review.')


def write(scene_path,clip_path,output,target_ids,terrain_mode):
    scene_path,clip_path,output=[Path(x).resolve() for x in (scene_path,clip_path,output)]
    if any(not p.is_relative_to(ROOT) for p in (scene_path,clip_path,output)) or output.exists():
        raise ValueError('Require project-local inputs and a fresh camera output directory')
    scene=json.loads(scene_path.read_bytes());clip=json.loads(clip_path.read_bytes())
    if sha(scene_path)!=clip['scene_sha256']:raise ValueError('Scene/clip source identity mismatch')
    camera,report=prepare(scene,clip,target_ids,terrain_mode)
    output.mkdir(parents=True);camera_path=output/'camera.json'
    camera_path.write_text(json.dumps(camera,indent=2)+'\n',encoding='utf-8')
    sources=['tools/prepare_people_camera.py','tools/prepare_human_camera.py','tools/prepare_scene_people.py',
        'tools/rendered_terrain_height.py','tools/grade_roads.py','tools/refine_terrain_surface.py','tools/landscape_height_encoding.py','tools/people_context_obstacles.py']
    report.update(scene_file=scene_path.relative_to(ROOT).as_posix(),scene_sha256=sha(scene_path),
        clip_file=clip_path.relative_to(ROOT).as_posix(),clip_sha256=sha(clip_path),
        camera_file=camera_path.relative_to(ROOT).as_posix(),camera_sha256=sha(camera_path),
        source_sha256={name:sha(ROOT/name) for name in sources})
    (output/'camera_clearance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,required=True);parser.add_argument('--clip',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--target-id',action='append',required=True)
    parser.add_argument('--terrain-mode',choices=['native','runtime'],required=True);args=parser.parse_args()
    print(json.dumps(write(args.scene,args.clip,args.output,args.target_id,args.terrain_mode),indent=2))
