"""Additive seeded adult population fixture using the unchanged human clip API.

One verified long corridor with separated schedules; not crowd avoidance.
The original clip generator and existing v2 outputs are never modified.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString,Polygon

from human_motion import actor_variation
from prepare_human_clip import ROOT, SceneSupport, auto_route, canonical, prepare, sha


def value(identity,seed,channel):
    return int.from_bytes(hashlib.sha256(f'human_population_v1/{seed}/{identity}/{channel}'.encode()).digest()[:8],'big')/2**64


def appearance(identity,seed):
    prior=actor_variation(identity,seed);stature=prior['stature_m'];scale=stature/1.75
    colors=dict(
        skin=[(.16,.07,.035),(.28,.13,.065),(.38,.20,.12),(.50,.31,.19),(.68,.43,.29)],
        shirt=[(.055,.12,.24),(.04,.23,.19),(.31,.045,.045),(.38,.27,.065),(.18,.19,.21),(.22,.12,.28)],
        trousers=[(.055,.065,.085),(.08,.105,.15),(.19,.16,.11),(.12,.13,.14)],
        hair=[(.018,.012,.008),(.065,.025,.01),(.18,.085,.025),(.34,.27,.15),(.25,.26,.27)],
        shoe=[(.018,.02,.025),(.055,.035,.025),(.12,.12,.11)])
    palette={name:list(options[min(len(options)-1,int(value(identity,seed,name)*len(options)))]) for name,options in colors.items()}
    return dict(stature_m=stature,stride_m=prior['stride_m']*scale,palette=palette,
        size_seed=seed,size_model='Seeded bounded adult1.55–1.90m prior, not demographic statistics',
        canonical_mesh_stature_m=1.75,uniform_mesh_scale=scale,
        wardrobe_style='Fitted short-sleeve shirt, trousers and shoes',hair_style='Prepared source midlength hair; color varies, geometry style currently shared')


def camera_suggestion(scene,clip):
    data=np.asarray([[p['joints'] for p in f['actors']] for f in clip['frames']],dtype=float)
    sampled=data[np.linspace(0,len(data)-1,97,dtype=int)]
    points=sampled.reshape(-1,3)
    low,high=points.min(axis=0),points.max(axis=0);target=(low+high)*.5
    target[2]=float(np.median(points[:,2]))
    first=np.asarray(clip['frames'][0]['actors'][0]['joints'][clip['joint_names'].index('pelvis')])
    last=np.asarray(clip['frames'][-1]['actors'][0]['joints'][clip['joint_names'].index('pelvis')])
    along=last[:2]-first[:2];along/=np.linalg.norm(along);side=np.array([-along[1],along[0]])
    polygons=[Polygon([p[:2] for p in b['footprint']]) for b in scene.get('buildings',[])]
    tree=shapely.STRtree(polygons)
    candidates=[]
    for sign in (-1,1):
        camera=target.copy();camera[:2]+=side*sign*35;camera[2]=float(high[2]+4.)
        hits=sum(len(tree.query(LineString([camera[:2],p[:2]]),predicate='intersects')) for p in sampled[:,:,clip['joint_names'].index('head')].reshape(-1,3))
        forward=(target-camera);forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
        delta=points-camera;depth=delta@forward
        x=(delta@right)/(depth*(36/(2*28)));y=(delta@up)/(depth*((36*9/16)/(2*28)))
        max_ndc=float(max(np.max(np.abs(x)),np.max(np.abs(y))))
        candidates.append(dict(position_enu_m=camera.tolist(),look_at_enu_m=target.tolist(),
            focal_length_mm=28.,aspect_ratio=16/9,landmark_max_abs_ndc=max_ndc,
            all_sampled_landmarks_in_front=bool(np.all(depth>0)),building_footprint_ray_hits=int(hits)))
    selected=min(candidates,key=lambda x:(x['building_footprint_ray_hits'],x['landmark_max_abs_ndc']))
    return dict(selected=selected,candidates=candidates,sample_times=97,
        scope='97 finite-time landmark projections; body/head radius margins, actual imported mesh bounds, native terrain/cloud clearance and true3D occlusion still require root camera/render verification.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42);args=parser.parse_args()
    output=args.output.resolve()
    if output.exists():raise ValueError('Preserve previous population outputs; choose a new folder')
    source_path=ROOT/'tools/prepare_human_clip.py';before=sha(source_path)
    scene=json.loads(args.scene.read_bytes());support=SceneSupport(scene,'sidewalk')
    route=auto_route(scene,support,24.)
    span=math.dist(*route['points_xy_m'])
    actors=[]
    for index in range(4):
        identity='adult_'+str(index);seed=args.seed+index;vary=appearance(identity,seed)
        actor=dict(id=identity,seed=seed,stature_m=vary['stature_m'],stride_m=vary['stride_m'])
        if index<3:actor.update(state='walk',start_distance_m=2.+index*5.,speed_mps=(1.04,1.12,1.0)[index])
        else:actor.update(state='idle',distance_m=span-2.,yaw_offset_rad=.65)
        actors.append(actor)
    route['actors']=actors
    route['population_scope']='Single verified sidewalk corridor; longitudinally separated prepared schedules with sampled inter-person clearance, no active crowd avoidance.'
    request=output.with_name(output.name+'_route.json')
    if request.exists():raise ValueError('Preserve previous route input')
    request.write_bytes(canonical(route))
    result=prepare(args.scene,output,12.,120,request)
    target=output/'human_clip.json';clip=json.loads(target.read_bytes())
    for header in clip['actors']:
        vary=appearance(header['id'],header['seed'])
        header['palette']=vary.pop('palette');header['appearance']=vary
    clip['source_sha256'][Path(__file__).relative_to(ROOT).as_posix()]=sha(Path(__file__))
    clip['support']['terrain_mode']='native'
    clip['support']['support_kind']='prepared_sidewalk_triangles'
    clip['limits'].append('Normal Mike visual selected separately by runtime import proof; original primitive asset remains only the legacy fallback geometry reference. Styles currently share one fitted wardrobe/hair shape, with seeded colors and adult size.')
    target.write_bytes(canonical(clip))
    data=np.asarray([[p['joints'] for p in f['actors']] for f in clip['frames']],dtype=float)
    pelvis=clip['joint_names'].index('pelvis');minimum_pelvis=math.inf;minimum_joint=math.inf
    for a in range(4):
        for b in range(a+1,4):
            minimum_pelvis=min(minimum_pelvis,float(np.min(np.linalg.norm(data[:,a,pelvis,:2]-data[:,b,pelvis,:2],axis=1))))
            minimum_joint=min(minimum_joint,float(np.min(np.linalg.norm(data[:,a,:,None,:]-data[:,b,None,:,:],axis=-1))))
    if minimum_pelvis<1.2 or minimum_joint<.6:raise ValueError('Prepared people schedules overlap')
    assert sha(source_path)==before
    result.update(sha256=sha(target),bytes=target.stat().st_size,actor_variation=[dict(id=h['id'],seed=h['seed'],stature_m=h['stature_m'],stride_m=h['body']['stride_m'],appearance=h['appearance'],palette=h['palette']) for h in clip['actors']],
        unchanged_generator=dict(file=source_path.relative_to(ROOT).as_posix(),sha256_before=before,sha256_after=sha(source_path)),
        pairwise_clearance=dict(sample_hz=120,frames=len(clip['frames']),minimum_pelvis_xy_m=minimum_pelvis,
            minimum_landmark_pair_distance_m=minimum_joint,scope='Sampled separated schedules; not swept-body collision/active avoidance proof'),
        camera_suggestion=camera_suggestion(scene,clip),native_normal_human_rendered=False)
    (output/'preparation_report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
