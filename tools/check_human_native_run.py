"""Independent original checker of a native human landmark/procedural-body run.

Verifies preserved bytes and actual submitted shoe vertices against independently
evaluated clip interpolation. CPU component readback is not GPU visibility proof.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from check_human_clip import validate as validate_clip

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(clip, actor, time_s):
    sample=max(0.,min(clip['duration_s'],time_s))*clip['sample_hz']
    lower=min(math.floor(sample),len(clip['frames'])-2);u=sample-lower
    a=clip['frames'][lower]['actors'][actor];b=clip['frames'][lower+1]['actors'][actor]
    lerp=lambda x,y:[p+(q-p)*u for p,q in zip(x,y)]
    feet=[]
    for left,right in zip(a['feet'],b['feet']):
        yaw=left['yaw_rad']+math.remainder(right['yaw_rad']-left['yaw_rad'],math.tau)*u
        feet.append(dict(sole=lerp(left['sole_enu_m'],right['sole_enu_m']),yaw=yaw))
    return dict(joints=[lerp(x,y) for x,y in zip(a['joints'],b['joints'])],feet=feet,state=a['state'])


def validate(folder):
    folder=Path(folder).resolve();manifest=json.loads((folder/'manifest.json').read_bytes())
    proof=manifest['human_motion'];clip_file=folder/proof['clip_file']
    if not clip_file.resolve().is_relative_to(folder):raise ValueError('Unsafe preserved clip')
    clip=json.loads(clip_file.read_bytes());actors=clip['actors'];count=len(actors)
    if sha(clip_file)!=proof['clip_sha256']:raise ValueError('Preserved clip hash differs')
    if sha(folder/'human_geometry.json')!=clip['asset_sha256']:raise ValueError('Preserved geometry hash differs')
    if sha(folder/'scene.json')!=clip['scene_sha256']:raise ValueError('Preserved scene hash differs')
    prepared=validate_clip(clip,root=ROOT)
    export=manifest['image_export'];frames=export['actual_frames'];samples=export['temporal_samples']
    fps=export['frame_rate_hz'];exposure=export['exposure_s']
    with (folder/'human_render_samples.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)!=frames*samples*count:raise ValueError('Human shutter coverage differs')
    max_clock=0.;max_mean=0.;max_reported_error=0.
    expected_keys=[(f,s,a['id']) for f in range(frames) for s in range(samples) for a in actors]
    for row,(frame,sample,actor_id) in zip(rows,expected_keys):
        if (int(row['frame']),int(row['sample']),row['target_id'])!=(frame,sample,actor_id):raise ValueError('Human shutter order differs')
        expected_t=frame/fps+(sample+.5)*exposure/samples
        if expected_t>clip['duration_s']+1e-10:raise ValueError('Human clip lacks shutter coverage')
        max_clock=max(max_clock,abs(float(row['time_s'])-expected_t),abs(float(row['actual_human_time_s'])-expected_t))
        if max_clock>5.1e-10:raise ValueError('Human shutter clock differs')
        actor_index=next(i for i,a in enumerate(actors) if a['id']==actor_id)
        pose=evaluate(clip,actor_index,expected_t);scale=actors[actor_index]['stature_m']/1.75
        for side,foot in zip(('left','right'),pose['feet']):
            # Average of the actual four sole-bottom corners is .0525m forward
            # of the declared sole anchor in the original shared shoe geometry.
            expected=[foot['sole'][0]+.0525*scale*math.cos(foot['yaw']),
                      foot['sole'][1]+.0525*scale*math.sin(foot['yaw']),foot['sole'][2]]
            actual=[float(row[side+'_sole_mean_'+axis+'_m']) for axis in ('e','n','u')]
            max_mean=max(max_mean,math.dist(actual,expected))
        max_reported_error=max(max_reported_error,float(row['max_sole_mean_error_m']))
        if any(row[k]!='1' for k in ('mesh_visible','finite_vertices','readback_passed')) or int(row['triangles'])!=648:
            raise ValueError('Human component readback refused')
    if max_mean>1e-7 or max_reported_error>1e-7:raise ValueError('Human actual shoe geometry differs from independently interpolated soles')
    poses=[json.loads(line) for line in (folder/'human_poses.jsonl').read_text().splitlines()]
    track_frames=manifest['actual_frames']
    if len(poses)!=track_frames*count:raise ValueError('Human pose track coverage differs')
    max_joint=0.
    for n,row in enumerate(poses):
        frame=n//count;actor=n%count;t=frame/30.
        if row['frame']!=frame or row['target_id']!=actors[actor]['id'] or abs(row['time_s']-t)>1e-10:raise ValueError('Human pose track clock/order differs')
        expected=evaluate(clip,actor,t)
        if row['state']!=expected['state']:raise ValueError('Human pose state differs')
        max_joint=max(max_joint,max(math.dist(x,y) for x,y in zip(row['joints_enu_m'],expected['joints'])))
    if max_joint>1e-10:raise ValueError('Human exported joints differ')
    with (folder/'tracks.csv').open(newline='') as f:tracks=[r for r in csv.DictReader(f) if r['class']=='human']
    if len(tracks)!=track_frames*count:raise ValueError('Human main track coverage differs')
    pelvis=clip['joint_names'].index('pelvis');max_track=0.;max_velocity=0.
    for n,row in enumerate(tracks):
        frame=n//count;actor=n%count;t=frame/30.
        if int(row['frame'])!=frame or row['target_id']!=actors[actor]['id'] or abs(float(row['time_s'])-t)>5.1e-10:raise ValueError('Human main track order/clock differs')
        p=evaluate(clip,actor,t)['joints'][pelvis]
        max_track=max(max_track,math.dist(p,[float(row[k]) for k in ('east_m','north_m','up_m')]))
        lo=max(0,t-.001);hi=min(clip['duration_s'],t+.001)
        a=evaluate(clip,actor,lo)['joints'][pelvis];b=evaluate(clip,actor,hi)['joints'][pelvis]
        velocity=[(q-p)/(hi-lo) for p,q in zip(a,b)]
        max_velocity=max(max_velocity,math.dist(velocity,[float(row[k]) for k in ('velocity_east_mps','velocity_north_mps','velocity_up_mps')]))
    if max_track>9e-7 or max_velocity>9e-7:raise ValueError('Human pelvis track/velocity differs')
    return dict(schema_version=1,passed=True,run=str(folder),
        bindings={name:sha(folder/name) for name in ('manifest.json','human_motion.json','human_geometry.json','human_render_samples.csv','human_poses.jsonl','tracks.csv')},
        scene_sha256=clip['scene_sha256'],prepared_clip_check=prepared,
        actors=count,rgb_frames=frames,temporal_samples_per_frame=samples,actual_shoe_readback_rows=len(rows),track_rows=len(tracks),
        max_shutter_clock_rounding_error_s=max_clock,max_independent_shoe_mean_error_m=max_mean,
        max_native_reported_shoe_error_m=max_reported_error,max_exported_joint_error_m=max_joint,
        max_pelvis_track_rounding_error_m=max_track,max_velocity_track_rounding_error_mps=max_velocity,
        scope='Actual preserved bytes, complete ordered shutter/track coverage, independent120Hz interpolation and CPU shoe-section readback. Does not prove GPU visibility, terrain penetration between samples, obstacle avoidance or natural motion/art quality.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    result=validate(args.run);args.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
