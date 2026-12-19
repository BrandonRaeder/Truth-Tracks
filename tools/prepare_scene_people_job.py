"""Original MIT staged UI worker: status around the unchanged people backend.

This does not launch Unreal, select an asset, publish a catalog, alter a scene,
or change existing clips. It creates one new Saved/PeopleClips job's outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').is_file())
sys.path.insert(0,str(ROOT/'tools'))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def status(path,value):
    temporary=path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    for attempt in range(4):
        try:temporary.replace(path);return
        except PermissionError:
            if attempt==3:raise
            time.sleep((.05,.1,.2)[attempt])


def execute(args,prepare=None):
    scene=args.scene.resolve();job=args.job_root.resolve()
    if not scene.is_relative_to(ROOT) or not scene.is_file() or not job.is_relative_to(ROOT/'Saved/PeopleClips') or not job.is_dir():
        raise ValueError('UI worker requires an existing project scene and new owned Saved/PeopleClips job directory')
    if (job/'status.json').exists() or (job/'clip').exists():raise ValueError('UI job output already exists; never overwrite prior evidence')
    if not re.fullmatch('[0-9a-f]{64}',args.request_key) or not re.fullmatch('[0-9a-f]{64}',args.scene_sha256):raise ValueError('Invalid request/scene identity')
    snapshot=dict(request_key=args.request_key,scene_sha256=args.scene_sha256,count=args.count,seed=args.seed,duration_s=args.duration,sample_hz=60,
        terrain_mode=args.terrain_mode,surface='auto',placement_radius_m=args.placement_radius,stature_range_m=[args.min_stature,args.max_stature])
    target=job/'status.json';status(target,dict(phase='preparing',passed=False,message='Placing people on verified scene surfaces...',request=snapshot))
    try:
        if digest(scene)!=args.scene_sha256:raise ValueError('Pending people scene changed before preparation; select Start again')
        if prepare is None:
            from prepare_scene_people import prepare
        result=prepare(scene,job/'clip',count=args.count,seed=args.seed,duration=args.duration,hz=60,surface='auto',terrain_mode=args.terrain_mode,
            placement_radius=args.placement_radius,min_stature=args.min_stature,max_stature=args.max_stature)
        if not result.get('passed') or result['scene_sha256']!=args.scene_sha256:raise ValueError('People preparation did not certify the requested scene')
        clip=(ROOT/result['clip_file']).resolve()
        if not clip.is_relative_to(job/'clip') or digest(clip)!=result['clip_sha256']:raise ValueError('People worker clip identity differs from actual output')
        status(target,dict(phase='complete',passed=True,message='People prepared. Checking normal-human asset and starting the requested mode.',request=snapshot,
            clip_file=result['clip_file'],clip_sha256=result['clip_sha256'],preparation_report=(job/'clip/preparation_report.json').relative_to(ROOT).as_posix(),
            worker_sha256=digest(__file__)))
        return 0
    except Exception as error:
        status(target,dict(phase='error',passed=False,message=str(error),request=snapshot));return 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--scene-sha256',required=True)
    p.add_argument('--job-root',type=Path,required=True);p.add_argument('--request-key',required=True);p.add_argument('--count',type=int,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--duration',type=float,required=True);p.add_argument('--terrain-mode',choices=['native','runtime'],required=True)
    p.add_argument('--placement-radius',type=float,required=True);p.add_argument('--min-stature',type=float,required=True);p.add_argument('--max-stature',type=float,required=True)
    raise SystemExit(execute(p.parse_args()))
