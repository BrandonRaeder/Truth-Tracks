"""Validate the actual Unreal CSV outputs; optionally compare repeated runs."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

def validate_poses(folder,manifest,tracks):
    errors=[]
    if manifest.get('vehicle_pose_file')!='vehicle_poses.csv':return ['Unsupported vehicle pose filename']
    path=folder/'vehicle_poses.csv'
    if not path.is_file():return ['Missing vehicle pose output']
    try:
        with path.open(encoding='utf-8-sig',newline='') as stream:poses=list(csv.DictReader(stream))
        if len(poses)!=len(tracks):errors.append('Vehicle pose count differs from tracks')
        invalid=0
        for p,t in zip(poses,tracks):
            required=[f'{kind}_{wheel}_{unit}' for kind,unit in (('travel','m'),('gap','m'),('spin','rad')) for wheel in ('fl','fr','rr','rl')]+['steer_fl_rad','steer_fr_rad']
            if any(k not in p for k in required):errors.append('Missing articulated wheel fields');break
            if any(p[k]!=t[k] for k in ('frame','time_s','target_id')):errors.append('Vehicle pose/track timestamp or ID mismatch');break
            numbers={k:float(v) for k,v in p.items() if k!='target_id'}
            if not all(math.isfinite(v) for v in numbers.values()):errors.append('Nonfinite vehicle pose');break
            if any(abs(numbers[a+'_m']-float(t[a+'_m']))>1e-6 for a in ('east','north','up')):errors.append('Vehicle origin differs from track position');break
            if abs(sum(numbers[k]**2 for k in ('qx','qy','qz','qw'))-1)>1e-8:errors.append('Vehicle orientation quaternion is not unit length');break
            if numbers['contact_valid'] not in (0,1):errors.append('Invalid vehicle contact flag');break
            if any(abs(numbers['travel_'+w+'_m'])>.120000001 for w in ('fl','fr','rr','rl')):errors.append('Wheel travel exceeds recorded model limit');break
            if numbers['contact_valid']==1 and any(abs(numbers['gap_'+w+'_m'])>=.002 for w in ('fl','fr','rr','rl')):errors.append('Contact flag contradicts recorded wheel gaps');break
            invalid+=numbers['contact_valid']==0
        audit=manifest.get('wheel_support_audit',{})
        if audit.get('samples')!=len(poses) or audit.get('invalid_samples')!=invalid:errors.append('Manifest contact counts differ from pose output')
    except (OSError,ValueError,KeyError,TypeError) as error:errors.append('Invalid vehicle pose output: '+str(error))
    return errors

def validate(folder):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
    with (folder/'tracks.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;rows=list(reader)
    targets = collections.defaultdict(list)
    errors = []
    environment_only=manifest.get('target_count')==0
    if environment_only:
        expected_columns=['frame','time_s','target_id','class','east_m','north_m','up_m','velocity_east_mps','velocity_north_mps','velocity_up_mps','observed_east_m','observed_north_m','observed_up_m']
        if columns!=expected_columns:errors.append('Empty-target recording has missing or invalid track schema')
        if manifest.get('recording_content')!='environment_only':errors.append('Zero targets require explicit environment-only provenance')
        if 'actual_frames' not in manifest:errors.append('Environment-only recording is missing its timeline frame count')
        if rows:errors.append('Environment-only recording contains object tracks')
    if manifest.get('status', 'complete') != 'complete':
        errors.append('Run is not marked complete: '+str(manifest.get('status')))
    noise = []
    for row in rows:
        targets[row['target_id']].append(row)
        for key, value in row.items():
            if key not in {'target_id', 'class'} and not math.isfinite(float(value)):
                errors.append('Nonfinite '+key)
        for axis in ('east', 'north', 'up'):
            noise.append(float(row[f'observed_{axis}_m'])-float(row[f'{axis}_m']))
    variable=manifest.get('target_lifetime_model')=='source_intervals'
    if not variable and len(targets) != manifest['target_count']:
        errors.append('Target count mismatch')
    expected = math.ceil(manifest['duration_s']*manifest['sample_hz']-1e-8)
    if manifest.get('actual_frames',manifest.get('actual_samples_per_target', expected)) != expected:
        errors.append('Manifest actual sample count differs from requested duration')
    max_step = 0
    expected_by_target={}
    if variable:
        for target,intervals in manifest['target_intervals'].items():
            frames=[i for i in range(expected) if any(a-1e-9<=i/manifest['sample_hz']<=b+1e-9 for a,b in intervals)]
            if frames:expected_by_target[target]=frames
        if set(targets)!=set(expected_by_target):errors.append('Visible target set differs from source intervals')
    for target, points in targets.items():
        frames=expected_by_target.get(target,[]) if variable else list(range(expected))
        if len(points) != len(frames):
            errors.append(f'{target}: expected {len(frames)} samples, got {len(points)}')
        for i, row in enumerate(points):
            frame=frames[i] if i<len(frames) else -1
            if int(row['frame']) != frame or abs(float(row['time_s'])-frame/manifest['sample_hz'])>1e-8:
                errors.append(target+': sample sequence/timing mismatch')
            if i and int(row['frame'])==int(points[i-1]['frame'])+1:
                prev = points[i-1]
                delta = math.sqrt(sum((float(row[f'{a}_m'])-float(prev[f'{a}_m']))**2 for a in ('east','north','up')))
                max_step = max(max_step, delta)
    sigma = manifest['position_noise_sigma_m']
    measured = statistics.pstdev(noise) if noise else 0
    if sigma == 0 and any(noise):
        errors.append('Zero-noise configuration produced noise')
    elif sigma and len(noise)>1000 and not .9*sigma<measured<1.1*sigma:
        errors.append('Noise distribution outside smoke-test tolerance')
    if manifest.get('vehicle_pose_file'):errors.extend(validate_poses(folder,manifest,[r for r in rows if r['class']=='car']))
    if manifest.get('fleet_provenance'):
        from fleet_replay import validate_run
        try:validate_run(folder,manifest,rows)
        except (OSError,ValueError,KeyError,TypeError) as error:errors.append('Invalid fleet output: '+str(error))
    return {'run': str(folder), 'rows': len(rows), 'targets': len(targets), 'frames':expected,'samples_per_target': None if variable or environment_only else expected, 'noise_sigma_measured_m': None if environment_only else measured, 'max_displacement_per_frame_m': None if environment_only else max_step, 'sha256': hashlib.sha256((folder/'tracks.csv').read_bytes()).hexdigest(), 'errors': errors, 'passed': not errors}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--identical', action='store_true')
    p.add_argument('--report', type=Path)
    a=p.parse_args()
    results=[validate(r) for r in a.runs]
    same=len({r['sha256'] for r in results})==1
    report={'runs':results,'identical':same,'passed':all(r['passed'] for r in results) and (not a.identical or same)}
    text=json.dumps(report,indent=2)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(text,encoding='utf-8')
    print(text)
    raise SystemExit(0 if report['passed'] else 1)

if __name__=='__main__':
    main()
