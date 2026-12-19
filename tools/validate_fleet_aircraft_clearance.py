"""MIT. Independent saved fleet membership and aircraft/ship/wave clearance.

Checks every actual120Hz replay row using native asset bounding boxes. Water
checks maximize the represented four-cascade bilinear height field over each
aircraft's conservative horizontal footprint, not just a few wingtip samples.
No Unreal launch, trajectory modification or manufacturer-calibration claim.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from fleet_assets import CATALOG_BYTE_LIMIT,validate_ship_membership
from fleet_replay import load
from ocean_surface import query
from validate_spectral_pressure import tide_levels
from refine_terrain_surface import terrain_heights

ROOT=Path(__file__).resolve().parents[1]
LENGTHS=(47.3,211.7,947.9,4273.1)
SIGNS=np.asarray(list(itertools.product((-1,1),repeat=3)),float)

def digest(payload):return hashlib.sha256(payload).hexdigest()

def bound_file(root,relative,expected,limit):
    root=Path(root).resolve();path=(root/relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size>limit:raise ValueError('Unsafe/missing/oversized clearance input')
    raw=path.read_bytes()
    if digest(raw)!=expected:raise ValueError('Clearance input SHA differs: '+str(relative))
    return raw

def model_boxes(model):
    """Native UE local ESU box -> conservative body FLU box per visual part."""
    result=[]
    for name,part in model['parts'].items():
        origin=np.asarray(part['bounds_origin_cm'],float);extent=np.asarray(part['bounds_extent_cm'],float)*.01
        position=np.asarray(part['position_flu_m'],float)
        if origin.shape!=(3,) or extent.shape!=(3,) or position.shape!=(3,) or not np.isfinite(np.r_[origin,extent,position]).all() or (extent<0).any():raise ValueError('Invalid native visual box')
        centre=origin*[.01,-.01,.01]
        if part.get('motion','static' if name=='Body' else 'rotor')!='static':
            # Unknown instantaneous rotor phase is conservatively enclosed for
            # all rotations about its declared local pivot. MQ9 is staticBody.
            radius=float(np.linalg.norm(centre+SIGNS*extent,axis=1).max())
            centre=np.zeros(3);extent=np.full(3,radius)
        result.append((centre+position,extent))
    if not result:raise ValueError('No visual boxes')
    return result

def world_boxes(states,local_boxes):
    axes=Rotation.from_quat(states[:,6:10]).as_matrix();result=[]
    for centre,extent in local_boxes:
        world=np.einsum('nij,j->ni',axes,centre)+states[:,:3]
        corners=world[:,None,:]+np.einsum('nij,vj->nvi',axes,SIGNS*extent)
        result.append((world,axes,extent,corners))
    return result

def separation_lower_bound(a,b):
    """Exact15-axis OBB intersection test; positive gaps lower-bound distance."""
    ca,aa,ea,_=a;cb,ab,eb,_=b;delta=cb-ca
    axes=[aa[:,:,i]for i in range(3)]+[ab[:,:,i]for i in range(3)]
    axes += [np.cross(aa[:,:,i],ab[:,:,j])for i in range(3)for j in range(3)]
    gap=np.full(len(ca),-np.inf)
    for axis in axes:
        length=np.linalg.norm(axis,axis=1);valid=length>1e-10;unit=axis/np.maximum(length,1e-30)[:,None]
        ra=np.sum(np.abs(np.einsum('ni,nij->nj',unit,aa))*ea,axis=1)
        rb=np.sum(np.abs(np.einsum('ni,nij->nj',unit,ab))*eb,axis=1)
        value=np.abs(np.sum(delta*unit,axis=1))-ra-rb
        gap=np.maximum(gap,np.where(valid,value,-np.inf))
    return gap

def partition_points(rectangle,grid):
    """All intersections/edges of four periodic FFT bilinear cell grids.

    The sum is bilinear on every rectangle of this union partition. Its maximum
    therefore occurs at a partition corner. This maximizes the entire AABB
    footprint, including interior wave crests, without a guessed sample pitch.
    """
    x0,y0,x1,y1=map(float,rectangle)
    if not np.isfinite([x0,y0,x1,y1]).all() or x0>x1 or y0>y1 or max(abs(x0),abs(y0),abs(x1),abs(y1))>50000:raise ValueError('Aircraft footprint outside ocean query domain')
    def coordinates(low,high):
        values=[low,high]
        for period in LENGTHS:
            pitch=period/grid;start=math.ceil(low/pitch);end=math.floor(high/pitch)
            if end-start>2048:raise ValueError('Aircraft footprint exceeds bounded wave partition budget')
            values.extend(np.arange(start,end+1)*pitch)
        return np.unique(np.clip(values,low,high))
    xs,ys=coordinates(x0,x1),coordinates(y0,y1)
    if len(xs)*len(ys)>65536:raise ValueError('Aircraft footprint exceeds65536 bilinear partition vertices')
    x,y=np.meshgrid(xs,ys);return np.column_stack((x.ravel(),y.ravel()))

def maximum_waves(times,rectangles,forcing,query_function=query):
    if forcing.get('model')!='truthtracks_deep_water_jonswap_fft_v2' or forcing.get('spatial_sampling')!='fft_nodes_iL_over_N_bilinear_periodic':raise ValueError('Unsupported represented wave sampling contract')
    params={key:forcing[key]for key in ('grid','wind_u10_mps','fetch_m','wind_from_deg','seed')}
    maxima=np.full(len(times),-np.inf);points_total=0;frames_submitted=0;calls=0;build=None
    # A frame can need more than4096 union-grid vertices. Bounded spatial/time
    # packets preserve every point and all times; padding repeats a valid point.
    for start in range(0,len(times),128):
        stop=min(start+128,len(times));points=[partition_points(r,params['grid'])for r in rectangles[start:stop]]
        points_total+=sum(map(len,points))
        if points_total>25000000:raise ValueError('Wave clearance exceeds25million actual partition vertices')
        for offset in range(0,max(map(len,points)),4096):
            width=min(4096,max(map(len,points))-offset);positions=np.empty((stop-start,width,2))
            for row,p in enumerate(points):
                positions[row]=p[0];part=p[offset:offset+width];positions[row,:len(part)]=part
            values,proof=query_function(np.asarray(times[start:stop]),positions,**params)
            if values.shape!=(stop-start,width,3) or not np.isfinite(values).all():raise ValueError('Invalid ocean maximum query output')
            maxima[start:stop]=np.maximum(maxima[start:stop],values[:,:,0].max(axis=1));frames_submitted+=stop-start;calls+=1
            if build is None:build=proof.get('build')
            elif proof.get('build')!=build:raise ValueError('Ocean query build changed during clearance validation')
    return maxima,dict(model=forcing['model'],actual_partition_vertices=points_total,query_calls=calls,
        fft_frames_submitted=frames_submitted,cascade_lengths_m=LENGTHS,build=build,
        method='Exact maximum of the represented bilinear four-cascade source height over the conservative horizontal aircraftbox footprint at each recorded120Hztime; partition-grid corner enumeration',
        limitations='Double precision CPU source field, not an independent GPU readback or the final tessellated renderer surface. No between-row temporal guarantee, optical spray volume, breaking/overturning geometry or shallow-water claim.')

def validate(directory,scene_path,plan):
    directory=Path(directory).resolve();scene_path=Path(scene_path).resolve()
    spec=json.loads((directory/'manifest.json').read_bytes());scene_raw=scene_path.read_bytes();scene=json.loads(scene_raw)
    if digest(scene_raw)!=spec['scene_sha256']:raise ValueError('Aircraft clearance scene differs from prepared clip')
    if spec['sample_hz']!=120 or spec.get('schema_version')!=3:raise ValueError('Expected explicit120Hz/schema3 full fleet')
    binary=Path(spec['binary_file']);binary=binary if binary.is_absolute() else directory/binary
    if not binary.resolve().is_relative_to(directory):raise ValueError('Fleet binary not preserved beside manifest')
    states,step=load(binary,spec['binary_sha256']);times=np.arange(len(states))*step
    if len(spec['actors'])!=states.shape[1] or abs(times[-1]-spec['clip_duration_s'])>1e-10:raise ValueError('Fleet clocks/counts differ')
    if (directory/'fleet_visuals.json').is_file():catalog_raw=bound_file(directory,'fleet_visuals.json',spec['visual_catalog_sha256'],CATALOG_BYTE_LIMIT)
    else:catalog_raw=bound_file(ROOT,spec['visual_catalog_file'],spec['visual_catalog_sha256'],CATALOG_BYTE_LIMIT)
    models=json.loads(catalog_raw)['models'];validate_ship_membership(spec,models)
    ship_indices=[i for i,a in enumerate(spec['actors'])if a['class']=='ship'];air_indices=[i for i,a in enumerate(spec['actors'])if a['class']=='aircraft']
    if Counter(spec['actors'][i]['visual_model']for i in ship_indices)!=Counter(plan['ship_fleet']):raise ValueError('Full fleet ship membership differs from requested plan')
    if Counter(spec['actors'][i]['visual_model']for i in air_indices)!=Counter([plan['aircraft_model']]*plan.get('aircraft',1)):raise ValueError('Full fleet aircraft membership differs from requested plan')
    if not ship_indices or not air_indices:raise ValueError('Need ships and aircraft for fullfleet clearance')
    if plan.get('ocean_forcing') and any(spec['ocean_forcing'][k]!=v for k,v in plan['ocean_forcing'].items()):raise ValueError('Full fleet ocean forcing differs from requested plan')
    if plan.get('utc') and spec['utc']!=plan['utc']:raise ValueError('Full fleet UTC differs from requested plan')
    environment=json.loads(bound_file(directory,spec['seakeeping_environment_file'],spec['seakeeping_environment_sha256'],131072))
    if environment['scene_sha256']!=spec['scene_sha256'] or environment['ocean_forcing']!=spec['ocean_forcing']:raise ValueError('Preserved wave environment differs')
    water=tide_levels(environment,spec,times)
    terrain=scene['terrain'];terrain_max=float(np.max(terrain['heights_m']))
    roof_max=max([float(b.get('height_m',0))+float(np.max(terrain_heights(terrain,np.asarray(b['footprint']))))for b in scene.get('buildings',[])]+[terrain_max])
    mean_water=float(scene.get('coast',{}).get('water_surface_local_m',terrain_max))
    if not np.isfinite([terrain_max,roof_max,mean_water]).all():raise ValueError('Nonfinite scene surface baseline')
    baseline=max(terrain_max,roof_max,mean_water)
    boxes={i:world_boxes(states[:,i],model_boxes(models[spec['actors'][i]['visual_model']]))for i in ship_indices+air_indices}
    rows=[];ship_pairs=[];all_passed=True
    for left,right in itertools.combinations(ship_indices,2):
        gaps=np.minimum.reduce([separation_lower_bound(a,b)for a in boxes[left]for b in boxes[right]])
        worst=int(np.argmin(gaps));disjoint=bool((gaps>0).all());all_passed &= disjoint
        ship_pairs.append(dict(actor_ids=[spec['actors'][left]['id'],spec['actors'][right]['id']],
            visual_models=[spec['actors'][left]['visual_model'],spec['actors'][right]['visual_model']],
            minimum_box_separation_lower_bound_m=float(gaps[worst]),worst_time_s=float(times[worst]),
            all_recorded_visual_boxes_disjoint=disjoint,
            conservative_box_guard_failed=not disjoint))
    for index in air_indices:
        actor=spec['actors'][index];all_corners=np.concatenate([b[3]for b in boxes[index]],axis=1)
        lower=all_corners.min(axis=1);upper=all_corners.max(axis=1);rectangles=np.column_stack((lower[:,:2],upper[:,:2]))
        maximum,query_proof=maximum_waves(times,rectangles,spec['ocean_forcing']);clearance=lower[:,2]-water-maximum
        worst=int(np.argmin(clearance));pairs=[]
        for other in ship_indices:
            gaps=np.minimum.reduce([separation_lower_bound(a,b)for a in boxes[index]for b in boxes[other]])
            at=int(np.argmin(gaps));pairs.append(dict(actor_id=spec['actors'][other]['id'],visual_model=spec['actors'][other]['visual_model'],minimum_box_separation_lower_bound_m=float(gaps[at]),worst_time_s=float(times[at]),all_recorded_boxes_disjoint=bool((gaps>0).all())))
        if abs(float(actor['altitude_plan']['clearance_baseline_local_m'])-baseline)>1e-8:raise ValueError('Recorded aircraft surface baseline differs from scene geometry')
        min_air_clearance=float(states[:,index,2].min()-baseline)
        expected_altitude=plan.get('aircraft_altitude_asl_m')
        if expected_altitude is not None and actor['altitude_plan']['override_altitude_asl_m']!=expected_altitude:raise ValueError('Aircraft altitude override differs from requested plan')
        #5m is an explicit geometric reserve above represented wave tops, not
        # a flight-safety regulation. Existing100mmean-surface flight guard stays.
        required=float(plan.get('minimum_wave_box_clearance_m',5.))
        passed=bool(clearance.min()>=required and min_air_clearance>=100 and all(p['all_recorded_boxes_disjoint']for p in pairs))
        all_passed &= passed
        rows.append(dict(id=actor['id'],model=actor['visual_model'],passed=passed,actual120hz_rows=len(times),
            minimum_aircraft_reference_above_scene_baseline_m=min_air_clearance,
            minimum_full_visual_box_above_represented_waves_m=float(clearance[worst]),worst_wave_time_s=float(times[worst]),
            required_wave_box_clearance_m=required,maximum_represented_water_height_local_m=float(np.max(water+maximum)),
            ship_box_checks=pairs,wave_query=query_proof,full_visual_parts=len(boxes[index])))
    return dict(schema_version=1,passed=all_passed,created_utc=datetime.now(timezone.utc).isoformat(),
        fleet_binary_sha256=spec['binary_sha256'],visual_catalog_sha256=spec['visual_catalog_sha256'],scene_sha256=spec['scene_sha256'],
        ships=len(ship_indices),aircraft=len(air_indices),actual120hz_rows=len(times),clip_duration_s=float(times[-1]),
        exact_requested_ship_membership=True,ship_pair_visual_box_checks=ship_pairs,aircraft_clearance=rows,
        scope='All actual120Hz replay rows and hash-bound native per-part visual boxes: allship-pairs plus aircraft/ship checks, and represented source-wave maximum over each full aircraft footprint. Conservative box-overlap guard failure does not prove that detailed meshes collide. Conservative rotor envelopes where needed. Sampled-time geometric validation, not continuous collision proof, calibrated aerodynamics, operational flight safety, independent GPU readback or photorealism acceptance.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--scene',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    try:result=validate(a.directory,a.scene,json.loads(a.plan.read_bytes()))
    except (ValueError,AssertionError,KeyError,OSError,subprocess.SubprocessError) as error:result=dict(passed=False,error=str(error)or type(error).__name__)
    a.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 1)

if __name__=='__main__':main()
