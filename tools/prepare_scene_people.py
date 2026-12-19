"""Original generic, bounded adult placement on prepared sidewalks/natural ground.

Produces the existing explicit-clock human clip format without changing scene,
motion solver or existing clips. Independent reserved corridors avoid planned
inter-person crossings; this is not reactive navigation or crowd avoidance.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import shapely
from shapely.geometry import LineString,Point,Polygon

from human_motion import Body,WalkPath,actor_variation,standing_pose,walking_pose
from prepare_human_clip import ROOT,JOINTS,ASSET_PATH,SceneSupport,canonical,sha
from prepare_human_population_clip import appearance
from rendered_terrain_height import RenderedHeight
from people_context_obstacles import context_building_obstacles

MAX_BYTES=64*1024*1024


def channel(seed,identity,name):
    return int.from_bytes(hashlib.sha256(f'scene_people_v1/{seed}/{identity}/{name}'.encode()).digest()[:8],'big')


class Support(SceneSupport):
    def __init__(self,scene,surface,terrain_mode):
        super().__init__(scene,surface)
        self.height_grid=RenderedHeight(self.terrain,native=terrain_mode=='native')
        # The existing native sampler repeatedly calls np.asarray on this
        # field. Reuse its already-decoded exact array for scalar gait queries;
        # otherwise a large DEM list is copied four times for every foot query.
        # render_terrain produced a private dictionary; source scene is intact.
        self.terrain['heights_m']=self.height_grid.z
        context_obstacles,self.context_obstacle_receipt=context_building_obstacles(scene)
        if context_obstacles:self.obstacles=shapely.union_all([self.obstacles,*context_obstacles])
        extras=[];counts={}
        for layer in ('shrubs','rocks','outcrops','shore_outcrops','deadwood'):
            source=scene.get(layer,{})
            if not isinstance(source,dict):continue
            for item in source.get('instances',[]):
                position=item.get('position_enu_m',item.get('position',item.get('position_m')))
                if not isinstance(position,(list,tuple)) or len(position)<2:continue
                radius=item.get('footprint_radius_m')
                if radius is None:
                    dims=item.get('dimensions_m',source.get('source_dimensions_m'))
                    scale=item.get('scale',1.)
                    factor=max(scale) if isinstance(scale,list) else scale
                    if not isinstance(factor,(int,float)):continue
                    if isinstance(dims,list) and len(dims)>=2:radius=.5*math.hypot(*dims[:2])*factor
                if isinstance(radius,(int,float)) and math.isfinite(radius) and 0<radius<100:
                    extras.append(Point(*position[:2]).buffer(radius+.2));counts[layer]=counts.get(layer,0)+1
        if extras:self.obstacles=shapely.union_all([self.obstacles,*extras])
        self.extra_obstacle_counts=counts
        if surface=='terrain':
            blocked=[]
            for road in scene.get('roads',[]):
                points=[p[:2] for p in road.get('points',[])]
                if len(points)>=2:blocked.append(LineString(points).buffer(max(.5,road.get('width_m',4.)/2)+.6))
            for field in scene.get('landcover',[]):
                tags=field.get('tags',{})
                if tags.get('natural') in ('water','wetland') or tags.get('landuse') in ('reservoir','basin','industrial','commercial','landfill','railway'):
                    points=[p[:2] for p in field.get('footprint',[])]
                    if len(points)>=3:blocked.append(Polygon(points).buffer(.5))
            for points in scene.get('coast',{}).get('water_polygons',[]):
                if isinstance(points,list) and len(points)>=3 and isinstance(points[0],list):
                    blocked.append(Polygon([p[:2] for p in points]).buffer(.5))
            # Inland lake meshes are separate from ocean water_surfaces. Do
            # not let their bathymetry masquerade as safe natural ground.
            for body in scene.get('inland_water',{}).get('bodies',[]):
                water=[]
                for region in body.get('regions',[]):
                    exterior=region.get('exterior',[]) if isinstance(region,dict) else []
                    if len(exterior)>=3:
                        water.append(Polygon([p[:2] for p in exterior],
                            [[p[:2] for p in ring] for ring in region.get('holes',[])]))
                if not water and body.get('triangles'):
                    vertices=np.asarray(body['vertices']);faces=np.asarray(body['triangles']).reshape(-1,3)
                    water=list(shapely.polygons(vertices[faces,:2]))
                if not water:raise ValueError('Known inland water body has no usable exclusion geometry')
                blocked.append(shapely.union_all(water).buffer(.5))
            if blocked:self.terrain_domain=self.terrain_domain.difference(shapely.union_all(blocked))

    def corridor_safe(self,corridor):
        domain=self.geometry if self.surface=='sidewalk' else self.terrain_domain
        return domain is not None and domain.covers(corridor) and not self.obstacles.intersects(corridor)


def sidewalk_candidates(scene,length,centre,radius,seed):
    candidates=[]
    for road in scene.get('roads',[]):
        tags=road.get('tags',{})
        if tags.get('bridge','no')!='no' or tags.get('tunnel','no')!='no' or str(tags.get('layer','0'))!='0':continue
        for segment,(a,b) in enumerate(zip(road['points'],road['points'][1:])):
            a,b=np.asarray(a[:2]),np.asarray(b[:2]);span=np.linalg.norm(b-a)
            if span<length+1:continue
            along=(b-a)/span;normal=np.array([-along[1],along[0]])
            for sign in (-1,1):
                for offset in (.65,.9,1.15):
                    for fraction in (.1,.5,.9):
                        start=a+along*(.5+(span-length-1)*fraction)+normal*sign*(road['width_m']/2+offset)
                        end=start+along*length
                        if np.linalg.norm((start+end)/2-centre)>radius:continue
                        item=dict(surface='sidewalk',points_xy_m=[start.tolist(),end.tolist()],mapped_road_id=str(road['id']),segment=segment)
                        key=hashlib.sha256(canonical(item)+str(seed).encode()).hexdigest()
                        candidates.append((key,item))
    return [item for _,item in sorted(candidates,key=lambda row:row[0])]


def slope_check(path,support,width,limit):
    count=max(2,math.ceil(path.length_m/.4)+1)
    centre=np.asarray([path.at(float(s)) for s in np.linspace(0,path.length_m,count)])
    direction=np.asarray(path.forward(0));left=np.array([-direction[1],direction[0]])
    rows=[]
    for offset in (-width*.6,0,width*.6):
        positions=centre+offset*left
        rows.append(np.asarray([support.height(float(x),float(y)) for x,y in positions]))
    heights=np.asarray(rows)
    longitudinal=float(np.max(np.abs(np.diff(heights,axis=1)))/(path.length_m/(count-1)))
    cross=float(np.max(np.abs(heights[2]-heights[0]))/(1.2*width))
    if not np.isfinite(heights).all() or max(longitudinal,cross)>limit:raise ValueError('Slope exceeds bounded walking policy')
    return max(longitudinal,cross)


def poses_for(route,support,body,duration,hz,idle_phase):
    path=WalkPath(route['points_xy_m'],0.)
    result=[];maximum_contact=0.
    for frame in range(round(duration*hz)+1):
        time=frame/hz
        if route['state']=='walk':pose=walking_pose(path,route['start_distance_m']+route['speed_mps']*time,support.height,body)
        else:
            xy=path.at(path.length_m/2);forward=path.forward(path.length_m/2)
            pose=standing_pose(xy,math.atan2(forward[1],forward[0]),support.height,time,idle_phase,body)
        feet=[]
        for side in ('left','right'):
            foot=pose['feet'][side];x,y,z=foot['sole_enu_m']
            if not support.walkable(x,y,.075):raise ValueError('Foot leaves safe support')
            if foot['stance']:maximum_contact=max(maximum_contact,abs(z-support.height(x,y)))
            feet.append({key:foot[key] for key in ('sole_enu_m','yaw_rad','stance')})
        result.append(dict(joints=[pose['joints_enu_m'][name] for name in JOINTS],yaw_rad=pose['yaw_rad'],feet=feet,state=pose['state']))
    return result,maximum_contact


def prepare(scene_path,output,count=8,seed=42,duration=12.,hz=60,surface='auto',terrain_mode='native',
            placement_radius=250.,min_stature=1.55,max_stature=1.9,max_slope=.18,idle_fraction=.25):
    scene_path,output=Path(scene_path).resolve(),Path(output).resolve()
    if not scene_path.is_relative_to(ROOT) or not output.is_relative_to(ROOT) or output.exists():raise ValueError('Scene/output must be project-local, with a new output directory')
    if not 1<=count<=64 or hz not in (30,60,120) or not .1<=duration<=120 or abs(duration*hz-round(duration*hz))>1e-8:
        raise ValueError('Invalid count/duration/sample rate')
    if count*(round(duration*hz)+1)>100000:raise ValueError('Requested actor/sample count exceeds bounded preparation budget; reduce count/duration/cadence')
    if surface not in ('auto','mixed','sidewalk','terrain') or terrain_mode not in ('native','runtime'):raise ValueError('Unsupported support mode')
    if not all(math.isfinite(x) for x in (placement_radius,min_stature,max_stature,max_slope,idle_fraction)) or not 10<=placement_radius<=2000 or not 1.4<=min_stature<=max_stature<=2.05 or not .03<=max_slope<=.25 or not 0<=idle_fraction<=1:
        raise ValueError('Unsupported placement/body/slope policy')
    raw=scene_path.read_bytes();scene=json.loads(raw)
    supports={};has_sidewalk=bool(scene.get('road_surfaces',{}).get('sidewalk',{}).get('triangles'))
    for kind in ('sidewalk','terrain'):
        if kind=='sidewalk' and not has_sidewalk:continue
        supports[kind]=Support(scene,kind,terrain_mode)
    if surface=='sidewalk' and not has_sidewalk or surface=='mixed' and not has_sidewalk:raise ValueError('Requested sidewalks are absent from prepared source triangles')
    configs=[]
    for index in range(count):
        identity=f'person_{index:03d}';prior=actor_variation(identity,seed);vary=appearance(identity,seed)
        stature=min_stature+(max_stature-min_stature)*(prior['stature_m']-1.55)/.35
        stride=min(1.4,prior['stride_m']*stature/1.75);body=Body(stature,stride)
        state='idle' if channel(seed,identity,'state')/2**64<idle_fraction else 'walk'
        configs.append(dict(id=identity,prior=prior,appearance=vary,body=body,state=state,speed=prior['walk_speed_mps']))
    length=max(4.,max(c['speed']*duration+2*c['body'].stride_m+1 for c in configs if c['state']=='walk') if any(c['state']=='walk' for c in configs) else 4.)
    pool=sidewalk_candidates(scene,length,np.array([0.,0.]),placement_radius,seed) if has_sidewalk else []
    occupied=[];headers=[];histories=[];routes=[];rejections={};maximum_contact=0.
    for index,config in enumerate(configs):
        kind=surface
        if surface in ('auto','mixed'):
            kind='sidewalk' if has_sidewalk and (surface=='auto' and index%3!=2 or surface=='mixed' and index%2==0) else 'terrain'
        support=supports[kind];body=config['body'];width=.45*body.scale+.1
        rng=random.Random(channel(seed,config['id'],'corridor'))
        found=None
        attempts=pool if kind=='sidewalk' else range(384)
        for attempt in attempts:
            if kind=='sidewalk':candidate=dict(attempt)
            else:
                angle=rng.random()*math.tau;r=math.sqrt(rng.random())*placement_radius
                centre=np.array([math.cos(angle),math.sin(angle)])*r
                heading=rng.random()*math.tau;direction=np.array([math.cos(heading),math.sin(heading)])
                candidate=dict(surface='terrain',points_xy_m=[(centre-direction*length/2).tolist(),(centre+direction*length/2).tolist()],source='Seeded bounded natural-ground corridor; not an observed footpath')
            line=LineString(candidate['points_xy_m'])
            corridor=line.buffer(width,cap_style='round')
            if not support.corridor_safe(corridor):rejections['domain_or_obstacle']=rejections.get('domain_or_obstacle',0)+1;continue
            if any(corridor.intersects(previous) for previous in occupied):rejections['reserved_corridor']=rejections.get('reserved_corridor',0)+1;continue
            try:
                path=WalkPath(candidate['points_xy_m'],0.)
                slope=slope_check(path,support,width,max_slope)
                candidate.update(id=config['id'],state=config['state'],maximum_sampled_slope=slope,corridor_half_width_m=width)
                if config['state']=='walk':
                    speed=config['speed']*max(.7,1.-slope)
                    candidate.update(start_distance_m=body.stride_m+.4,speed_mps=speed)
                poses,contact=poses_for(candidate,support,body,duration,hz,config['prior']['idle_phase'])
            except ValueError:
                rejections['slope_or_reach']=rejections.get('slope_or_reach',0)+1;continue
            found=(candidate,poses,contact,corridor);break
        if found is None:raise ValueError(f'Only{len(headers)}/{count} people safely placeable under requested {kind} policy; no clip published. Reduce count/duration/radius or choose another surface.')
        route,poses,contact,corridor=found;occupied.append(corridor);routes.append(route);histories.append(poses)
        maximum_contact=max(maximum_contact,contact)
        vary=dict(config['appearance']);palette=vary.pop('palette')
        vary.update(stature_m=body.stature_m,stride_m=body.stride_m,uniform_mesh_scale=body.scale,
            canonical_mesh_stature_m=1.75,size_policy_bounds_m=[min_stature,max_stature])
        headers.append(dict(id=config['id'],seed=seed,stature_m=body.stature_m,body=asdict(body),palette=palette,
            appearance=vary,behavior=route,variation_priors=config['prior']))
    frames=[dict(time_s=i/hz,actors=[h[i] for h in histories]) for i in range(round(duration*hz)+1)]
    recipe=dict(schema_version=1,count=count,seed=seed,duration_s=duration,sample_hz=hz,surface=surface,
        terrain_mode=terrain_mode,placement_radius_m=placement_radius,stature_range_m=[min_stature,max_stature],max_slope=max_slope,
        idle_fraction=idle_fraction,actors=routes,reservation='Disjoint full-route buffers; static prepared schedules, not active crowd avoidance')
    recipe_bytes=canonical(recipe);route_file=output/'route_request.json'
    sources=['tools/prepare_scene_people.py','tools/people_context_obstacles.py','tools/human_motion.py','tools/prepare_human_clip.py','tools/prepare_human_population_clip.py',
        'tools/prepare_human_fixture.py','tools/rendered_terrain_height.py','tools/landscape_height_encoding.py','tools/refine_terrain_surface.py','tools/grade_roads.py']
    clip=dict(schema_version=1,format='truthtracks_human_clip_v1',duration_s=duration,sample_hz=hz,actors=headers,joint_names=JOINTS,frames=frames,
        asset_file=ASSET_PATH.relative_to(ROOT).as_posix(),asset_sha256=sha(ASSET_PATH),scene_file=scene_path.relative_to(ROOT).as_posix(),
        scene_sha256=hashlib.sha256(raw).hexdigest(),route_file=route_file.relative_to(ROOT).as_posix(),route_sha256=hashlib.sha256(recipe_bytes).hexdigest(),
        source_sha256={name:sha(ROOT/name) for name in sources},
        support=dict(kind=surface,terrain_mode=terrain_mode,native_terrain=terrain_mode=='native',actor_support_kinds=[r['surface'] for r in routes],
            maximum_stance_contact_error_m=maximum_contact,sidewalk='Actual prepared source triangles with centimetre float32 quantization',
            terrain='Explicit chosen rendered LOD0 grid; slopes sampled at<=40cm along centre and two lateral strips',
            context_obstacles={kind:s.context_obstacle_receipt for kind,s in supports.items()},
            extra_obstacle_counts={kind:s.extra_obstacle_counts for kind,s in supports.items()}),
        limits=['Scene-wide original deterministic walk/idle schedules, not observed human behavior or active crowd avoidance.',
            'Natural-ground corridors exclude mapped/rendered roads, pavement, water, buildings, trunk disks and known shrub/rock footprint proxies; unrepresented furniture/obstacles remain outside proof.',
            'Full buffered XY routes are disjoint and contained; slope/foot/limb/contact checks are finite samples. Stairs, steep terrain, running, crossing signals and reactive groups are unsupported.',
            'Native interpolates sampled landmark poses at shutter time; no exact continuous biomechanics, shoe terrain-normal tilt or cloth simulation.',
            'Existing primitive geometry is only the legacy schema reference; pass the separately verified normal-human skeletal import proof to render normal people. CPU preparation is not native/GPU visibility acceptance.'])
    encoded=canonical(clip)
    if len(encoded)>MAX_BYTES:raise ValueError('Prepared JSON exceeds64MiB clip limit; reduce count/duration/cadence. No clip published.')
    output.mkdir(parents=True);route_file.write_bytes(recipe_bytes);target=output/'human_clip.json';target.write_bytes(encoded)
    positions=np.asarray([[p['joints'][JOINTS.index('pelvis')][:2] for p in row['actors']] for row in frames])
    minimum=math.inf
    for a in range(count):
        for b in range(a+1,count):minimum=min(minimum,float(np.min(np.linalg.norm(positions[:,a]-positions[:,b],axis=1))))
    report=dict(passed=True,clip_file=target.relative_to(ROOT).as_posix(),clip_sha256=sha(target),bytes=len(encoded),actors=count,
        frames=len(frames),duration_s=duration,sample_hz=hz,scene_sha256=clip['scene_sha256'],support=clip['support'],
        minimum_sampled_pelvis_xy_separation_m=minimum if math.isfinite(minimum) else None,
        rejections=rejections,actor_summary=[dict(id=h['id'],stature_m=h['stature_m'],state=h['behavior']['state'],surface=h['behavior']['surface'],corridor=h['behavior']['points_xy_m']) for h in headers],
        native_rendered=False,limits=clip['limits'])
    (output/'preparation_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=8);p.add_argument('--seed',type=int,default=42);p.add_argument('--duration',type=float,default=12.)
    p.add_argument('--sample-hz',type=int,choices=[30,60,120],default=60);p.add_argument('--surface',choices=['auto','mixed','sidewalk','terrain'],default='auto')
    p.add_argument('--terrain-mode',choices=['native','runtime'],default='native');p.add_argument('--placement-radius',type=float,default=250.)
    p.add_argument('--min-stature',type=float,default=1.55);p.add_argument('--max-stature',type=float,default=1.9);p.add_argument('--max-slope',type=float,default=.18)
    p.add_argument('--idle-fraction',type=float,default=.25);a=p.parse_args()
    print(json.dumps(prepare(a.scene,a.output,a.count,a.seed,a.duration,a.sample_hz,a.surface,a.terrain_mode,
        a.placement_radius,a.min_stature,a.max_stature,a.max_slope,a.idle_fraction),indent=2))
