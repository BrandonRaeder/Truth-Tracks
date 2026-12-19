"""Prepare deterministic ship/aircraft poses for UE replay; never site-specific.

Ships use generic Clarke83 surge/sway/yaw plus a damped appearance response to
the renderer's waves. Aircraft use JSBSim with original, uncalibrated coefficients.
This is a bounded prototype, not navigation, certified flight or vessel truth.
"""
import argparse
import copy
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import struct
import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation
from flight_dynamics import create_aircraft
from marine_dynamics import Vessel, visual_waves
from fleet_assets import load_catalog,resolve,CATALOG,ship_fleet_selection,validate_ship_membership
from flight_profiles import FILE as FLIGHT_PROFILES_FILE
from prepare_scene import local_point
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights

ROOT=Path(__file__).resolve().parents[1]
HZ=120

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def water_levels(scene,utc,times,static=False):
    base=scene.get('coast',{}).get('water_surface_local_m',0)+scene['origin']['altitude_m']
    if static:return np.full(len(times),base)
    tide=scene.get('coastal_tides',{})
    if tide.get('status')!='ready':raise ValueError('Ships require covered tide predictions or explicit static water')
    samples=np.asarray(tide['samples'],float);stamp=dt.datetime.fromisoformat(utc.replace('Z','+00:00')).timestamp()
    if stamp+times[0]<samples[0,0] or stamp+times[-1]>samples[-1,0]:raise ValueError('Tide snapshot does not cover fleet duration')
    # Retain continuous tide motion. UE's water plane rounds to 1 mm, so its
    # visual mismatch is <=0.5 mm; do not inject those steps into ship velocity.
    return np.interp(stamp+times,samples[:,0],samples[:,1])

class NavigableWater:
    def __init__(self,scene,minimum_water,placement_radius=None):
        if placement_radius is not None and (type(placement_radius) not in (int,float) or not math.isfinite(placement_radius) or not 50<=placement_radius<=100000):
            raise ValueError('Placement radius must be50-100000 metres')
        self.placement_radius=placement_radius
        self.fit_recorded_only=False;self.froude_cap=.35
        t=scene['terrain'];self.terrain=t
        b=scene.get('terrain_bathymetry',{});path=ROOT/b.get('file','missing')
        if not path.is_file() or digest(path)!=b.get('sha256'):raise ValueError('Ships require a verified bathymetric raster')
        with np.load(path) as data:depth=np.array(data['navd88_m'],float)
        if depth.shape!=(t['height'],t['width']):raise ValueError('Bathymetry grid differs from scene')
        rendered=np.asarray(render_terrain(scene)['heights_m']).reshape(depth.shape)+scene['origin']['altitude_m']
        self.bottom=np.maximum(depth,rendered)
        self.dx=(t['east_m']-t['west_m'])/(t['width']-1);self.dy=(t['north_m']-t['south_m'])/(t['height']-1)
        xx,yy=np.meshgrid(np.linspace(t['west_m'],t['east_m'],t['width']),np.linspace(t['north_m'],t['south_m'],t['height']))
        self.water=shapely.union_all([shapely.Polygon(np.asarray(p)[:,:2]) for p in scene.get('coast',{}).get('water_polygons',[])])
        if self.water.is_empty:raise ValueError('No mapped coastal water polygon')
        self.wet=shapely.contains_xy(self.water,xx,yy)&np.isfinite(depth)&np.isfinite(rendered)
        self.minimum_water=minimum_water;self.clearance=None

    def for_hull(self,draft,motion_reserve=.3):
        # 1 m under-keel reserve plus 0.3 m vertical motion reserve. Not a
        # regulatory clearance; source survey uncertainty is still unmodeled.
        if not math.isfinite(motion_reserve) or not .3<=motion_reserve<=20:raise ValueError('Invalid hull motion reserve')
        clearance=1.3 if motion_reserve==.3 else 1.+motion_reserve
        valid=self.wet&(self.bottom<=self.minimum_water-draft-clearance)
        valid[[0,-1],:]=False;valid[:,[0,-1]]=False
        self.clearance=distance_transform_edt(valid,sampling=(self.dy,self.dx))
        self.clearance_terrain={**self.terrain,'heights_m':self.clearance}

    def safe(self,points,radius):
        points=np.asarray(points);t=self.terrain
        inside=(points[...,0]>=t['west_m'])&(points[...,0]<=t['east_m'])&(points[...,1]>=t['south_m'])&(points[...,1]<=t['north_m'])
        # Account conservatively for raster interpolation and distance-to-cell
        # centre error. Every hull fits inside the checked disc.
        return inside&(terrain_heights(self.clearance_terrain,points)>=radius+2*math.hypot(self.dx,self.dy))

    def route(self,length,beam,draft,duration,rng,occupied,motion_reserve=.3,speed_mps=3.,recorded_s=None):
        # Prototype low-speed displacement operating guard, not an identified
        # planing transition or a vessel-specific safe-speed certificate.
        if (type(speed_mps) not in (int,float) or not math.isfinite(speed_mps) or not .1<=speed_mps<=20 or
            not math.isfinite(length) or length<=0 or speed_mps/math.sqrt(9.80665*length)>self.froude_cap+1e-12):
            raise ValueError('Route speed exceeds bounded low-speed displacement prior (.1-20m/s, Froude<=%.2f)'%self.froude_cap)
        self.for_hull(draft,motion_reserve);radius=math.hypot(length,beam)*.5+4
        candidates=np.argwhere(self.clearance>radius+10)
        if len(candidates)==0:raise ValueError(f'No depth/shore clearance for {length:g} m vessel')
        t=self.terrain;speed=float(speed_mps);travel=speed*(duration+.1)
        window=self.fit_recorded_only and recorded_s is not None and 0<recorded_s<duration
        if window:
            # Opt-in (--route-fit recorded): only the final recorded_s of the route (the exported clip) plus the full
            # hull must lie inside the placement radius; the seakeeping pre-roll runs on the straight backward
            # extension, which must still be safe navigable water. Collisions are checked on the recorded segment.
            rec=speed*(float(recorded_s)+.1)
            centres=np.column_stack((t['west_m']+candidates[:,1]*self.dx,t['north_m']-candidates[:,0]*self.dy))
            if self.placement_radius is not None:
                candidates=candidates[np.linalg.norm(centres,axis=1)+radius+rec*.5<=self.placement_radius]
            if not len(candidates):raise ValueError('No route fits the requested placement radius and full-hull extent')
            for attempt in range(4000):
                iy,ix=candidates[rng.integers(len(candidates))]
                centre=np.array([t['west_m']+ix*self.dx,t['north_m']-iy*self.dy])
                yaw=float(rng.uniform(-math.pi,math.pi));direction=np.array([math.cos(yaw),math.sin(yaw)])
                end=centre+direction*rec*.5;start=end-direction*travel
                probes=start+np.linspace(0,travel,math.ceil(travel)+1)[:,None]*direction
                if not self.safe(probes,radius).all():continue
                corridor=shapely.LineString([end-direction*rec,end])
                if any(corridor.distance(other)<radius+other_radius+5 for other,other_radius in occupied):continue
                occupied.append((corridor,radius));return start,yaw,speed,radius
            raise ValueError(f'Cannot fit a collision-separated {duration:g} s route for {length:g} m ship; reduce duration/count or increase scene size')
        if self.placement_radius is not None:
            # Entire straight corridor plus its existing conservative full-hull
            # clearance disc stays inside a generic scene-origin radius.
            centres=np.column_stack((t['west_m']+candidates[:,1]*self.dx,t['north_m']-candidates[:,0]*self.dy))
            candidates=candidates[np.linalg.norm(centres,axis=1)+radius+travel*.5<=self.placement_radius]
            if not len(candidates):raise ValueError('No route fits the requested placement radius and full-hull extent')
        for attempt in range(4000):
            iy,ix=candidates[rng.integers(len(candidates))]
            centre=np.array([t['west_m']+ix*self.dx,t['north_m']-iy*self.dy])
            yaw=float(rng.uniform(-math.pi,math.pi));direction=np.array([math.cos(yaw),math.sin(yaw)])
            start=centre-direction*travel*.5;end=centre+direction*travel*.5
            probes=start+np.linspace(0,travel,math.ceil(travel)+1)[:,None]*direction
            if not self.safe(probes,radius).all():continue
            corridor=shapely.LineString([start,end])
            if any(corridor.distance(other)<radius+other_radius+5 for other,other_radius in occupied):continue
            occupied.append((corridor,radius));return start,yaw,speed,radius
        raise ValueError(f'Cannot fit a collision-separated {duration:g} s route for {length:g} m ship; reduce duration/count or increase scene size')

def surface_attitude(e,n,yaw,length,beam,time):
    forward=np.array([math.cos(yaw),math.sin(yaw)]);left=np.array([-forward[1],forward[0]])
    values=[]
    for x,y in [(.35,.35),(.35,-.35),(-.35,.35),(-.35,-.35)]:
        p=np.array([e,n])+forward*x*length+left*y*beam
        values.append(visual_waves(*p,time)[0])
    fl,fr,bl,br=values
    return np.array([np.mean(values),math.atan2((fl+bl-fr-br)*.5,.7*beam),-math.atan2((fl+fr-bl-br)*.5,.7*length)])

def vessel_states(scene,water,levels,times,profile,rng,occupied):
    length,beam,draft=profile
    start,yaw,speed,radius=water.route(length,beam,draft,times[-1],rng,occupied)
    vessel=Vessel(length,beam,draft,start,yaw,speed);states=[]
    response=surface_attitude(*start,yaw,length,beam,0);rate=np.zeros(3)
    # Appearance-only damped oscillator; no measured RAOs or wave forces.
    omega=2*math.pi/np.array([max(2.5,length**.5),max(3,beam**.5*2),max(3,length**.5)])
    for i,time in enumerate(times):
        if i:vessel.step(1/HZ,yaw,speed)
        e,n,heading,*_=vessel.state
        if i:
            target=surface_attitude(e,n,heading,length,beam,time)
            rate+=(omega**2*(target-response)-2*.85*omega*rate)/HZ;response+=rate/HZ
        heave,roll,pitch=response
        q=Rotation.from_euler('ZYX',[heading,pitch,roll]).as_quat()
        states.append([e,n,levels[i]-scene['origin']['altitude_m']+heave,*q])
    states=np.asarray(states)
    if not water.safe(states[:,:2],radius).all():raise ValueError('Integrated vessel leaves its verified hull-clearance corridor')
    return states,{'length_m':length,'beam_m':beam,'draft_m':draft,'speed_command_mps':speed,'clearance_disc_radius_m':radius,'model':'Clarke83 generic displacement hull + appearance-only damped wave response','visual':'original_procedural_vessel'}

def aircraft_altitude_plan(scene,index,profile=None,aircraft_altitude_m=None):
    """Scene-extract clearance, including coastal mean water over bathymetry.

    ASL follows the existing JSBSim/orthometric approximation. This is not an
    all-world terrain, wave-crest or airspace clearance guarantee.
    """
    if aircraft_altitude_m is not None and (type(aircraft_altitude_m) not in (int,float) or not math.isfinite(aircraft_altitude_m) or not -500<=aircraft_altitude_m<=20000):
        raise ValueError('Aircraft altitude ASL must be finite in[-500,20000]metres')
    origin=scene['origin'];t={**scene['terrain'],'heights_m':np.asarray(scene['terrain']['heights_m'])}
    # Flight remains above the highest terrain/building in this extract. Flight
    # outside the extract is marked unaudited; no false all-world clearance.
    terrain_max=float(np.max(t['heights_m']))
    building_max=max([b.get('height_m',0)+float(np.max(terrain_heights(t,np.asarray(b['footprint'])))) for b in scene.get('buildings',[])]+[terrain_max])
    coast=scene.get('coast',{});water_local=coast.get('water_surface_local_m')
    if water_local is not None and (type(water_local) not in (int,float) or not math.isfinite(water_local)):
        raise ValueError('Aircraft coastal mean-water baseline is invalid')
    baseline=max(terrain_max,building_max,*([water_local] if water_local is not None else []))
    clearance=profile['minimum_clearance_m'] if profile else 180
    default_altitude=origin['altitude_m']+baseline+clearance+index*100
    altitude=default_altitude if aircraft_altitude_m is None else float(aircraft_altitude_m)+index*100
    if aircraft_altitude_m is not None and (altitude>20000 or altitude<origin['altitude_m']+baseline+100):
        raise ValueError('Aircraft altitude override requires at least100m above terrain/building/coastal mean-water baseline and at most20000mASL')
    return dict(command_altitude_asl_m=float(altitude),default_profile_altitude_asl_m=float(default_altitude),
        override_altitude_asl_m=None if aircraft_altitude_m is None else float(aircraft_altitude_m),
        aircraft_layer_offset_m=index*100,profile_minimum_clearance_m=float(clearance),
        minimum_actual_clearance_m=100.,clearance_baseline_local_m=float(baseline),
        clearance_baseline_asl_m=float(origin['altitude_m']+baseline),
        terrain_max_local_m=terrain_max,building_roof_max_local_m=building_max,coastal_mean_water_local_m=water_local,
        scope='Maximum scene-extract terrain/building roof and coastal mean-water level, when present; no bathymetry-as-air-surface, instantaneous wave crest, outside-extract or airspace guarantee')

def rotorcraft_speed_commands(times,segments,accel):
    """Commanded ground speed per sample: piecewise-constant segment speeds joined by smoothstep ramps whose peak
    acceleration is `accel` (ramp time 1.5*|dv|/accel, starting at each segment boundary)."""
    v=np.full(len(times),float(segments[0][1]));start=0.
    for (d0,v0),(_,v1) in zip(segments,segments[1:]):
        start+=d0;ramp=1.5*abs(v1-v0)/accel
        if ramp>0:
            x=np.clip((times-start)/ramp,0,1);v+=(v1-v0)*x*x*(3-2*x)
    return np.maximum(v,0.)

def rotorcraft_motion_plan(scene,times,index,rng,profile,motion):
    """Low-level rotorcraft scenario: hover/creep speed segments along one straight heading, at a commanded height
    above the highest terrain/building roof/coastal mean water within a corridor around that route.

    motion: segments [[duration_s, speed_mps], ...] (the last segment lasts to the clip end), accel_mps2,
    clearance_m (above the corridor baseline, >=15 m), centre_enu_m [e, n] the route midpoint (default scene origin),
    heading_deg (compass, default random), corridor_m (extra corridor half-width beyond the rotor radius)."""
    if profile is None or profile['integration']!='rotorcraft_powered_v1':raise ValueError('Rotorcraft motion requires a powered rotorcraft profile')
    segments=[[float(d),float(v)] for d,v in motion['segments']];accel=float(motion.get('accel_mps2',1.))
    clearance=float(motion['clearance_m']);margin=float(motion.get('corridor_m',20.))
    if not segments or any(not(math.isfinite(d) and d>=0 and math.isfinite(v) and 0<=v<=profile['maximum_speed_mps']) for d,v in segments):raise ValueError(f"Rotorcraft segment speeds must be in[0,{profile['maximum_speed_mps']}]m/s with durations>=0")
    if not(math.isfinite(accel) and .1<=accel<=9.80665*math.tan(math.radians(profile['maximum_tilt_deg']))):raise ValueError('Rotorcraft acceleration must be0.1 m/s2 up to the profile tilt limit')
    if not(math.isfinite(clearance) and 15<=clearance<=5000):raise ValueError('Rotorcraft clearance must be15-5000m')
    if not(math.isfinite(margin) and 0<=margin<=1000):raise ValueError('Rotorcraft corridor margin must be0-1000m')
    heading=float(rng.uniform(0,2*math.pi)) if motion.get('heading_deg') is None else math.radians(float(motion['heading_deg']))
    centre=np.asarray(motion.get('centre_enu_m') or [0.,0.],float)
    speed=rotorcraft_speed_commands(times,segments,accel)
    distance=float(np.sum(.5*(speed[1:]+speed[:-1])*np.diff(times))) if len(times)>1 else 0.
    direction=np.array([math.sin(heading),math.cos(heading)])  # east, north
    start=centre-direction*distance/2;radius=profile['rotor_radius_m']+margin
    route=shapely.LineString([start,start+direction*max(distance,.01)]);area=route.buffer(radius)
    t={**scene['terrain'],'heights_m':np.asarray(scene['terrain']['heights_m'])}
    x0,y0,x1,y1=area.bounds;g=np.stack(np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1)),-1).reshape(-1,2)
    g=g[shapely.contains_xy(area,g[:,0],g[:,1])]
    terrain_max=float(np.max(terrain_heights(t,np.vstack([g,np.asarray(route.coords)]))))
    roofs=[b.get('height_m',0)+float(np.max(terrain_heights(t,np.asarray(b['footprint'])))) for b in scene.get('buildings',[]) if shapely.Polygon(b['footprint']).intersects(area)]
    water_local=scene.get('coast',{}).get('water_surface_local_m')
    baseline=max([terrain_max,*roofs,*([water_local] if water_local is not None else [])])
    altitude=scene['origin']['altitude_m']+baseline+clearance+index*100
    plan=dict(command_altitude_asl_m=float(altitude),aircraft_layer_offset_m=index*100,profile_minimum_clearance_m=float(clearance),
        minimum_actual_clearance_m=float(clearance)-3.,clearance_baseline_local_m=float(baseline),
        clearance_baseline_asl_m=float(scene['origin']['altitude_m']+baseline),terrain_max_local_m=terrain_max,
        building_roof_max_local_m=max(roofs) if roofs else None,coastal_mean_water_local_m=water_local,
        scope=f'Low-level rotorcraft: maximum terrain/building roof/coastal mean water within {radius:g} m of the planned route; vegetation, wires, masts and airspace not checked')
    return dict(heading_rad=heading,start_en_m=start,speed_mps=speed,route=route,corridor_m=radius,altitude_plan=plan,
        motion=dict(segments=segments,accel_mps2=accel,clearance_m=clearance,centre_enu_m=[float(c) for c in centre],
            heading_deg=math.degrees(heading)%360,corridor_half_width_m=radius,planned_distance_m=distance,
            speed_law='piecewise-constant segment speeds joined by smoothstep ramps, peak acceleration accel_mps2; vehicle velocity loop follows the command'))

def aircraft_states(scene,times,index,count,rng,visual=None,profile=None,aircraft_altitude_m=None,aircraft_wind=None,aircraft_motion=None):
    origin=scene['origin']
    if aircraft_motion is not None:
        if aircraft_altitude_m is not None or aircraft_wind is not None:raise ValueError('Rotorcraft motion sets its own height and has no wind model; drop the altitude override/wind')
        motion=rotorcraft_motion_plan(scene,times,index,rng,profile,aircraft_motion);altitude_plan=motion['altitude_plan']
    else:altitude_plan=aircraft_altitude_plan(scene,index,profile,aircraft_altitude_m)
    baseline=altitude_plan['clearance_baseline_local_m'];altitude=altitude_plan['command_altitude_asl_m']
    speed=profile['nominal_speed_mps'] if profile else 58
    if aircraft_motion is None:heading=float(rng.uniform(0,2*math.pi)) # Distinct altitude layers avoid crossings.
    else:speed=float(motion['speed_mps'][0]);heading=motion['heading_rad']
    wind=None;wind_kwargs={};wind_records=[]
    if aircraft_wind is not None:
        from flight_wind import FlightWind,config,crab_heading
        settings=config({k:v for k,v in aircraft_wind.items() if k!='utc_epoch_s'} if isinstance(aircraft_wind,dict) else aircraft_wind);wind=FlightWind(settings)
        if profile is not None and (profile['integration'] in ('multirotor_powered_v1','rotorcraft_powered_v1') or profile.get('propulsion')=='unpowered_glider'):
            raise ValueError('Enabled aircraft wind requires powered fixed-wing JSBSim; rotorcraft, multirotor and glider wind support is pending')
        # A common origin/UTC clock and actual scene ground surface make gusts
        # shared between aircraft, independent of actor order or warmup steps.
        epoch=aircraft_wind.get('utc_epoch_s',0.) if isinstance(aircraft_wind,dict) else 0.
        def wind_coordinates(latitude,longitude,asl):
            point=local_point(latitude,longitude,origin['latitude'],origin['longitude'],None)
            ground=float(terrain_heights({**scene['terrain'],'heights_m':np.asarray(scene['terrain']['heights_m'])},np.asarray([point[:2]]))[0])
            ground=max(ground,scene.get('coast',{}).get('water_surface_local_m',-math.inf))
            return point[0],point[1],asl-origin['altitude_m']-ground
        initial=wind.sample(epoch-settings.warmup_s,0,0,altitude,altitude-altitude_plan['clearance_baseline_asl_m'])
        _,_,ground_speed=crab_heading(heading,speed,[initial['total_enu_mps'][1],initial['total_enu_mps'][0],-initial['total_enu_mps'][2]],settings.max_crab_deg)
        start_before=settings.warmup_s+min(times[-1]/2,10)
        north=-ground_speed*math.cos(heading)*start_before;east=-ground_speed*math.sin(heading)*start_before
        wind_kwargs=dict(wind=wind,wind_coordinates=wind_coordinates,wind_start_time_s=epoch-settings.warmup_s)
    elif aircraft_motion is not None:east,north=motion['start_en_m']
    else:
        north=-speed*math.cos(heading)*min(times[-1]/2,10)
        east=-speed*math.sin(heading)*min(times[-1]/2,10)
    e_per_deg=local_point(origin['latitude'],origin['longitude']+1,origin['latitude'],origin['longitude'],None)[0]
    n_per_deg=local_point(origin['latitude']+1,origin['longitude'],origin['latitude'],origin['longitude'],None)[1]
    aircraft=create_aircraft(origin['latitude']+north/n_per_deg,origin['longitude']+east/e_per_deg,altitude,heading,speed_mps=speed,profile=profile,**wind_kwargs)
    rotorcraft=profile is not None and profile['integration']=='rotorcraft_powered_v1'
    multirotor=profile is not None and profile['integration']=='multirotor_powered_v1'
    glider=profile is not None and profile.get('propulsion')=='unpowered_glider'
    a=np.array([[0,1,0],[1,0,0],[0,0,-1]]);b=np.diag([1,-1,-1]);states=[];envelope=[];glide_audit=[];motor_records=[];motor_audit=[]
    try:
        if wind is not None:
            warmup_ticks=round(settings.warmup_s*HZ)
            if abs(warmup_ticks/HZ-settings.warmup_s)>1e-9:raise ValueError('Aircraft wind warmup must align to120Hz')
            warmup_envelope=[]
            for _ in range(warmup_ticks):
                warmed=aircraft.step();warmup_envelope.append([warmed['alpha_rad'],warmed['airspeed_mps'],warmed['rpy_rad'][0],warmed['altitude_m']])
            warmup_envelope=np.asarray(warmup_envelope);accepted=profile['accepted_speed_range_mps'] if profile else [40,100]
            if (not np.isfinite(warmup_envelope).all() or abs(warmup_envelope[:,0]).max()>.15 or
                warmup_envelope[:,1].min()<accepted[0] or warmup_envelope[:,1].max()>accepted[1] or
                abs(warmup_envelope[:,2]).max()>math.radians(35) or warmup_envelope[:,3].min()<altitude_plan['clearance_baseline_asl_m']+100):
                raise ValueError('Wind warmup left accepted aircraft flight/clearance envelope')
        for i,time in enumerate(times):
            state=(aircraft.step() if aircraft_motion is None else aircraft.step(speed_mps=float(motion['speed_mps'][i]))) if i else aircraft.state()
            p=local_point(state['latitude'],state['longitude'],origin['latitude'],origin['longitude'],None);p[2]=state['altitude_m']-origin['altitude_m']
            roll,pitch,yaw=state['rpy_rad'];rotation=a@Rotation.from_euler('ZYX',[yaw,pitch,roll]).as_matrix()@b
            states.append([*p,*Rotation.from_matrix(rotation).as_quat()]);envelope.append([state.get('alpha_rad',0.),state['airspeed_mps'],roll])
            if wind is not None:
                from flight_wind import history_row
                wind_records.append(history_row(float(time),epoch+float(time),state))
            if rotorcraft and (abs(pitch)>math.radians(35) or state['shaft_power_w']>state['available_power_w']+1e-5):raise ValueError('Rotorcraft left powered envelope')
            if multirotor:
                if abs(pitch)>math.radians(profile['maximum_tilt_deg'])+.01 or state['electrical_power_w']>state['available_power_w']+1e-5 or state['battery_remaining_j']<0:raise ValueError('Multirotor left powered envelope')
                motor_records.append(np.column_stack((state['motor_angles_rad'],state['motor_omega_rad_s'],state['last_motor_command_rad_s'])))
                motor_audit.append([state['electrical_power_w'],state['energy_used_j'],state['battery_remaining_j']])
            if glider:
                if state['thrust_n']!=0 or state['propulsion_power_w']!=0:raise ValueError('Unpowered aircraft produced thrust')
                glide_audit.append([state['thrust_n'],state['propulsion_power_w'],state['specific_mechanical_energy_j_per_kg']])
        xml=aircraft.model_xml;xml_sha=aircraft.model_xml_sha256
    finally:aircraft.close()
    states=np.asarray(states);envelope=np.asarray(envelope)
    speed_range=profile['accepted_speed_range_mps'] if profile else [40,100]
    if abs(envelope[:,0]).max()>.15 or envelope[:,1].min()<speed_range[0] or envelope[:,1].max()>speed_range[1] or abs(envelope[:,2]).max()>math.radians(35):raise ValueError('Aircraft left accepted profile flight envelope')
    if aircraft_motion is not None:
        off=float(max(shapely.distance(motion['route'],shapely.points(states[:,:2]))))
        if off>motion['corridor_m']-profile['rotor_radius_m']:raise ValueError(f'Rotorcraft left its checked route corridor by{off:.1f}m')
    if states[:,2].min()<baseline+altitude_plan['minimum_actual_clearance_m']:raise ValueError('Aircraft terrain/building/coastal mean-water clearance margin failed')
    metadata={'length_m':visual['length_m'] if visual else 8,'beam_m':visual['beam_m'] if visual else 11,'height_m':visual['height_m'] if visual else 3.1,
        'model':'external JSBSim 1.3.2; explicit original uncalibrated flight prior','visual':'selected_prepared_asset',
        'flight_profile_id':profile['id'] if profile else 'generic_light_aircraft','flight_profile':profile,
        'flight_model_xml_sha256':xml_sha,'_flight_model_xml':xml,
        'pose_reference':visual['reference'] if visual else 'Original generic body reference',
        'altitude_reference':'JSBSim h-sl treated as scene orthometric altitude approximation; geoid/gravity datum transformation pending',
        'altitude_plan':dict(altitude_plan,minimum_actual_altitude_asl_m=float(states[:,2].min()+origin['altitude_m']),
            minimum_actual_clearance_above_baseline_m=float(states[:,2].min()-baseline)),
        'outside_extract_clearance':'not checked; overflight does not imply terrain streaming','max_abs_alpha_rad':None if rotorcraft or multirotor else float(abs(envelope[:,0]).max()),
        'motion_family':'powered_multirotor' if multirotor else 'powered_rotorcraft' if rotorcraft else 'unpowered_glider' if glider else 'fixed_wing'}
    if aircraft_motion is not None:
        speed_actual=np.linalg.norm(np.diff(states[:,:2],axis=0),axis=1)*HZ
        metadata['rotorcraft_motion']=dict(motion['motion'],actual_ground_speed_min_max_mps=[float(speed_actual.min()),float(speed_actual.max())],
            actual_distance_m=float(np.linalg.norm(states[-1,:2]-states[0,:2])),max_route_offset_m=off)
    if multirotor:
        records=np.asarray(motor_records)
        # A state records the command used during the preceding step. The replay
        # row instead declares the command for the following interval.
        records[:-1,:,2]=records[1:,:,2]
        metadata['_motor_records']=records
        metadata['motor_audit']=dict(samples=len(records),peak_electrical_power_w=max(r[0] for r in motor_audit),energy_used_j=motor_audit[-1][1],battery_remaining_j=motor_audit[-1][2],
            scope='Actual motor-driven SI prior; exact signed rotor angle/velocity/command stream required. Unmeasured coefficients and geometric reference CG.')
    if glider:
        metadata['unpowered_audit']=dict(samples=len(glide_audit),maximum_thrust_n=max(abs(r[0]) for r in glide_audit),maximum_propulsion_power_w=max(abs(r[1]) for r in glide_audit),
            specific_mechanical_energy_change_j_per_kg=glide_audit[-1][2]-glide_audit[0][2],altitude_hold_accepted=False,
            scope='Actual integrator zero-thrust/power audit for each120Hz pose sample. Energy uses declared constant-g approximation; no thermal,wind or atmospheric-lift model.')
    if wind is not None:
        from flight_wind import HISTORY_COLUMNS
        history=np.asarray(wind_records);index_of={name:i for i,name in enumerate(HISTORY_COLUMNS)}
        closure=float(history[:,index_of['air_ground_closure_error_mps']].max())
        if closure>1e-6:raise ValueError('Aircraft air/ground/wind vector closure failed')
        metadata['_wind_history']=history
        metadata['wind_environment']=dict(wind.manifest(),warmup_s=settings.warmup_s,utc_epoch_s=epoch,
            controller='wind_triangle_ground_track_v1; bounded crab with existing finite-rate body-rate/altitude controller',
            mean_surface='Actual scene-extract terrain sampled at each aircraft position; coastal mean-water baseline prevents bathymetry-as-air-surface. Outside-extract height clamped to terrain edge, not verified world terrain.',
            input_property='atmosphere/wind-{north,east,down}-fps; custom total vector, built-in turbulence disabled',
            native_readback='atmosphere/total-wind-{north,east,down}-fps',
            initialization='Ground IC velocity=desired air vector+wind; runtime FGWinds and Auxiliary refreshed with suspended integration, no pose overwrite',
            audit=dict(maximum_air_ground_closure_error_mps=closure,
                warmup_maximum_absolute_alpha_rad=float(abs(warmup_envelope[:,0]).max()),
                warmup_maximum_absolute_roll_deg=float(np.rad2deg(abs(warmup_envelope[:,2]).max())),
                warmup_minimum_altitude_asl_m=float(warmup_envelope[:,3].min()),
                maximum_absolute_commanded_crab_deg=float(np.rad2deg(abs(history[:,index_of['commanded_crab_rad']]).max())),
                minimum_airspeed_mps=float(history[:,index_of['airspeed_mps']].min()),maximum_airspeed_mps=float(history[:,index_of['airspeed_mps']].max()),
                minimum_groundspeed_mps=float(history[:,index_of['groundspeed_mps']].min()),maximum_groundspeed_mps=float(history[:,index_of['groundspeed_mps']].max())))
    return states,metadata

def samples_from_poses(poses):
    positions=poses[:,:3];quaternions=poses[:,3:]
    # Derivatives of the exported local projection, including its height and
    # curvature convention, rather than mismatched geocentric velocities.
    velocity=np.gradient(positions,1/HZ,axis=0,edge_order=2)
    rotations=Rotation.from_quat(quaternions)
    interval=(rotations[1:]*rotations[:-1].inv()).as_rotvec()*HZ
    angular=np.vstack([interval[0],(interval[:-1]+interval[1:])*.5,interval[-1]])
    return np.column_stack((positions,velocity,quaternions,angular))

def spectral_ship_job(job):
    """Spawn entry point: isolated bathymetry/ctypes fluid state, no RNG use."""
    from spectral_seakeeping import vessel_states as spectral_vessel_states
    index,scene,levels,times,visual,model_id,forcing,context,placement_radius=job
    water=NavigableWater(scene,float(levels.min()),placement_radius)
    try:poses,metadata=spectral_vessel_states(scene,water,levels,times,visual,model_id,None,None,HZ,forcing,planned_context=context)
    except Exception as error:raise ValueError(f'Spectral ship {model_id} failed: {error}') from error
    return index,poses,metadata


def parallel_spectral_ships(jobs,workers):
    """Fail promptly and stop only this pool if any independent motion fails."""
    # NumPy is already loaded in the parent. These temporary process variables
    # bound newly spawned BLAS runtimes; they do not change user/system settings.
    names=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS')
    previous={name:os.environ.get(name) for name in names};results=[None]*len(jobs)
    try:
        for name in names:os.environ[name]='1'
        with multiprocessing.get_context('spawn').Pool(processes=min(workers,len(jobs))) as pool:
            for index,poses,metadata in pool.imap_unordered(spectral_ship_job,jobs,chunksize=1):
                if not 0<=index<len(results) or results[index] is not None:raise ValueError('Duplicate or invalid spectral worker result')
                results[index]=(poses,metadata)
        if any(row is None for row in results):raise ValueError('Missing spectral worker result')
        return results
    finally:
        for name,value in previous.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name]=value


def prepare(scene_path,output,ships=1,aircraft=1,duration=10,seed=42,utc='2026-06-20T16:18:00Z',static_water=False,large_ships=0,aircraft_model='Aircraft',boat_model='Workboat',large_ship_model='CargoShip',seakeeping='appearance',ocean_grid=128,ocean_wind=5.,ocean_fetch=20000.,ocean_wind_from=270.,ocean_seed=42,ship_fleet=None,placement_radius=None,aircraft_altitude_m=None,ship_workers=1,aircraft_wind=None,aircraft_motion=None,ship_speeds=None,route_fit='full',max_froude=.35):
    if seakeeping not in ('appearance','bem_linear','spectral_pressure'):raise ValueError('Unknown seakeeping mode')
    if type(ship_workers) is not int or not 1<=ship_workers<=3:raise ValueError('Ship workers must be integer1-3')
    if ship_workers!=1 and seakeeping!='spectral_pressure':raise ValueError('Parallel ship workers require spectral_pressure')
    if aircraft_altitude_m is not None and (type(aircraft_altitude_m) not in (int,float) or not math.isfinite(aircraft_altitude_m) or not -500<=aircraft_altitude_m<=20000):raise ValueError('Aircraft altitude ASL must be finite in[-500,20000]metres')
    if placement_radius is not None and (type(placement_radius) not in (int,float) or not math.isfinite(placement_radius) or not 50<=placement_radius<=100000):raise ValueError('Placement radius must be50-100000 metres')
    explicit=None
    if ship_fleet is not None:
        catalog,catalog_sha=load_catalog();explicit=ship_fleet_selection(catalog,ship_fleet)
        # An explicit selection replaces only the old ship-role counts/models.
        # Aircraft selection/count and legacy calls remain unchanged.
        ships=sum(item['role']=='boat' for item in explicit)
        large_ships=sum(item['role']=='large_ship' for item in explicit)
    if not (all(isinstance(v,int) and v>=0 for v in (ships,aircraft,large_ships)) and 1<=ships+aircraft+large_ships<=32 and math.isfinite(duration) and .1<=duration<=3600):raise ValueError('Use 1â€“32 total fleet actors and 0.1â€“3600 seconds')
    count=ships+aircraft+large_ships;ticks=math.ceil((duration+.05)*HZ)+1
    if 24+ticks*count*104>512*1024**2:raise ValueError('Fleet clip would exceed 512 MiB; reduce count/duration')
    if explicit is None:catalog,catalog_sha=load_catalog()
    selected={};flight_models={};motor_arrays=[];motor_laws=[];motor_bindings=[]
    for role,model_id,number in [('boat',boat_model,ships),('large_ship',large_ship_model,large_ships),('aircraft',aircraft_model,aircraft)]:
        if number and (role=='aircraft' or explicit is None):selected[role]=resolve(catalog,model_id,role)
    utc=dt.datetime.fromisoformat(utc.replace('Z','+00:00')).astimezone(dt.timezone.utc).isoformat().replace('+00:00','Z')
    if aircraft_wind is not None:
        from flight_wind import config
        settings=config(aircraft_wind)
        from dataclasses import asdict
        aircraft_wind=asdict(settings)
        # Internal epoch is passed separately so public config remains strict.
        aircraft_wind['utc_epoch_s']=dt.datetime.fromisoformat(utc.replace('Z','+00:00')).timestamp()
    scene_path=Path(scene_path);scene=json.loads(scene_path.read_text());times=np.arange(ticks)/HZ
    forcing=None
    if seakeeping=='spectral_pressure':
        from spectral_seakeeping import forcing_parameters
        forcing=forcing_parameters(ocean_grid,ocean_wind,ocean_fetch,ocean_wind_from,ocean_seed)
        if scene.get('coast',{}).get('status')!='resolved':raise ValueError('Spectral ships require resolved coastal water')
    rng=np.random.default_rng(seed&0xffffffff);actors=[];results=[];occupied=[];ship_bindings=[]
    if ships+large_ships:
        levels=water_levels(scene,utc,times,static_water);water=NavigableWater(scene,float(levels.min()),placement_radius)
        if route_fit not in ('full','recorded') or not (type(max_froude) in (int,float) and .1<=max_froude<=.45):raise ValueError('route_fit full|recorded, max_froude .1-.45')
        water.fit_recorded_only=route_fit=='recorded';water.froude_cap=float(max_froude)
        # Large ships claim space first. Never downscale a requested hull.
        if explicit is not None:
            # Reserve the largest footprints first, stable on the input index.
            choices=sorted(explicit,key=lambda item:(-item['visual']['length_m'],-item['visual']['beam_m'],item['request_index']))
        else:
            choices=[dict(model_id=large_ship_model,visual=selected['large_ship'][0],role='large_ship')]*large_ships if large_ships else []
            if ships:choices += [dict(model_id=boat_model,visual=selected['boat'][0],role='boat')]*ships
        if ship_speeds is not None:
            # Optional per-ship transit speed commands (aligned with --ship-fleet request order). Applied to copies of
            # the visual specs only; the route keeps its displacement guard (0.1-20 m/s, Froude <= .35).
            if explicit is None or len(ship_speeds)!=len(explicit):raise ValueError('--ship-speeds needs one speed per --ship-fleet model')
            if any(type(v) not in (int,float) or not math.isfinite(v) or not .1<=v<=20 for v in ship_speeds):raise ValueError('Ship speeds must be finite in[.1,20]m/s')
            def _with_speed(choice):
                visual=copy.deepcopy(choice['visual']);visual['transit_speed_override_mps']=float(ship_speeds[choice['request_index']]);visual['transit_speed_froude_cap']=float(max_froude)
                return dict(choice,visual=visual)
            choices=[_with_speed(c) for c in choices]
        parallel_results=None
        if ship_workers>1:
            from spectral_seakeeping import plan_vessel_context
            jobs=[]
            # Route planning, occupied-corridor mutation and RNG consumption
            # remain serial in exactly the default choice order. Workers have
            # no random choices, shared handles or output-file writes.
            for i,choice in enumerate(choices):
                context=plan_vessel_context(water,times,choice['visual'],choice['model_id'],rng,occupied,HZ,forcing)
                jobs.append((i,scene,levels,times,choice['visual'],choice['model_id'],forcing,context,placement_radius))
            parallel_results=parallel_spectral_ships(jobs,ship_workers)
        for i,choice in enumerate(choices):
            model_id,visual=choice['model_id'],choice['visual']
            profile=tuple(visual[k] for k in ['length_m','beam_m','draft_m'])
            if seakeeping=='bem_linear':
                from bem_seakeeping import vessel_states as bem_vessel_states
                poses,metadata=bem_vessel_states(scene,water,levels,times,visual,model_id,rng,occupied,HZ)
            elif seakeeping=='spectral_pressure':
                from spectral_seakeeping import vessel_states as spectral_vessel_states
                poses,metadata=parallel_results[i] if parallel_results is not None else spectral_vessel_states(scene,water,levels,times,visual,model_id,rng,occupied,HZ,forcing)
            else:poses,metadata=vessel_states(scene,water,levels,times,profile,rng,occupied)
            actor={'id':f'ship_{i:04d}','class':'ship','visual_model':model_id,'height_m':visual['height_m'],**metadata}
            if explicit is not None:
                actor['fleet_role']=choice['role']
                ship_bindings.append(dict(actor_id=actor['id'],model_id=model_id,role=choice['role'],request_index=choice['request_index']))
            actors.append(actor);results.append(samples_from_poses(poses))
    for i in range(aircraft):
        visual,profile=selected['aircraft'];poses,metadata=aircraft_states(scene,times,i,aircraft,rng,visual,profile,aircraft_altitude_m,aircraft_wind,aircraft_motion)
        if '_motor_records' in metadata:
            motor_arrays.append(metadata.pop('_motor_records'))
            for motor in profile['motors']:
                motor_bindings.append(dict(actor_id=f'aircraft_{i:04d}',part_name=motor['part_name'],track_index=len(motor_laws)))
                motor_laws.append([profile['motor_tau_s'],profile['motor_acceleration_rad_s2'],motor['spin']])
        xml=metadata.pop('_flight_model_xml');xml_sha=metadata['flight_model_xml_sha256'];profile_id=metadata['flight_profile_id']
        if profile_id in flight_models and flight_models[profile_id]['model_xml_sha256']!=xml_sha:raise ValueError('Inconsistent model definitions for one profile')
        flight_models[profile_id]=dict(profile_id=profile_id,profile=profile,model_xml_file='flight_models/'+xml_sha+'.xml',model_xml_sha256=xml_sha,xml=xml)
        actors.append({'id':f'aircraft_{i:04d}','class':'aircraft','visual_model':aircraft_model,**metadata})
        if explicit is not None:actors[-1]['fleet_role']='aircraft'
        results.append(samples_from_poses(poses))
    samples=np.stack(results,axis=1)
    if not np.isfinite(samples).all() or abs(samples[:,:,:2]).max()>100000 or abs(samples[:,:,2]).max()>20000 or np.linalg.norm(samples[:,:,3:6],axis=2).max()>1000:raise ValueError('Fleet state bounds exceeded')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);binary=output/'fleet.bin'
    if aircraft_wind is not None:
        from flight_wind import preserve_aircraft_wind
        preserve_aircraft_wind(output,actors)
    if forcing:
        from spectral_seakeeping import preserve
        preserve(output,actors,forcing)
    for actor in actors:
        for record in actor.get('seakeeping_records',[]):
            item=record['coefficients'];source=ROOT/item['hull_file']
            relative='hydrodynamic_hulls/'+item['hull_sha256']+'.json'
            destination=output/relative;destination.parent.mkdir(exist_ok=True)
            if digest(source)!=item['hull_sha256']:raise ValueError('Hydrodynamic hull changed during preparation')
            destination.write_bytes(source.read_bytes());item['hull_file']=relative
            record['convergence_reference_coefficients']['hull_file']=relative
    binary.write_bytes(struct.pack('<4sIIId',b'TTF1',1,count,ticks,1/HZ)+samples.astype('<f8').tobytes())
    manifest={'schema_version':1,'binary_file':str(binary.resolve()),'binary_sha256':digest(binary),'scene_sha256':digest(scene_path),'utc':utc,'static_water':static_water,'seed':seed,'duration_s':duration,'clip_duration_s':float(times[-1]),'sample_hz':HZ,'actors':actors,'ships':ships,'large_ships':large_ships,'aircraft':aircraft,'coordinate_frame':'local ENU metres; quaternion xyzw rotates body forward/left/up into ENU; angular velocity ENU rad/s','pose_reference':'aircraft aerodynamic origin; ship centre at still waterline plus damped heave','backend_provenance':{'jsbsim':'1.3.2 LGPL-2.1 external process','marine':json.loads((ROOT/'tools/vendor/marine/provenance.json').read_text()),'flight_model_sha256':digest(ROOT/'data/dynamics/aircraft/tt_generic/tt_generic.xml')},'limitations':['Generic models, not calibrated aircraft or named ships. Visual asset provenance is recorded separately by Unreal.','Ship wave response is an appearance prior, not force-coupled 6DOF seakeeping; no wakes, wind, traffic rules, port entry or collisions with unmapped structures.','Straight ship corridors use mapped coastal water, verified bathymetry and conservative circular hull clearance. Depth is historical source evidence, not navigation assurance.','Aircraft cruise may leave the scene extract. No outside-extract terrain/obstacle checks, airspace rules, takeoff or landing.','Orthometric/JSBSim altitude approximation; geoid conversion pending.','Wave field assumes offshore full amplitude; no breaking-wave/shore attenuation model.'],'audit':{'passed':True,'finite_samples':int(ticks*count),'max_speed_mps':float(np.linalg.norm(samples[:,:,3:6],axis=2).max()),'max_angular_speed_rad_s':float(np.linalg.norm(samples[:,:,10:13],axis=2).max()),'minimum_quaternion_norm':float(np.linalg.norm(samples[:,:,6:10],axis=2).min())}}
    manifest['backend_provenance']['installed_versions']={name:importlib.metadata.version(name) for name in ('jsbsim','scipy','numpy','shapely')}
    manifest['generator_sources']={name:digest(ROOT/'tools'/name) for name in ('prepare_fleet.py','flight_dynamics.py','marine_dynamics.py')}
    if any(a.get('motion_family')=='powered_rotorcraft' for a in actors):
        manifest['generator_sources']['rotorcraft_dynamics.py']=digest(ROOT/'tools/rotorcraft_dynamics.py')
    manifest['water_reference']='Continuous linear tide interpolation; rendered water plane quantized to 1 mm differs by at most 0.5 mm.'
    for item in flight_models.values():
        model_path=output/item['model_xml_file'];model_path.parent.mkdir(exist_ok=True);model_path.write_bytes(item.pop('xml'))
    manifest.update(schema_version=2,visual_catalog_file='data/assets/vehicles/fleet_catalog.json',visual_catalog_sha256=catalog_sha,
        requested_models=dict(boat=boat_model if ships else None,large_ship=large_ship_model if large_ships else None,aircraft=aircraft_model if aircraft else None),
        flight_models=list(flight_models.values()),flight_profile_library_sha256=digest(FLIGHT_PROFILES_FILE) if aircraft else None,
        pose_reference='Selected aircraft simulation/body reference, not measured manufacturer CG; ship reference at still waterline plus appearance heave')
    if explicit is not None:
        manifest.update(schema_version=3,ship_fleet=sorted(ship_bindings,key=lambda item:item['request_index']))
        manifest['requested_models'].update(boat=None,large_ship=None)
        validate_ship_membership(manifest,catalog['models'])
    if placement_radius is not None:
        manifest['scenario_metadata']=dict(placement_radius_m=float(placement_radius),placement_center_enu_m=[0,0,0],
            placement_scope='Straight ship corridors plus conservative full-hull clearance discs restricted to scene-origin circle; original depth/shore/collision checks retained')
    if aircraft_altitude_m is not None:
        manifest.setdefault('scenario_metadata',{})['aircraft_altitude_override_asl_m']=float(aircraft_altitude_m)
    if aircraft_motion is not None:
        manifest.setdefault('scenario_metadata',{})['rotorcraft_motion']=json.loads(json.dumps(aircraft_motion))
    if aircraft_wind is not None:
        manifest['aircraft_wind']={key:value for key,value in aircraft_wind.items() if key!='utc_epoch_s'}
        manifest['generator_sources']['flight_wind.py']=digest(ROOT/'tools/flight_wind.py')
    if ship_workers>1:
        manifest.setdefault('scenario_metadata',{})['ship_motion_preparation']=dict(maximum_spawn_workers=ship_workers,
            effective_spawn_workers=min(ship_workers,ships+large_ships),route_planning='serial_original_choice_order_rng_and_occupied_corridors',
            motion_execution='isolated_spawn_processes_restored_planned_hulls_and_fresh_fluid_handles',actor_order='original_choice_order',
            child_blas_threads=1)
    manifest['generator_sources'].update({name:digest(ROOT/'tools'/name) for name in ['fleet_assets.py','fleet_articulations.py','flight_profiles.py','flight_geometry.py']})
    if motor_arrays:
        from motor_replay import write as write_motors
        manifest['motor_stream']=write_motors(output/'motors.bin',np.concatenate(motor_arrays,axis=1),motor_laws)
        manifest['motor_stream']['bindings']=motor_bindings
        manifest['generator_sources'].update({name:digest(ROOT/'tools'/name) for name in ['motor_dynamics.py','motor_replay.py','multirotor_dynamics.py']})
    manifest['seakeeping_mode']=seakeeping
    if forcing:
        manifest['ocean_forcing']=forcing
        environment=dict(kind='truthtracks_spectral_seakeeping_environment_v1',scene_sha256=manifest['scene_sha256'],
            origin=scene['origin'],coast=dict(water_surface_local_m=scene['coast']['water_surface_local_m']),
            coastal_tides={key:scene.get('coastal_tides',{}).get(key) for key in ('status','samples')},ocean_forcing=forcing)
        payload=(json.dumps(environment,indent=2)+'\n').encode('utf-8')
        if len(payload)>131072:raise ValueError('Spectral environment snapshot exceeds size bound')
        manifest['seakeeping_environment_file']='seakeeping_environment.json'
        manifest['seakeeping_environment_sha256']=hashlib.sha256(payload).hexdigest()
        (output/manifest['seakeeping_environment_file']).write_bytes(payload)
        manifest['generator_sources'].update({name:digest(ROOT/'tools'/name) for name in ['spectral_seakeeping.py','hydrodynamic_hull.py','ocean_fluid.py']})
        manifest['limitations'][1]='Instantaneous wetted-hull incident-pressure heave/roll/pitch with explicit loading/added-mass/damping priors plus generic planar manoeuvring. No diffraction/radiation memory/slamming/flooding or calibrated named-ship response.'
        manifest['pose_reference']='Ship waterline mesh reference rotated about scenario CG with integrated incident-pressure heave/roll/pitch. Aircraft reference unchanged.'
    if seakeeping=='bem_linear' and ships+large_ships:
        environment=dict(kind='truthtracks_seakeeping_environment_v1',scene_sha256=manifest['scene_sha256'],
            origin=scene['origin'],coast=dict(water_surface_local_m=scene['coast']['water_surface_local_m']),
            coastal_tides={key:scene.get('coastal_tides',{}).get(key) for key in ('status','samples')})
        payload=(json.dumps(environment,indent=2)+'\n').encode('utf-8')
        if len(payload)>131072:raise ValueError('Seakeeping environment snapshot exceeds size bound')
        manifest['seakeeping_environment_file']='seakeeping_environment.json'
        manifest['seakeeping_environment_sha256']=hashlib.sha256(payload).hexdigest()
        (output/manifest['seakeeping_environment_file']).write_bytes(payload)
        manifest['generator_sources'].update({name:digest(ROOT/'tools'/name) for name in ['hydrodynamic_hull.py','solve_vessel_seakeeping.py','bem_seakeeping.py']})
        manifest['backend_provenance']['installed_versions'].update({name:importlib.metadata.version(name) for name in ('capytaine','pandas','xarray')})
        manifest['limitations'][1]='Experimental constrained linear wave-force response plus generic planar manoeuvring; see per-actor coefficients/priors/mesh refinement. No full nonlinear 6DOF or measured vessel validation.'
        manifest['pose_reference']='Ship mesh at waterline with rotation about scenario CG and force-derived steady heave/roll/pitch. Aircraft reference as declared in selected catalog.'
    if aircraft:
        manifest['flight_profile_library_file']='flight_profile_library.json'
        (output/manifest['flight_profile_library_file']).write_bytes(FLIGHT_PROFILES_FILE.read_bytes())
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--aircraft-model',default='Aircraft');p.add_argument('--boat-model',default='Workboat');p.add_argument('--large-ship-model',default='CargoShip')
    p.add_argument('--ship-fleet',nargs='+',help='Explicit ship model IDs (or one JSON string array), replacing legacy ship counts/models; maximum32 total actors')
    p.add_argument('--placement-radius',type=float,help='Ship route/full-hull radius about local scene origin,50-100000m; default unrestricted within mapped water')
    p.add_argument('--aircraft-altitude',type=float,help='First aircraft altitude ASL[-500,20000]m; requires100m clearance above scene terrain/building/coastal mean-water baseline; later aircraft add100m layers')
    p.add_argument('--aircraft-wind-u10',type=float,help='Enable physical fixed-wing wind: reference10m mean speed0..60m/s; absent preserves calm legacy behavior')
    p.add_argument('--aircraft-wind-from',type=float,default=270.);p.add_argument('--aircraft-wind-roughness',type=float,default=.0002)
    p.add_argument('--aircraft-turbulence-rms',type=float,default=2.);p.add_argument('--aircraft-wind-seed',type=int,default=42)
    p.add_argument('--aircraft-wind-warmup',type=float,default=20.);p.add_argument('--aircraft-max-crab',type=float,default=50.)
    p.add_argument('--rotor-segments',help='Low-level rotorcraft motion: comma list DURATION_S:SPEED_MPS (e.g. 5:0,6:3 = hover 5 s then 3 m/s); last segment runs to the clip end; absent keeps the default cruise')
    p.add_argument('--rotor-accel',type=float,default=1.,help='Peak acceleration between rotorcraft segments, m/s2')
    p.add_argument('--rotor-clearance',type=float,default=40.,help='Rotorcraft height above the highest terrain/roof/mean water within the route corridor, >=15 m')
    p.add_argument('--rotor-centre',help='E,N route midpoint in scene metres (default origin)');p.add_argument('--rotor-heading',type=float,help='Route heading, compass degrees (default random)')
    p.add_argument('--rotor-corridor',type=float,default=20.,help='Checked corridor half-width beyond the rotor radius, m')
    p.add_argument('--ship-speeds',help='Optional JSON list of per-ship transit speed commands, m/s, aligned with --ship-fleet (displacement guard: Froude<=.35, <=20m/s); absent keeps each model default')
    p.add_argument('--route-fit',choices=['full','recorded'],default='full',help='full (default): the whole route incl. seakeeping pre-roll fits the placement radius; recorded: only the final --duration seconds (the clip) must, the pre-roll runs on the backward extension in navigable water')
    p.add_argument('--max-froude',type=float,default=.35,help='Displacement route guard, Froude number (default .35, at most .45)')
    p.add_argument('--ship-workers',type=int,choices=(1,2,3),default=1,help='Independent spectral-pressure ship motion spawn workers; routes/collisions remain serial; default1')
    p.add_argument('--seakeeping',choices=['appearance','bem_linear','spectral_pressure'],default='appearance')
    p.add_argument('--ocean-grid',type=int,default=128);p.add_argument('--ocean-wind',type=float,default=5.)
    p.add_argument('--ocean-fetch',type=float,default=20000.);p.add_argument('--ocean-wind-from',type=float,default=270.)
    p.add_argument('--ocean-seed',type=int,default=42)
    for name,default in [('ships',1),('aircraft',1),('large-ships',0),('seed',42)]:p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--duration',type=float,default=10);p.add_argument('--utc',default='2026-06-20T16:18:00Z');p.add_argument('--static-water',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    try:
        selection=a.ship_fleet
        if selection and len(selection)==1 and selection[0].lstrip().startswith('['):selection=json.loads(selection[0])
        wind=None if a.aircraft_wind_u10 is None else dict(u10_mps=a.aircraft_wind_u10,from_deg=a.aircraft_wind_from,roughness_m=a.aircraft_wind_roughness,
            turbulence_rms_mps=a.aircraft_turbulence_rms,seed=a.aircraft_wind_seed,warmup_s=a.aircraft_wind_warmup,max_crab_deg=a.aircraft_max_crab)
        motion=None if a.rotor_segments is None else dict(segments=[[float(x) for x in item.split(':')] for item in a.rotor_segments.split(',')],accel_mps2=a.rotor_accel,
            clearance_m=a.rotor_clearance,centre_enu_m=None if a.rotor_centre is None else [float(x) for x in a.rotor_centre.split(',')],heading_deg=a.rotor_heading,corridor_m=a.rotor_corridor)
        m=prepare(a.scene,a.output,a.ships,a.aircraft,a.duration,a.seed,a.utc,a.static_water,a.large_ships,a.aircraft_model,a.boat_model,a.large_ship_model,a.seakeeping,a.ocean_grid,a.ocean_wind,a.ocean_fetch,a.ocean_wind_from,a.ocean_seed,ship_fleet=selection,route_fit=a.route_fit,max_froude=a.max_froude,ship_speeds=None if a.ship_speeds is None else [float(v) for v in json.loads(a.ship_speeds)],placement_radius=a.placement_radius,aircraft_altitude_m=a.aircraft_altitude,ship_workers=a.ship_workers,aircraft_wind=wind,aircraft_motion=motion)
        (a.output/'status.json').write_text(json.dumps({'status':'complete','message':f'Prepared {len(m["actors"])} fleet actors'}));print(json.dumps(m['audit']))
    except Exception as error:
        (a.output/'status.json').write_text(json.dumps({'status':'failed','message':str(error)}));raise

if __name__=='__main__':main()
