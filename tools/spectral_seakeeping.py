"""Original incident-pressure hull response driven by the rendered ocean, MIT.

Instantaneous wetted triangles, deep-water Wheeler-limit vertical stretching,
and degree-two pressure/moment quadrature. Heave/roll/pitch are integrated;
Clarke83 supplies constrained planar manoeuvring. This is not diffraction,
radiation memory, slamming, flooding or measured vessel identification.
"""
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hydrodynamic_hull import ROOT, digest, load_hull, load_motion_hull, refined_surface
from marine_dynamics import Vessel
from ocean_fluid import OceanFluid, depth_profile

RHO=1025.
G=9.80665
QUADRATURE=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
SOURCES=('Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h',
         'Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h',
         'tools/ocean_fluid.cpp','tools/ocean_fluid.py','tools/spectral_seakeeping.py',
         'tools/hydrodynamic_hull.py','tools/marine_dynamics.py','tools/marine_hull_profiles.py')


def forcing_parameters(grid=128,wind_u10_mps=5.,fetch_m=20000.,wind_from_deg=270.,seed=42):
    if type(grid) is not int or grid not in (64,128,256):raise ValueError('Coupled ocean grid must be64,128 or256')
    if type(seed) is not int or not -(2**31)<=seed<2**31:raise ValueError('Ocean seed must be int32')
    if not all(math.isfinite(v) for v in (wind_u10_mps,fetch_m,wind_from_deg)) or not 0<=wind_u10_mps<=35 or not 100<=fetch_m<=1e6 or not 0<=wind_from_deg<360:
        raise ValueError('Invalid spectral forcing parameters')
    return dict(model='truthtracks_deep_water_jonswap_fft_v2',grid=grid,wind_u10_mps=float(wind_u10_mps),
                fetch_m=float(fetch_m),wind_from_deg=float(wind_from_deg),seed=seed,
                spatial_sampling='fft_nodes_iL_over_N_bilinear_periodic',ship_response='incident_pressure_hull_v1')


def clip_surface(triangles,elevation):
    """Clip oriented triangles against their linearly interpolated free surface."""
    triangles=np.asarray(triangles,float);elevation=np.asarray(elevation,float)
    signed=triangles[:,:,2]-elevation;wet=signed<=0;count=wet.sum(axis=1)
    result=[triangles[count==3]]
    # Rotate cyclically, preserving the source outward winding.
    for number in (1,2):
        selected=triangles[count==number];s=signed[count==number];w=wet[count==number]
        if not len(selected):continue
        first=np.argmax(w if number==1 else ~w,axis=1)
        order=(first[:,None]+np.arange(3))%3
        p=np.take_along_axis(selected,order[:,:,None],axis=1)
        d=np.take_along_axis(s,order,axis=1)
        a=p[:,0]+(p[:,1]-p[:,0])*(d[:,0]/(d[:,0]-d[:,1]))[:,None]
        b=p[:,0]+(p[:,2]-p[:,0])*(d[:,0]/(d[:,0]-d[:,2]))[:,None]
        if number==1:result.append(np.stack((p[:,0],a,b),axis=1))
        else:
            result.append(np.stack((a,p[:,1],p[:,2]),axis=1))
            result.append(np.stack((a,p[:,2],b),axis=1))
    return np.concatenate(result)


def pressure_load(triangles,cg,fluid=None,amplitude=1.):
    """Return ENU force and moment about CG in N and N*m."""
    points=triangles.reshape(-1,3).copy();points[:,2]=0
    eta=np.zeros(len(points)) if fluid is None else fluid.sample(points)[:,0]*amplitude
    wet=clip_surface(triangles,eta.reshape(-1,3))
    if not len(wet):return np.zeros(3),np.zeros(3)
    area_vector=np.cross(wet[:,1]-wet[:,0],wet[:,2]-wet[:,0])*.5
    quadrature=np.einsum('qv,tvc->tqc',QUADRATURE,wet)
    locations=quadrature.reshape(-1,3)
    if fluid is None:head=-locations[:,2]
    else:
        probe=locations.copy();probe[:,2]=0
        surface=fluid.sample(probe)[:,0]*amplitude
        # D->infinity limit of z*=D*(D+z)/(D+eta)-D. This gives
        # zero total gauge pressure at the instantaneous surface. The original
        # deep-water dispersion/pressure field is retained; no finite-depth claim.
        probe[:,2]=np.clip(locations[:,2]-surface,fluid.depths[-1],0)
        head=-locations[:,2]+fluid.sample(probe)[:,1]*amplitude
    force=-RHO*G*np.maximum(head,0).reshape(-1,3,1)*area_vector[:,None,:]/3
    moment=np.cross(quadrature-np.asarray(cg),force)
    return force.sum(axis=(0,1)),moment.sum(axis=(0,1))


class PressureHull:
    def __init__(self,data,spacing=None):
        self.data=data;self.length=float(data['length_m']);self.beam=float(data['beam_m']);self.draft=float(data['draft_m'])
        self.spacing=float(spacing if spacing is not None else min(2.,self.beam/4))
        self.vertices,self.faces=refined_surface(data,self.spacing)
        self.triangles=self.vertices[self.faces]
        f,m=pressure_load(self.triangles,np.zeros(3))
        if f[2]<=0 or np.linalg.norm(f[:2])>f[2]*1e-8:raise ValueError('Hull hydrostatics are not a closed upright surface')
        cg_fraction=.1
        if data.get('geometry_match')=='parametric_scenario_proxy':
            cg_fraction=data['scenario_loading'].get('cg_z_over_draft')
            if type(cg_fraction) not in (int,float) or not math.isfinite(cg_fraction) or not -.9<=cg_fraction<=.5:
                raise ValueError('Scenario proxy CG loading prior must be finite within[-.9,.5]draft')
        self.mass=f[2]/G;self.cg=np.array([-m[1]/f[2],m[0]/f[2],cg_fraction*self.draft])
        # Explicit scenario priors. Real loading and added-mass/radiation
        # coefficients are not available for the generic source hulls.
        self.rigid=np.array([self.mass,self.mass*(.35*self.beam)**2,self.mass*(.25*self.length)**2])
        self.added_fraction=np.array([.6,.25,.75]);self.effective=self.rigid*(1+self.added_fraction)
        stiffness=[]
        for axis,delta in enumerate((1e-3,1e-5,1e-5)):
            q=np.zeros(3);q[axis]=delta
            a=self.force(q,0,0,0,None);b=self.force(-q,0,0,0,None)
            stiffness.append(-(a-b)/(2*delta))
        self.stiffness=np.array(stiffness).T
        symmetric=(self.stiffness+self.stiffness.T)*.5
        scale=np.sqrt(self.effective);normal=symmetric/scale[:,None]/scale[None,:]
        eigen,vectors=np.linalg.eigh(normal)
        if eigen.min()<=0:raise ValueError('Scenario CG/loading gives an unstable hull')
        self.omega=np.sqrt(eigen);self.damping_ratio=.25
        self.damping=scale[:,None]*(vectors@np.diag(2*self.damping_ratio*self.omega)@vectors.T)*scale[None,:]

    def geometry(self,q,east,north,heading):
        rotation=Rotation.from_euler('ZYX',[heading,q[2],q[1]])
        cg=np.array([east,north,self.cg[2]+q[0]])
        vertices=rotation.apply(self.vertices-self.cg)+cg
        return vertices,rotation,cg

    def force(self,q,east,north,heading,fluid,amplitude=1.):
        vertices,rotation,cg=self.geometry(q,east,north,heading)
        force,moment=pressure_load(vertices[self.faces],cg,fluid,amplitude)
        roll_axis=rotation.apply([1,0,0]);pitch_axis=Rotation.from_euler('Z',heading).apply([0,1,0])
        return np.array([force[2]-self.mass*G,moment@roll_axis,moment@pitch_axis])

    def acceleration(self,q,velocity,east,north,heading,fluid,amplitude=1.):
        force=self.force(q,east,north,heading,fluid,amplitude)
        return (force-self.damping@velocity)/self.effective,force

    def metadata(self):
        result = dict(hull_sha256=self.data['hull_sha256'],hull_file=self.data['hull_file'],
            source_fbx_sha256=self.data['source_fbx_sha256'],panel_spacing_m=self.spacing,
            refined_triangles=len(self.faces),center_of_mass_m=self.cg.tolist(),mass_kg=self.mass,
            rigid_inertia_diagonal=self.rigid.tolist(),added_mass_fraction_prior=self.added_fraction.tolist(),
            effective_inertia_diagonal=self.effective.tolist(),hydrostatic_stiffness=self.stiffness.tolist(),
            damping_matrix_prior=self.damping.tolist(),modal_damping_ratio_prior=self.damping_ratio,
            natural_periods_s=(2*math.pi/self.omega).tolist(),
            pressure_quadrature='three degree-two Gaussian points per clipped triangular face',
            stretching='deep-water Wheeler limit z_star=z-eta',dofs=['heave','roll','pitch'])
        if self.data.get('geometry_match') == 'parametric_scenario_proxy':
            result.update(geometry_match='parametric_scenario_proxy',
                hydrodynamic_dimensions_m=[self.length,self.beam,self.draft],
                proxy_definition=self.data['proxy_definition'],scenario_loading=self.data['scenario_loading'],
                geometry_scope='Original pressure-hull scenario proxy bound to selected visual FBX; not extracted underwater artwork or identified vessel loading')
        return result


def proxy_transit_speed(visual,length):
    """Explicit low-speed scenario command; never silently clamp a profile."""
    if not math.isfinite(length) or length<=0:raise ValueError('Invalid physical hull length for transit')
    spec=visual.get('hydrodynamic_hull',{})
    speed=spec.get('transit_speed_mps',3.)
    if visual.get('transit_speed_override_mps') is not None:
        # explicit per-run command (prepare_fleet --ship-speeds, ocean dataset): displacement guard Froude .35 / 20 m/s
        # instead of the catalog transit bounds; recorded in the actor transit metadata
        cap=float(visual.get('transit_speed_froude_cap',.35));speed=float(visual['transit_speed_override_mps']);maximum=min(20.,cap*math.sqrt(G*length))
        if not math.isfinite(speed) or not .1<=speed<=maximum+1e-12:raise ValueError('Transit speed override exceeds the displacement guard (Froude cap, 20 m/s)')
        return speed,[.1,maximum],cap
    limit=spec.get('maximum_froude_prior',.35)
    if type(limit) not in (int,float) or not math.isfinite(limit) or not .01<=limit<=.35:raise ValueError('Invalid displacement Froude prior')
    maximum=min(20.,float(limit)*math.sqrt(G*length))
    bounds=spec.get('transit_speed_bounds_mps',[.1,maximum])
    if (not isinstance(bounds,list) or len(bounds)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in bounds) or
        not .1<=bounds[0]<=bounds[1]<=maximum+1e-12 or type(speed) not in (int,float) or not math.isfinite(speed) or not bounds[0]<=speed<=bounds[1]):
        raise ValueError('Transit command/bounds exceed explicit low-speed displacement prior')
    return float(speed),list(bounds),float(limit)


def plan_vessel_context(water,times,visual,model_id,rng,occupied,hz,forcing):
    """Serial deterministic hull/route plan; contains no live fluid handles.

    Route allocation alone mutates the shared RNG/occupied list. The returned
    plain dictionary/numpy arrays can cross a spawn-process boundary without
    rerouting or recalculating loading/eigensystems in a worker.
    """
    data=load_motion_hull(model_id,visual)
    proxy=data.get('geometry_match')=='parametric_scenario_proxy'
    # Preserve the original two hulls' exact quadrature. New proxies are sampled
    # against their scale; their finite panel spacing is saved for refinement QA.
    spacing=max(.15,min(10.,data['length_m']/48.,data['beam_m']/4.)) if proxy else None
    hull=PressureHull(data,spacing)
    visual_corners=None;navigation_draft=hull.draft
    if proxy:
        # Artwork may have propellers/keels below the chosen pressure proxy.
        # Native mesh boxes are conservative obstacle-clearance geometry only.
        corners=[]
        for part in visual['parts'].values():
            origin=np.asarray(part['bounds_origin_cm'],float);extent=np.asarray(part['bounds_extent_cm'],float)
            position=np.asarray(part['position_flu_m'],float)
            for signs in itertools.product((-1,1),repeat=3):
                corners.append((origin+extent*np.asarray(signs))*[.01,-.01,.01]+position)
        visual_corners=np.asarray(corners)
        if visual_corners.shape!=(8,3) or not np.isfinite(visual_corners).all():raise ValueError('Ship proxy needs one finite native visual body box')
        navigation_draft=max(hull.draft,float(-visual_corners[:,2].min()))
    warmup=math.ceil(max(20.,3*max(2*math.pi/hull.omega))*hz)/hz
    if warmup>120:raise ValueError('Hull pre-roll exceeds bounded offline preparation budget')
    reserve=min(20.,max(1.,float(forcing['wind_u10_mps'])**2/G*.2+1.))
    transit_speed,speed_bounds,froude_limit=proxy_transit_speed(visual,hull.length) if proxy else (float(visual.get('transit_speed_override_mps',3.)),None,None)
    start,yaw,speed,radius=water.route(visual['length_m'],visual['beam_m'],navigation_draft,times[-1]+warmup,rng,occupied,motion_reserve=reserve,speed_mps=transit_speed,recorded_s=float(times[-1]))
    return dict(version=1,model_id=model_id,hz=hz,duration_s=float(times[-1]),forcing=dict(forcing),
        visual_dimensions_m=[visual['length_m'],visual['beam_m']],hull_state=dict(hull.__dict__),
        proxy=proxy,visual_corners=visual_corners,navigation_draft=navigation_draft,
        warmup=warmup,reserve=reserve,start=start,yaw=yaw,speed=speed,radius=radius,
        speed_bounds=speed_bounds,froude_limit=froude_limit)


def restore_planned_hull(context):
    """Restore a trusted internal spawn payload; not an external file loader."""
    hull=PressureHull.__new__(PressureHull);hull.__dict__.update(context['hull_state']);return hull


def vessel_states(scene,water,levels,times,visual,model_id,rng,occupied,hz,forcing,planned_context=None):
    started=time.monotonic()
    if planned_context is None:
        context=plan_vessel_context(water,times,visual,model_id,rng,occupied,hz,forcing)
    else:
        context=planned_context
        if (context.get('version')!=1 or context.get('model_id')!=model_id or context.get('hz')!=hz or
            context.get('duration_s')!=float(times[-1]) or context.get('forcing')!=forcing or
            context.get('visual_dimensions_m')!=[visual['length_m'],visual['beam_m']]):
            raise ValueError('Spectral worker context differs from its serial hull/route plan')
        # A worker owns fresh NavigableWater state. Rebuild the exact clearance
        # raster used by the parent route, never allocate a second route.
        water.for_hull(context['navigation_draft'],context['reserve'])
    hull=restore_planned_hull(context)
    proxy=context['proxy'];visual_corners=context['visual_corners'];navigation_draft=context['navigation_draft']
    warmup=context['warmup'];reserve=context['reserve'];start=context['start'];yaw=context['yaw'];speed=context['speed'];radius=context['radius']
    speed_bounds=context['speed_bounds'];froude_limit=context['froude_limit']
    cb=hull.mass/(RHO*hull.length*hull.beam*hull.draft)
    vessel=Vessel(hull.length,hull.beam,hull.draft,start,yaw,speed,block_coefficient=cb)
    params={k:forcing[k] for k in ('grid','wind_u10_mps','fetch_m','wind_from_deg','seed')}
    max_depth=min(100.,max(8.,hull.draft+reserve*2+5))
    q=np.zeros(3);velocity=np.zeros(3);states=[];history=[];responses=[];consumed=0.
    warmup_ticks=round(warmup*hz);total=warmup_ticks+len(times);step=1/hz
    with OceanFluid(**params,depths=depth_profile(max_depth,.075,1.35),field_hz=30,pressure_only=True) as fluid:
        for i in range(total):
            clock=(i-warmup_ticks)/hz
            if i:
                vessel.step(step,yaw,speed)
                east,north,heading,*_=vessel.state
                fluid.advance(clock-step)
                amplitude=min(1.,max(0.,(clock+warmup)/5))
                a,_=hull.acceleration(q,velocity,east-speed*math.cos(yaw)*step,north-speed*math.sin(yaw)*step,heading,fluid,amplitude)
                midpoint=q+.5*step*velocity;midvelocity=velocity+.5*step*a
                fluid.advance(clock-.5*step)
                amid,_=hull.acceleration(midpoint,midvelocity,east-speed*math.cos(yaw)*step*.5,north-speed*math.sin(yaw)*step*.5,heading,fluid,amplitude)
                q=q+step*midvelocity;velocity=velocity+step*amid
            east,north,heading,*_=vessel.state
            if not np.isfinite(q).all() or abs(q[0])>reserve or abs(q[1:]).max()>math.radians(35):
                raise ValueError('Ship exceeds incident-pressure scenario envelope; reduce sea state or select a larger hull')
            if i<warmup_ticks:continue
            j=i-warmup_ticks
            vertices,rotation,cg=hull.geometry(q,east,north,heading)
            root=cg-rotation.apply(hull.cg);root[2]+=levels[j]-scene['origin']['altitude_m']
            states.append([*root,*rotation.as_quat()]);responses.append(q.copy())
            fluid.advance(clock);a,load=hull.acceleration(q,velocity,east,north,heading,fluid)
            history.append([clock,*q,*velocity,*a,*load])
            if proxy:
                visual_world=rotation.apply(visual_corners)+cg-rotation.apply(hull.cg)
                consumed=max(consumed,float(-navigation_draft-visual_world[:,2].min()))
            else:consumed=max(consumed,float(-hull.draft-vertices[:,2].min()))
            if j%1200==0:print('SPECTRAL_SHIP_PROGRESS',model_id,round(clock,2),flush=True)
        fluid_metadata=fluid.parameters
    states=np.asarray(states);history=np.asarray(history)
    if consumed>reserve or not water.safe(states[:,:2],radius).all():raise ValueError('Spectral ship leaves its checked keel/shore reserve')
    metadata=dict(length_m=visual['length_m'],beam_m=visual['beam_m'],draft_m=hull.draft,speed_command_mps=speed,
        clearance_disc_radius_m=radius,model='Clarke83 planar + incident-pressure wetted-hull heave/roll/pitch',
        visual='selected_prepared_asset',seakeeping_mode='spectral_pressure',
        maximum_underkeel_reserve_consumed_m=consumed,vertical_motion_reserve_m=reserve,
        maximum_absolute_response=np.abs(responses).max(axis=0).tolist(),
        _spectral_history=history,_spectral_proof=dict(model='incident_pressure_hull_v1',ocean_forcing=forcing,
            **hull.metadata(),fluid_sampler=fluid_metadata,warmup_s=warmup,integration_hz=hz,
            integrator='explicit midpoint with separate half-step incident pressure',
            source_sha256={p:digest(ROOT/p) for p in SOURCES},
            audit=dict(passed=True,finite_samples=len(history),maximum_absolute_response=np.abs(responses).max(axis=0).tolist(),
                       maximum_abs_velocity=np.abs(history[:,4:7]).max(axis=0).tolist(),elapsed_s=time.monotonic()-started),
            limitations=['Scenario loading, added mass and damping are explicit priors, not measured ship identification.',
              'Incident deep-water pressure only: no diffraction, frequency-dependent radiation memory, slamming, flooding or breaking forces.',
              'Wave-induced surge/sway/yaw are constrained by the generic planar manoeuvring controller.',
              'Finite hull quadrature and spatial/depth/time interpolation approximate the represented GPU field; no shallow-water transformation.']))
    if proxy:
        transit=dict(speed_command_mps=speed,transit_speed_bounds_mps=speed_bounds,
            transit_froude_number=speed/math.sqrt(G*hull.length),transit_froude_limit_prior=froude_limit,
            propulsion_scope='Prescribed low-speed generic planar controller; no measured propulsion, sail/rowing, planing or submerged submarine calibration')
        metadata.update(geometry_match='parametric_scenario_proxy',
            hydrodynamic_dimensions_m=[hull.length,hull.beam,hull.draft],
            navigation_draft_m=navigation_draft,clearance_geometry_match='conservative_visual_mesh_boxes',
            motion_scope='Low-speed surface transit on an explicit parametric displacement proxy; no planing, diving or measured named-vessel response')
        metadata.update(transit);metadata['_spectral_proof'].update(transit)
    return states,metadata


def preserve(output,actors,forcing):
    """Write small, hashed proofs and full numerical force histories with clips."""
    output=Path(output)
    for actor in actors:
        if '_spectral_proof' not in actor:continue
        proof=actor.pop('_spectral_proof');history=actor.pop('_spectral_history')
        name=actor['id'];proof['actor_id']=name
        hull_path='hydrodynamic_hulls/'+proof['hull_sha256']+'.json'
        target=output/hull_path;target.parent.mkdir(exist_ok=True)
        source=ROOT/proof['hull_file']
        if digest(source)!=proof['hull_sha256']:raise ValueError('Hull changed during clip preparation')
        target.write_bytes(source.read_bytes());proof['hull_file']=hull_path
        folder=output/'spectral_response';folder.mkdir(exist_ok=True)
        history_path=folder/(name+'.bin');history_path.write_bytes(history.astype('<f8').tobytes())
        proof['force_history']=dict(file='spectral_response/'+name+'.bin',sha256=digest(history_path),rows=len(history),columns=13,
            fields=['time_s','heave_m','roll_rad','pitch_rad','heave_velocity_mps','roll_rate_rad_s','pitch_rate_rad_s',
              'heave_acceleration_mps2','roll_acceleration_rad_s2','pitch_acceleration_rad_s2','force_up_n','roll_moment_nm','pitch_moment_nm'])
        proof_path=folder/(name+'.json');proof_path.write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
        actor['spectral_response']=dict(model='incident_pressure_hull_v1',hull_file=hull_path,hull_sha256=proof['hull_sha256'],
            forcing_file='spectral_response/'+name+'.json',forcing_sha256=digest(proof_path))
