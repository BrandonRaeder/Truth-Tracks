"""Original deterministic scenario wind, SI/ENU and absolute UTC seconds.

The mean is an explicitly uncalibrated neutral log profile, held constant above
200m. Gusts are finite-band, divergence-free frozen Fourier modes with a von
Karman-shaped radial spectrum. This is not a measured weather forecast, Dryden
implementation, terrain wake model or resolved rotor/spanwise gust loading.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np

VERSION='truthtracks_flight_wind_v1'
LIMITATIONS=['Neutral scenario mean only; no stability, directional shear or forecast calibration.',
    'Log profile capped at200m AGL and held constant above; roughness sublayer not resolved.',
    'Homogeneous frozen finite-band gusts; no terrain shelter, wakes, thermals, convection, icing or precipitation aerodynamics.',
    'One freestream vector per aircraft; no spanwise gust gradients or rotorcraft wind support.']


@dataclass(frozen=True)
class WindConfig:
    u10_mps: float=0.
    from_deg: float=270.
    roughness_m: float=.0002
    turbulence_rms_mps: float=2.
    seed: int=42
    warmup_s: float=20.
    max_crab_deg: float=50.
    profile_top_m: float=200.
    integral_scale_m: float=100.
    shortest_wavelength_m: float=20.
    longest_wavelength_m: float=600.

    def __post_init__(self):
        for name,low,high in [('u10_mps',0,60),('from_deg',0,360),('roughness_m',1e-5,1),
                ('turbulence_rms_mps',0,10),('warmup_s',5,120),('max_crab_deg',5,60)]:
            value=getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or not low<=value<=high:
                raise ValueError(f'Aircraft wind {name} must be finite in[{low},{high}]')
        if type(self.seed) is not int or not -2147483648<=self.seed<=2147483647:raise ValueError('Aircraft wind seed must be signed32-bit integer')
        # Versioned spectrum/ABL choices cannot silently change via manifests.
        if (self.profile_top_m,self.integral_scale_m,self.shortest_wavelength_m,self.longest_wavelength_m)!=(200.,100.,20.,600.):
            raise ValueError('Unsupported aircraft wind profile/spectrum version')


def config(value):
    if value is None or isinstance(value,WindConfig):return value
    if not isinstance(value,dict):raise ValueError('Aircraft wind must be a typed settings object')
    return WindConfig(**value)


def _uniform(seed,index,component):
    raw=hashlib.sha256(f'{VERSION}/{seed}/{index}/{component}'.encode('ascii')).digest()
    return (int.from_bytes(raw[:8],'little')>>11)*2.**-53


class FlightWind:
    def __init__(self,settings):
        self.config=config(settings)
        if self.config is None:raise ValueError('Enabled aircraft wind requires settings')
        c=self.config;theta=math.radians(c.from_deg)
        self.toward_enu=np.array([-math.sin(theta),-math.cos(theta),0.])
        edges=np.geomspace(2*math.pi/c.longest_wavelength_m,2*math.pi/c.shortest_wavelength_m,17)
        vectors=[];amplitudes=[];phases=[];weights=[]
        for radial in range(16):
            k=math.sqrt(edges[radial]*edges[radial+1]);dk=edges[radial+1]-edges[radial]
            spectral=k**4/(1+(k*c.integral_scale_m)**2)**(17/6)*dk
            for direction in range(4):
                index=4*radial+direction
                z=2*_uniform(c.seed,index,0)-1;az=2*math.pi*_uniform(c.seed,index,1)
                khat=np.array([math.sqrt(1-z*z)*math.cos(az),math.sqrt(1-z*z)*math.sin(az),z])
                reference=np.array([0.,0.,1.]) if abs(z)<.9 else np.array([1.,0.,0.])
                first=np.cross(khat,reference);first/=np.linalg.norm(first);second=np.cross(khat,first)
                polarization=2*math.pi*_uniform(c.seed,index,2)
                vectors.append(k*khat);amplitudes.append(first*math.cos(polarization)+second*math.sin(polarization))
                phases.append(2*math.pi*_uniform(c.seed,index,3));weights.append(spectral)
        weights=np.asarray(weights);self.k=np.asarray(vectors)
        self.amplitude=np.asarray(amplitudes)*np.sqrt(2*weights/weights.sum())[:,None]*c.turbulence_rms_mps
        self.phase=np.asarray(phases);self.omega=self.k@(self.toward_enu*c.u10_mps)
        self.mode_sha256=hashlib.sha256(np.column_stack((self.k,self.amplitude,self.phase,self.omega)).astype('<f8').tobytes()).hexdigest()

    def mean_speed(self,agl_m):
        c=self.config;z=min(c.profile_top_m,max(0.,float(agl_m)))
        return c.u10_mps*math.log1p(z/c.roughness_m)/math.log1p(10/c.roughness_m)

    def sample(self,absolute_time_s,east_m,north_m,altitude_asl_m,agl_m):
        values=np.asarray([absolute_time_s,east_m,north_m,altitude_asl_m,agl_m],float)
        if not np.isfinite(values).all():raise ValueError('Aircraft wind coordinates and clock must be finite')
        # Absolute epoch phases give equal vectors to every aircraft at equal
        # time/world position; no simulation-step RNG or private gust clocks.
        phase=np.remainder(self.k@values[1:4]-self.omega*absolute_time_s+self.phase,2*math.pi)
        gust=np.cos(phase)@self.amplitude
        mean=self.toward_enu*self.mean_speed(agl_m)
        return dict(mean_enu_mps=mean,gust_enu_mps=gust,total_enu_mps=mean+gust)

    def manifest(self):
        return dict(kind=VERSION,parameters=asdict(self.config),mode_count=len(self.k),mode_sha256=self.mode_sha256,
            spectrum='finite-band radial k^4/(1+(kL)^2)^(17/6), log-bin quadrature, transverse random polarizations',
            rms_definition='Expected spatial/phase ensemble root-mean-square vector magnitude; not per-component RMS or a hard gust cap',
            clock='Absolute UTC Unix seconds, including negative replay warmup relative time',
            coordinate_frame='World local ENU metres; vertical coordinate ASL approximation; mean profile uses explicit scene-surface AGL',
            from_direction='Meteorological FROM, clockwise degrees from true north; vectors point toward',
            advection='Frozen modes advected at reference10m mean vector',limitations=LIMITATIONS)


def crab_heading(track_rad,airspeed_mps,wind_ned_mps,max_crab_deg):
    """Wind triangle for a desired ground track, never silently clip wind."""
    forward=np.array([math.cos(track_rad),math.sin(track_rad)]);right=np.array([-forward[1],forward[0]])
    wind=np.asarray(wind_ned_mps)[:2];cross=float(wind@right)
    if airspeed_mps<=0 or abs(cross)>airspeed_mps*math.sin(math.radians(max_crab_deg)):
        raise ValueError('Crosswind exceeds configured aircraft crab envelope')
    crab=math.asin(-cross/airspeed_mps)
    ground_along=airspeed_mps*math.cos(crab)+float(wind@forward)
    if ground_along<=5:raise ValueError('Headwind leaves insufficient positive along-track groundspeed')
    return track_rad+crab,crab,ground_along


HISTORY_COLUMNS=['replay_time_s','state_absolute_time_s','wind_sample_absolute_time_s','wind_sample_east_m','wind_sample_north_m','wind_sample_altitude_asl_m','wind_sample_agl_m',
    'submitted_wind_n_mps','submitted_wind_e_mps','submitted_wind_d_mps',
    'actual_total_wind_n_mps','actual_total_wind_e_mps','actual_total_wind_d_mps',
    'mean_wind_n_mps','mean_wind_e_mps','mean_wind_d_mps','gust_n_mps','gust_e_mps','gust_d_mps',
    'ground_vn_mps','ground_ve_mps','ground_vd_mps','airspeed_mps','groundspeed_mps',
    'desired_ground_track_rad','commanded_heading_rad','commanded_crab_rad','air_ground_closure_error_mps']


def history_row(replay_time_s,state_absolute_time_s,state):
    w=state['wind']
    return [replay_time_s,state_absolute_time_s,w['absolute_time_s'],w['east_m'],w['north_m'],w['altitude_asl_m'],w['agl_m'],
        *w['total_ned_mps'],*w['actual_total_ned_mps'],*w['mean_ned_mps'],*w['gust_ned_mps'],*state['velocity_ned_mps'],
        state['airspeed_mps'],w['groundspeed_mps'],w['desired_ground_track_rad'],w['commanded_heading_rad'],w['commanded_crab_rad'],w['air_ground_closure_error_mps']]


def preserve_aircraft_wind(output,actors):
    """Shared writer for direct preparation and immutable ship-cache composition."""
    for actor in actors:
        if '_wind_history' not in actor:continue
        data=np.asarray(actor.pop('_wind_history'),dtype='<f8')
        if data.ndim!=2 or data.shape[1]!=len(HISTORY_COLUMNS) or not np.isfinite(data).all() or len(data)>1000000:
            raise ValueError('Invalid bounded aircraft wind history')
        relative='flight_wind/'+actor['id']+'.bin';destination=Path(output)/relative;destination.parent.mkdir(exist_ok=True)
        payload=struct.pack('<4sII',b'TFW1',len(data),data.shape[1])+data.tobytes()
        destination.write_bytes(payload)
        actor['wind_environment']['history']=dict(file=relative,sha256=hashlib.sha256(payload).hexdigest(),format='TFW1 uint32 rows/columns then little-endian float64 row-major',
            columns=HISTORY_COLUMNS,samples=len(data),sample_hz=120,clock='State timestamp and separately recorded beginning-of-step field sample timestamp; input held during each1/120s physical integration interval')
