"""Original generic aerodynamic prior integrated by external JSBSim 6-DOF.

SI throughout the adapter; JSBSim property boundaries explicitly convert its
English-unit force/rate/position outputs. No bundled aircraft XML is reused.
The coefficients, propulsion and controller are uncalibrated generic priors.
"""
import math
import tempfile
import xml.etree.ElementTree as ET
import hashlib
from pathlib import Path
import numpy as np
import jsbsim
from flight_profiles import validate as validate_profile

ROOT=Path(__file__).resolve().parents[1]
G=9.80665;FT=.3048;LBF=4.4482216152605;LBFT=1.3558179483314
def clamp(x,lo,hi):return min(hi,max(lo,x))
def angle(x):return math.atan2(math.sin(x),math.cos(x))

def create_aircraft(*args, profile=None, **kwargs):
    """Dispatch explicit physics families without changing legacy aircraft."""
    if kwargs.get('wind') is not None and profile is not None and (profile.get('integration') in ('multirotor_powered_v1','rotorcraft_powered_v1') or profile.get('propulsion')=='unpowered_glider'):
        raise ValueError('Physical scenario wind currently supports powered fixed-wing JSBSim only; rotorcraft, multirotor and glider wind models remain unsupported')
    if profile is not None and profile.get('integration')=='multirotor_powered_v1':
        from multirotor_dynamics import Multirotor
        return Multirotor(*args, profile=profile, **kwargs)
    if profile is not None and profile.get('integration')=='rotorcraft_powered_v1':
        from rotorcraft_dynamics import Rotorcraft
        return Rotorcraft(*args, profile=profile, **kwargs)
    return Aircraft(*args, profile=profile, **kwargs)

class Aircraft:
    def __init__(self,latitude,longitude,altitude_m,heading_rad=0,speed_mps=None,dt=1/120,profile=None,wind=None,wind_coordinates=None,wind_start_time_s=0.):
        self.profile=validate_profile(profile) if profile is not None else None
        self.custom=self.profile is not None and self.profile['integration']!='legacy_generic_v1'
        self.glider=self.custom and self.profile.get('propulsion')=='unpowered_glider'
        self.mixed_propulsion=self.custom and self.profile.get('propulsion')=='mixed_power_thrust_prior'
        self.jet_throttle=self.profile['initial_jet_throttle'] if self.mixed_propulsion else 0.
        self.commanded_jet_throttle=self.jet_throttle
        self.energy_control=self.custom and self.profile.get('controller')=='coordinated_energy_v4'
        self.coordinated=self.custom and self.profile.get('controller') in ['coordinated_body_rates_v2','coordinated_body_rates_v3','coordinated_energy_v4','coordinated_glide_v1']
        self.smooth_bank=self.custom and self.profile.get('controller') in ['coordinated_body_rates_v3','coordinated_energy_v4','coordinated_glide_v1']
        self.bank_command=0.
        self.glide_angle=0.
        speed_mps=(self.profile['nominal_speed_mps'] if self.profile else 58) if speed_mps is None else speed_mps
        if self.profile and not self.profile['accepted_speed_range_mps'][0]<=speed_mps<=self.profile['accepted_speed_range_mps'][1]:raise ValueError('Aircraft speed outside profile envelope')
        self.wind=wind;self.wind_coordinates=wind_coordinates;self.wind_start_time_s=wind_start_time_s
        self.wind_initial_position=(latitude,longitude);self.wind_submission=None;self.commanded_crab=0.;self.commanded_heading=heading_rad
        if wind is not None:
            if self.glider:raise ValueError('Glider atmospheric wind support has not been validated')
            from flight_wind import FlightWind,crab_heading
            if not isinstance(wind,FlightWind) or not math.isfinite(wind_start_time_s):raise ValueError('Invalid physical wind field or absolute clock')
            initial=self._sample_wind(latitude,longitude,altitude_m,wind_start_time_s)
            self.commanded_heading,self.commanded_crab,_=crab_heading(heading_rad,speed_mps,initial['total_ned_mps'],wind.config.max_crab_deg)
        self._model_dir=None;model_root=ROOT/'data/dynamics';name='tt_generic'
        if self.custom:
            folder=ROOT/'Saved/FlightProfiles';folder.mkdir(parents=True,exist_ok=True)
            self._model_dir=tempfile.TemporaryDirectory(prefix='tt_profile_',dir=folder);model_root=Path(self._model_dir.name);name='tt_profile'
            tree=ET.parse(ROOT/'data/dynamics/aircraft/tt_generic/tt_generic.xml');document=tree.getroot();document.set('name',name)
            p=self.profile
            for tag,value in [('wingarea',p['wing_area_m2']),('wingspan',p['wing_span_m']),('chord',p['wing_area_m2']/p['wing_span_m'])]:document.find('metrics/'+tag).text=str(value)
            for tag,value in zip(['ixx','iyy','izz'],p['inertia_kg_m2']):document.find('mass_balance/'+tag).text=str(value)
            document.find('mass_balance/emptywt').text=str(p['mass_kg'])
            document.find('external_reactions/force').set('name','unpowered_zero_thrust' if self.glider else 'generic_jet_prior')
            destination=model_root/'aircraft'/name;destination.mkdir(parents=True);tree.write(destination/(name+'.xml'),encoding='utf-8',xml_declaration=True)
        self.fdm=jsbsim.FGFDMExec(str(model_root));f=self.fdm;f.set_debug_level(0)
        if not f.load_model(name):raise RuntimeError('JSBSim aircraft prior failed to load')
        self.model_xml=(model_root/'aircraft'/name/(name+'.xml')).read_bytes()
        self.model_xml_sha256=hashlib.sha256(self.model_xml).hexdigest()
        f.set_dt(dt);self.dt=dt;self.reference_altitude=altitude_m;self.speed=speed_mps;self.heading=heading_rad
        self.controls=np.zeros(4);self.controls[3]=0. if self.glider else .5
        self.altitude_integral=0.
        for key,value in {'ic/lat-geod-deg':latitude,'ic/long-gc-deg':longitude,'ic/h-sl-ft':altitude_m/FT,'ic/psi-true-rad':self.commanded_heading,'ic/vt-fps':speed_mps/FT,'ic/alpha-rad':.025,'ic/theta-rad':.025,'ic/gamma-rad':0}.items():f[key]=value
        if self.wind is not None:self._set_wind_initial_velocity(self.commanded_heading,0.)
        if not f.run_ic():raise RuntimeError('JSBSim initialization failed')
        if self.wind is not None:self._submit_wind(refresh=True)
        self.trim_alpha=.028;self.trim_throttle=.5
        if self.custom:
            qbar=f['aero/qbar-psf']*LBF/FT**2;p=self.profile
            required_cl=p['mass_kg']*G/(qbar*p['wing_area_m2'])
            if not 0<required_cl<1.4:raise ValueError('Profile cannot trim within the accepted lift envelope')
            lift_zero=p.get('zero_alpha_lift_coefficient',.25)
            if self.glider:
                for _ in range(4):
                    drag=qbar*p['wing_area_m2']*(p.get('zero_lift_drag_coefficient',.025)+p['induced_drag_k']*required_cl**2)
                    self.glide_angle=-math.asin(clamp(drag/(p['mass_kg']*G),0,.2))
                    required_cl=p['mass_kg']*G*math.cos(self.glide_angle)/(qbar*p['wing_area_m2'])
            alpha=(1.5*math.atanh(required_cl/1.5)-(lift_zero+.3*.02/1.1))/(p['lift_alpha_per_rad']-.3*.8/1.1)
            if abs(alpha)>.15:raise ValueError('Profile trim angle outside accepted envelope')
            f['ic/alpha-rad']=alpha;f['ic/theta-rad']=alpha+self.glide_angle
            if self.glider:f['ic/gamma-rad']=self.glide_angle
            if self.wind is not None:self._set_wind_initial_velocity(self.commanded_heading,self.glide_angle)
            if not f.run_ic():raise RuntimeError('JSBSim trimmed initialization failed')
            if self.wind is not None:self._submit_wind(refresh=True)
            self.controls[1]=(.02-.8*alpha)/1.1
            drag=qbar*p['wing_area_m2']*(p.get('zero_lift_drag_coefficient',.025)+p['induced_drag_k']*required_cl**2)
            self.trim_throttle=0. if self.glider else (drag-self.jet_throttle*self.available_jet_thrust(speed_mps,qbar))/self.available_thrust(speed_mps,qbar)
            if not self.glider and not 0<self.trim_throttle<.95:raise ValueError('Profile has insufficient trim thrust')
            self.controls[3]=self.trim_throttle;self.trim_alpha=alpha if self.glider else alpha+.003
        self.apply_forces()
    def _sample_wind(self,latitude,longitude,altitude,absolute_time):
        if self.wind_coordinates is not None:east,north,agl=self.wind_coordinates(latitude,longitude,altitude)
        else:
            lat0,lon0=self.wind_initial_position
            east=math.radians(longitude-lon0)*6378137*math.cos(math.radians(lat0));north=math.radians(latitude-lat0)*6378137;agl=altitude
        sample=self.wind.sample(absolute_time,east,north,altitude,agl)
        for key in ('mean','gust','total'):
            enu=sample[key+'_enu_mps'];sample[key+'_ned_mps']=np.array([enu[1],enu[0],-enu[2]])
        sample.update(absolute_time_s=absolute_time,east_m=east,north_m=north,altitude_asl_m=altitude,agl_m=agl)
        return sample
    def _set_wind_initial_velocity(self,yaw,gamma):
        # Installed1.3.2 ic/vw-{north,east,down}-fps are read-only. Initialize
        # the ground vector from air + wind, then refresh winds/aux at dt0.
        f=self.fdm;sample=self._sample_wind(f['ic/lat-geod-deg'],f['ic/long-gc-deg'],f['ic/h-sl-ft']*FT,self.wind_start_time_s)
        air=self.speed*np.array([math.cos(gamma)*math.cos(yaw),math.cos(gamma)*math.sin(yaw),-math.sin(gamma)])
        for axis,value in zip(('n','e','d'),air+sample['total_ned_mps']):f['ic/v'+axis+'-fps']=value/FT
    def _submit_wind(self,refresh=False):
        f=self.fdm
        sample=self._sample_wind(f['position/lat-geod-deg'],f['position/long-gc-deg'],f['position/h-sl-ft']*FT,self.wind_start_time_s+f.get_sim_time())
        f['atmosphere/turb-type']=0
        for axis,value in zip(('north','east','down'),sample['total_ned_mps']):
            f['atmosphere/wind-'+axis+'-fps']=value/FT
            f['atmosphere/gust-'+axis+'-fps']=0.
        if refresh:
            before=f.get_sim_time();f.suspend_integration()
            try:
                if not f.run():raise RuntimeError('JSBSim zero-time wind refresh failed')
            finally:f.resume_integration()
            if f.get_sim_time()!=before:raise RuntimeError('Wind refresh advanced the physical clock')
        actual=np.array([f['atmosphere/total-wind-'+axis+'-fps'] for axis in ('north','east','down')])*FT
        if not np.allclose(actual,sample['total_ned_mps'],rtol=0,atol=2e-12):raise ValueError('JSBSim total wind does not equal submitted scenario vector')
        self.wind_submission=sample
    def available_thrust(self,speed,qbar):
        if not self.custom:return 180000*.8/max(30,speed)
        p=self.profile
        if self.glider:return 0.
        if p['propulsion'] in ('power_prior','mixed_power_thrust_prior'):return p['power_w']*p['propulsive_efficiency']/max(30,speed)
        density=2*qbar/max(25,speed*speed)
        return p['maximum_thrust_n']*min(1.,max(.08,density/1.225)**p['density_lapse_exponent'])
    def available_jet_thrust(self,speed,qbar):
        if not self.mixed_propulsion:return 0.
        density=2*qbar/max(25,speed*speed)
        return self.profile['maximum_thrust_n']*min(1.,max(.08,density/1.225)**self.profile['density_lapse_exponent'])
    def close(self):
        self.fdm=None
        if self._model_dir:self._model_dir.cleanup();self._model_dir=None
    def apply_forces(self):
        f=self.fdm;v=max(5,f['velocities/vtrue-fps']*FT);qbar=f['aero/qbar-psf']*LBF/FT**2
        alpha=f['aero/alpha-rad'];beta=f['aero/beta-rad'];p=f['velocities/p-rad_sec'];q=f['velocities/q-rad_sec'];r=f['velocities/r-rad_sec']
        aileron,elevator,rudder,throttle=self.controls
        S=self.profile['wing_area_m2'] if self.custom else 16.;b=self.profile['wing_span_m'] if self.custom else 11.;c=S/b
        lift_alpha=self.profile['lift_alpha_per_rad'] if self.custom else 5.
        induced_drag=self.profile['induced_drag_k'] if self.custom else .045
        # Smooth saturation only supplies a bounded generic post-stall prior;
        # accepted trajectories stay well inside the linear alpha envelope.
        lift_zero=self.profile.get('zero_alpha_lift_coefficient',.25) if self.custom else .25
        cl=1.5*math.tanh((lift_zero+lift_alpha*alpha+.3*elevator)/1.5)
        cd0=self.profile.get('zero_lift_drag_coefficient',.025) if self.custom else .025
        cd=cd0+induced_drag*cl*cl+.4*max(0,abs(alpha)-.2)**2
        cy=-.5*beta+.17*rudder
        cr=-.08*beta-.5*p*b/(2*v)+.15*aileron
        cm=.02-.8*alpha-10*q*c/(2*v)-1.1*elevator
        cn=.15*beta-.18*r*b/(2*v)-.10*rudder
        values={'drag-lbs':qbar*S*cd/LBF,'lift-lbs':qbar*S*cl/LBF,'side-lbs':qbar*S*cy/LBF,
                'roll-lbft':qbar*S*b*cr/LBFT,'pitch-lbft':qbar*S*c*cm/LBFT,'yaw-lbft':qbar*S*b*cn/LBFT,
                'thrust-lbs':throttle*180000*.8/max(30,v)/LBF if not self.custom else throttle*self.available_thrust(v,qbar)/LBF}
        if self.mixed_propulsion:
            propeller=throttle*self.available_thrust(v,qbar);jet_available=self.available_jet_thrust(v,qbar);jet=self.jet_throttle*jet_available
            values['thrust-lbs']=(propeller+jet)/LBF
            self.submitted_propulsion=dict(force_sample_time_s=f.get_sim_time(),propeller_thrust_n=propeller,jet_thrust_n=jet,total_thrust_n=propeller+jet,
                propeller_shaft_power_w=throttle*self.profile['power_w'],jet_available_thrust_n=jet_available,
                jet_throttle=self.jet_throttle,commanded_jet_throttle=self.commanded_jet_throttle)
        for name,value in values.items():f['truth/'+name]=value
    def step(self,heading_rad=None,altitude_m=None,speed_mps=None,jet_throttle=None):
        f=self.fdm;dt=self.dt
        if jet_throttle is not None and (not self.mixed_propulsion or type(jet_throttle) not in (int,float) or not math.isfinite(jet_throttle) or not 0<=jet_throttle<=1):
            raise ValueError('Independent jet throttle requires a mixed profile and a finite command in[0,1]')
        if any(value is not None and not math.isfinite(value) for value in (heading_rad,altitude_m,speed_mps)):raise ValueError('Flight commands must be finite')
        if self.glider and altitude_m is not None:raise ValueError('Unpowered glide accepts heading and airspeed, not altitude-hold commands')
        if speed_mps is not None and self.profile and not self.profile['accepted_speed_range_mps'][0]<=speed_mps<=self.profile['accepted_speed_range_mps'][1]:raise ValueError('Aircraft speed command outside profile envelope')
        if heading_rad is not None:self.heading=heading_rad
        if altitude_m is not None:self.reference_altitude=altitude_m
        if speed_mps is not None:self.speed=speed_mps
        if self.wind is not None:self._submit_wind(refresh=True)
        if self.mixed_propulsion:
            if jet_throttle is not None:self.commanded_jet_throttle=jet_throttle
            rate=self.profile['jet_throttle_slew_per_s']*dt
            self.jet_throttle+=clamp(self.commanded_jet_throttle-self.jet_throttle,-rate,rate)
        v=f['velocities/vtrue-fps']*FT;phi=f['attitude/phi-rad'];theta=f['attitude/theta-rad'];yaw=f['attitude/psi-rad']
        p=f['velocities/p-rad_sec'];q=f['velocities/q-rad_sec'];r=f['velocities/r-rad_sec'];alpha=f['aero/alpha-rad'];beta=f['aero/beta-rad']
        climb=-f['velocities/v-down-fps']*FT;altitude=f['position/h-sl-ft']*FT
        target_heading=self.heading
        if self.wind is not None:
            from flight_wind import crab_heading
            target_heading,self.commanded_crab,_=crab_heading(self.heading,max(v,1),self.wind_submission['total_ned_mps'],self.wind.config.max_crab_deg)
            self.commanded_heading=target_heading
        bank=clamp(angle(target_heading-yaw)*1.3,-math.radians(30),math.radians(30))
        if self.smooth_bank:
            # Shape abrupt heading requests into a finite roll-attitude demand.
            # Keep this versioned so existing replay priors remain repeatable.
            self.bank_command+=clamp(bank-self.bank_command,-math.radians(10)*dt,math.radians(10)*dt)
            bank=self.bank_command
        climb_limit=self.profile.get('maximum_climb_mps',3.) if self.custom else 3.
        descent_limit=self.profile.get('maximum_descent_mps',3.) if self.custom else 3.
        desired_climb=clamp((self.reference_altitude-altitude)*.08,-descent_limit,climb_limit)
        if self.coordinated and not self.glider:
            error=self.reference_altitude-altitude
            demanded=.08*error+.0016*self.altitude_integral
            # Bounded integral removes steady trim bias without winding up
            # while the climb-rate command is saturated during a large step.
            if -descent_limit<demanded<climb_limit or error*demanded<0:
                self.altitude_integral=clamp(self.altitude_integral+error*dt,-468.75,468.75)
            desired_climb=clamp(.08*error+.0016*self.altitude_integral,-descent_limit,climb_limit)
        desired_pitch=clamp(self.trim_alpha+(desired_climb-climb)*.055,-.15,.20)
        qbar=f['aero/qbar-psf']*LBF/FT**2
        if self.custom:
            profile=self.profile
            required_cl=profile['mass_kg']*G/(max(1,qbar)*profile['wing_area_m2']*max(.5,math.cos(phi)))
            required_cl=clamp(required_cl,.01,1.35)
            alpha_trim=(1.5*math.atanh(required_cl/1.5)-(profile.get('zero_alpha_lift_coefficient',.25)+.3*.02/1.1))/(profile['lift_alpha_per_rad']-.3*.8/1.1)
            if self.glider:
                # Drag consumes potential/kinetic energy; there is no thrust.
                # Airspeed changes pitch the flight path, allowing a temporary
                # zoom while braking but never sustained powered level flight.
                drag=qbar*profile['wing_area_m2']*(profile.get('zero_lift_drag_coefficient',.025)+profile['induced_drag_k']*required_cl**2)
                equilibrium=-math.asin(clamp(drag/(profile['mass_kg']*G),0,.2))
                self.glide_angle=clamp(equilibrium+.015*(v-self.speed),-.15,.06)
                desired_climb=v*math.sin(self.glide_angle)
            # Command flight-path angle in radians using speed, rather than
            # reusing a light-aircraft climb-to-pitch gain at twice its speed.
            air_climb=desired_climb+(self.wind_submission['total_ned_mps'][2] if self.wind is not None else 0.)
            desired_pitch=clamp(alpha_trim+math.atan2(air_climb,max(v,25))+.35*(desired_climb-climb)/max(v,25),-.15,.20)
        trim_elevator=(.02-.8*alpha)/1.1
        commands=np.array([clamp((bank-phi)*1.8-p*.45,-.5,.5),clamp(trim_elevator-(desired_pitch-theta)*1.2+q*.35,-.35,.35),clamp(beta*1.2+(r-G*math.tan(phi)/max(v,25))*.3,-.3,.3),clamp(self.trim_throttle+(self.speed-v)*.045,0,1)])
        if self.coordinated:
            # In a banked turn body p/q/r differ from Euler heading rate.
            # Transform a level-turn yaw rate into the body axes before rate
            # feedback; otherwise the controller damps legitimate pitch/yaw.
            yaw_rate=G*math.tan(phi)/max(v,25)
            p_turn=-yaw_rate*math.sin(theta)
            q_turn=yaw_rate*math.sin(phi)*math.cos(theta)
            r_turn=yaw_rate*math.cos(phi)*math.cos(theta)
            # Exact wind-to-body vertical projection, including sideslip and
            # bank. theta = alpha + gamma only holds for zero bank/beta.
            air_climb=desired_climb+(self.wind_submission['total_ned_mps'][2] if self.wind is not None else 0.)
            gamma=math.atan2(air_climb,max(v,25))+.35*(desired_climb-climb)/max(v,25)
            if self.glider:gamma=self.glide_angle
            axial=math.cos(alpha_trim)*math.cos(beta)
            down=math.sin(phi)*math.sin(beta)+math.cos(phi)*math.sin(alpha_trim)*math.cos(beta)
            desired_pitch=clamp(math.atan2(down,axial)+math.asin(clamp(math.sin(gamma)/math.hypot(axial,down),-.99,.99)),-.15,.20)
            span=profile['wing_span_m'];chord=profile['wing_area_m2']/span
            elevator_trim=(.02-.8*alpha-10*q_turn*chord/(2*max(v,25)))/1.1
            aileron_trim=(.08*beta+.5*p_turn*span/(2*max(v,25)))/.15
            rudder_trim=-1.8*r_turn*span/(2*max(v,25))
            commands[0]=clamp(aileron_trim+(bank-phi)*1.8-(p-p_turn)*.45,-.5,.5)
            commands[1]=clamp(elevator_trim-(desired_pitch-theta)*1.2+(q-q_turn)*.35,-.35,.35)
            commands[2]=clamp(rudder_trim-1.2*beta+(r-r_turn)*.3,-.3,.3)
        if self.energy_control:
            # Recompute drag at the current density, speed and lift demand.
            # Add m*g*vertical_speed / airspeed to the force demand: climbing
            # consumes potential-energy power; descending releases it. This
            # version is explicit so previous replay profiles remain unchanged.
            drag=qbar*profile['wing_area_m2']*(profile.get('zero_lift_drag_coefficient',.025)+profile['induced_drag_k']*required_cl**2)
            climb_force=profile['mass_kg']*G*(desired_climb+(self.wind_submission['total_ned_mps'][2] if self.wind is not None else 0.))/max(v,25)
            jet_force=self.jet_throttle*self.available_jet_thrust(v,qbar) if self.mixed_propulsion else 0.
            commands[3]=clamp((drag+climb_force-jet_force)/self.available_thrust(v,qbar)+(self.speed-v)*.045,0,1)
        if self.glider:commands[3]=0.
        # Finite actuator slew: no instantaneous surface steps or throttle jumps.
        rates=np.array([.8,.6,.6,.25]);self.controls+=np.clip(commands-self.controls,-rates*dt,rates*dt)
        self.apply_forces()
        if not f.run():raise RuntimeError('JSBSim step failed')
        return self.state()
    def state(self):
        f=self.fdm
        state={'time_s':f.get_sim_time(),'latitude':f['position/lat-geod-deg'],'longitude':f['position/long-gc-deg'],'altitude_m':f['position/h-sl-ft']*FT,
                'velocity_ned_mps':np.array([f['velocities/v-north-fps'],f['velocities/v-east-fps'],f['velocities/v-down-fps']])*FT,
                'rpy_rad':np.array([f['attitude/phi-rad'],f['attitude/theta-rad'],f['attitude/psi-rad']]),
                'rates_body_rad_s':np.array([f['velocities/p-rad_sec'],f['velocities/q-rad_sec'],f['velocities/r-rad_sec']]),
                'airspeed_mps':f['velocities/vtrue-fps']*FT,'alpha_rad':f['aero/alpha-rad'],'beta_rad':f['aero/beta-rad'],
                'load_factor':f['accelerations/Nz'],'controls':self.controls.copy(),'bank_command_rad':self.bank_command}
        if self.glider:
            state.update(thrust_n=f['truth/thrust-lbs']*LBF,propulsion_power_w=0.,commanded_glide_angle_rad=self.glide_angle,
                specific_mechanical_energy_j_per_kg=G*state['altitude_m']+.5*state['airspeed_mps']**2,
                aerodynamic_drag_n=f['truth/drag-lbs']*LBF,aerodynamic_lift_n=f['truth/lift-lbs']*LBF)
        if self.mixed_propulsion:state['submitted_propulsion']=self.submitted_propulsion.copy()
        if self.wind is not None:
            submitted=self.wind_submission;actual=np.array([f['atmosphere/total-wind-'+axis+'-fps'] for axis in ('north','east','down')])*FT
            ground=state['velocity_ned_mps'];closure=abs(float(np.linalg.norm(ground-actual))-state['airspeed_mps'])
            state['wind']=dict(submitted,actual_total_ned_mps=actual,groundspeed_mps=float(np.linalg.norm(ground)),
                desired_ground_track_rad=self.heading,commanded_heading_rad=self.commanded_heading,commanded_crab_rad=self.commanded_crab,
                air_ground_closure_error_mps=closure)
        return state

if __name__=='__main__':
    aircraft=Aircraft(47.5792,-122.4093,500)
    states=[aircraft.step(heading_rad=math.radians(35) if i>1200 else 0) for i in range(7200)]
    print({key:[float(np.min([s[key] for s in states])),float(np.max([s[key] for s in states]))] for key in ['altitude_m','airspeed_mps','alpha_rad','beta_rad','load_factor']})
    print('final_rpy_deg',np.rad2deg(states[-1]['rpy_rad']))
