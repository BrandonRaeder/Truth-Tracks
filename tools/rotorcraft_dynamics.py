"""Original, uncalibrated powered rotorcraft prior; JSBSim integrates six DOF.

Body axes are forward/right/down. Forces are in SI until the XML boundary.
An actuator-disk power model bounds collective; attitude moments approximate
cyclic/anti-torque response. No blade-element flapping, autorotation, vortex
ring state, ground contact, or manufacturer handling-quality claim is made.
"""
import copy
import hashlib
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import jsbsim
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
G = 9.80665
FT = .3048
LBF = 4.4482216152605
LBFT = 1.3558179483314


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def validate(profile):
    if not isinstance(profile, dict) or profile.get('integration') != 'rotorcraft_powered_v1':
        raise ValueError('Expected explicit rotorcraft profile')
    limits = dict(mass_kg=(20, 100000), rotor_radius_m=(.3, 25), main_rpm=(50, 4000),
                  maximum_continuous_power_w=(1000, 3e7), induced_power_factor=(1, 2),
                  profile_power_w=(0, 1e7), transmission_efficiency=(.5, 1),
                  density_lapse_exponent=(0, 2), maximum_thrust_weight_ratio=(1.05, 3),
                  tail_arm_m=(0, 30), reaction_torque_sign=(-1, 1),
                  maximum_speed_mps=(1, 100), maximum_climb_mps=(.1, 10),
                  maximum_descent_mps=(.1, 1.5), maximum_tilt_deg=(5, 35),
                  collective_slew_per_s=(.01, 2), attitude_slew_deg_s=(1, 30))
    for name, (lo, hi) in limits.items():
        v = profile.get(name)
        if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError('Invalid rotorcraft parameter '+name)
    for name in ('inertia_kg_m2', 'drag_area_body_m2'):
        v = profile.get(name)
        if not isinstance(v, list) or len(v) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in v):
            raise ValueError('Invalid rotorcraft vector '+name)
    inertia = profile['inertia_kg_m2']
    if any(i > sum(inertia)-i for i in inertia):
        raise ValueError('Invalid principal inertias')
    if profile['reaction_torque_sign'] not in (-1, 0, 1):
        raise ValueError('Rotor torque sign must be -1, 0 or 1')
    if (profile['tail_arm_m'] == 0) != (profile['reaction_torque_sign'] == 0):
        raise ValueError('Single rotor requires tail arm; balanced coaxial prior has zero net torque')
    tilt=profile.get('shaft_forward_tilt_deg',0.)
    if type(tilt) not in (int,float) or not math.isfinite(tilt) or not -10<=tilt<=10:
        raise ValueError('Invalid shaft forward tilt')
    if profile['tail_arm_m']==0:
        split=profile.get('maximum_coaxial_thrust_split')
        if type(split) not in (int,float) or not math.isfinite(split) or not 0<split<=.3:
            raise ValueError('Coaxial prior requires bounded differential collective')
    if profile['profile_power_w'] >= profile['maximum_continuous_power_w']*profile['transmission_efficiency']:
        raise ValueError('Rotor profile power consumes all available shaft power')
    return copy.deepcopy(profile)


def induced_velocity(thrust, density, area, horizontal_speed, axial_speed):
    """Normal working-state momentum solution, including powered shallow descent.

    T = 2 rho A vi sqrt(Vh^2 + (Va+vi)^2). For descent use the normal
    high-inflow branch vi > -Va; vortex-ring/windmill branches are excluded.
    """
    if thrust < 0 or density <= 0 or area <= 0 or horizontal_speed < 0 or not all(
            math.isfinite(v) for v in (thrust, density, area, horizontal_speed, axial_speed)):
        raise ValueError('Invalid disk operating state')
    if thrust == 0:
        return 0.
    target = thrust/(2*density*area)
    # With sufficient edgewise flow the residual is monotonic from vi=0;
    # restricting vi>-Va there would incorrectly overestimate inflow in a
    # translating descent. Low-speed descent uses the normal high-inflow root.
    lo = 0. if horizontal_speed >= abs(axial_speed)/math.sqrt(8) else max(0., -axial_speed)
    hi = lo+math.sqrt(target)+1.
    for _ in range(32):
        mid = (lo+hi)/2
        if mid*math.hypot(horizontal_speed, axial_speed+mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def rotor_power(profile, thrust, density, horizontal_speed=0., axial_speed=0.):
    if profile['tail_arm_m']==0:
        return sum(coaxial_rotor_powers(profile,thrust,0.,density,horizontal_speed,axial_speed))
    area = math.pi*profile['rotor_radius_m']**2
    vi = induced_velocity(thrust, density, area, horizontal_speed, axial_speed)
    # Positive axial speed means climb through the disk. Conservatively disallow
    # recovery of potential energy as shaft power during powered descent.
    return (profile['induced_power_factor']*thrust*vi + thrust*max(0., axial_speed)
            + profile['profile_power_w']*density/1.225)


def coaxial_rotor_powers(profile, thrust, split, density, horizontal_speed=0., axial_speed=0.):
    """Separate disk powers with a constant overlap/interference prior.

    sqrt(2) makes balanced hover agree with the full-area equivalent disk.
    Unequal collective incurs additional induced power. Wake coupling, swirl,
    flapping and rotor spacing dependence remain uncalibrated.
    Positive split loads the lower CCW rotor, producing positive body yaw.
    """
    area=math.pi*profile['rotor_radius_m']**2
    powers=[]
    for fraction in ((1-split)/2,(1+split)/2):
        t=thrust*fraction
        vi=induced_velocity(t,density,area,horizontal_speed,axial_speed)
        powers.append(profile['induced_power_factor']*math.sqrt(2)*t*vi+
                      t*max(0.,axial_speed)+profile['profile_power_w']*density/1.225/2)
    return tuple(powers)


def coaxial_operating_point(profile, thrust, density, available, yaw_moment,
                            horizontal_speed=0., axial_speed=0.):
    """Solve differential collective subject to each rotor's shaft-power share."""
    omega=profile['main_rpm']*2*math.pi/60
    sign=1 if yaw_moment>=0 else -1
    lo=0.;hi=profile['maximum_coaxial_thrust_split']
    for _ in range(24):
        split=(lo+hi)/2
        powers=coaxial_rotor_powers(profile,thrust,split,density,horizontal_speed,axial_speed)
        moment=(powers[1]-powers[0])/omega
        if moment<=abs(yaw_moment) and max(powers)<=available/2:
            lo=split
        else:hi=split
    split=sign*lo
    powers=coaxial_rotor_powers(profile,thrust,split,density,horizontal_speed,axial_speed)
    return dict(split=split,upper_power_w=powers[0],lower_power_w=powers[1],
                power_w=sum(powers),yaw_moment_nm=(powers[1]-powers[0])/omega)


def power_limited_thrust(profile, density, horizontal_speed=0., axial_speed=0.):
    available = (profile['maximum_continuous_power_w']*profile['transmission_efficiency']
                 *min(1., density/1.225)**profile['density_lapse_exponent'])
    lo = 0.
    hi = profile['mass_kg']*G*profile['maximum_thrust_weight_ratio']
    for _ in range(24):
        mid = (lo+hi)/2
        if rotor_power(profile, mid, density, horizontal_speed, axial_speed) <= available:
            lo = mid
        else:
            hi = mid
    return lo, available


def hover_thrust_capacity(profile, density):
    """Balanced hover momentum solution, without credit for forward-flight lift."""
    available=(profile['maximum_continuous_power_w']*profile['transmission_efficiency']
               *min(1.,density/1.225)**profile['density_lapse_exponent'])
    induced=max(0.,available-profile['profile_power_w']*density/1.225)
    area=math.pi*profile['rotor_radius_m']**2
    thrust=(induced*math.sqrt(2*density*area)/profile['induced_power_factor'])**(2/3)
    return min(thrust,profile['mass_kg']*G*profile['maximum_thrust_weight_ratio'])


class Rotorcraft:
    def __init__(self, latitude, longitude, altitude_m, heading_rad=0., speed_mps=0.,
                 dt=1/120, profile=None):
        self.profile = p = validate(profile)
        if not all(math.isfinite(x) for x in (latitude, longitude, altitude_m, heading_rad, speed_mps, dt)) or not -90 < latitude < 90 or not -180 <= longitude <= 180 or not 0 < dt <= 1/60 or not 0 <= speed_mps <= p['maximum_speed_mps']:
            raise ValueError('Invalid rotorcraft initial state')
        self.dt = dt
        self.heading = heading_rad
        self.altitude = altitude_m
        self.speed = speed_mps
        self.attitude_command = np.zeros(2)
        self.altitude_integral = 0.
        self.shaft_tilt=math.radians(p.get('shaft_forward_tilt_deg',0.))
        self.thrust_axis=np.array([math.sin(self.shaft_tilt),0.,-math.cos(self.shaft_tilt)])
        self.controls = np.array([0., self.shaft_tilt, 0., 1.])  # roll/pitch rad, yaw moment Nm, weight-normalized collective
        folder = ROOT/'Saved/FlightProfiles'
        folder.mkdir(parents=True, exist_ok=True)
        self._model_dir = tempfile.TemporaryDirectory(prefix='tt_rotor_', dir=folder)
        root = Path(self._model_dir.name)
        tree = ET.parse(ROOT/'data/dynamics/aircraft/tt_generic/tt_generic.xml')
        doc = tree.getroot()
        doc.set('name', 'tt_rotor')
        doc.find('fileheader/description').text = 'Original powered rotorcraft prior with external body forces and moments; uncalibrated.'
        for name, value in [('wingarea', math.pi*p['rotor_radius_m']**2), ('wingspan', 2*p['rotor_radius_m']), ('chord', 1.)]:
            doc.find('metrics/'+name).text = str(value)
        for name, value in zip(('ixx', 'iyy', 'izz'), p['inertia_kg_m2']):
            doc.find('mass_balance/'+name).text = str(value)
        doc.find('mass_balance/emptywt').text = str(p['mass_kg'])
        ext = doc.find('external_reactions')
        ext.clear()
        for axis in ('x', 'y', 'z'):
            prop = 'truth/force_'+axis+'_lbs'
            ET.SubElement(ext, 'property').text = prop
            force = ET.SubElement(ext, 'force', name='rotorcraft_'+axis, frame='BODY')
            ET.SubElement(ET.SubElement(force, 'function'), 'property').text = prop
            location = ET.SubElement(force, 'location', unit='M')
            direction = ET.SubElement(force, 'direction')
            for k in ('x', 'y', 'z'):
                ET.SubElement(location, k).text = '0'
                ET.SubElement(direction, k).text = '1' if k == axis else '0'
        aero = doc.find('aerodynamics')
        aero.clear()
        for axis in ('roll', 'pitch', 'yaw'):
            prop = 'truth/'+axis+'-lbft'
            ET.SubElement(aero, 'property').text = prop
            node = ET.SubElement(aero, 'axis', name=axis.upper())
            ET.SubElement(ET.SubElement(node, 'function', name='truth/'+axis), 'property').text = prop
        dest = root/'aircraft/tt_rotor'
        dest.mkdir(parents=True)
        tree.write(dest/'tt_rotor.xml', encoding='utf-8', xml_declaration=True)
        self.model_xml = (dest/'tt_rotor.xml').read_bytes()
        self.model_xml_sha256 = hashlib.sha256(self.model_xml).hexdigest()
        self.fdm = f = jsbsim.FGFDMExec(str(root))
        f.set_debug_level(0)
        f.set_dt(dt)
        if not f.load_model('tt_rotor'):
            self.close()
            raise RuntimeError('Rotorcraft JSBSim model load failed')
        for key, value in {'ic/lat-geod-deg':latitude, 'ic/long-gc-deg':longitude,
                           'ic/h-sl-ft':altitude_m/FT, 'ic/psi-true-rad':heading_rad,
                           'ic/vt-fps':speed_mps/FT, 'ic/alpha-rad':self.shaft_tilt, 'ic/theta-rad':self.shaft_tilt}.items():
            f[key] = value
        if not f.run_ic():
            self.close()
            raise RuntimeError('Rotorcraft initialization failed')
        self.telemetry = {}
        self.apply_forces()
        if self.telemetry['maximum_thrust_n'] < p['mass_kg']*G:
            self.close()
            raise ValueError('Insufficient continuous power to hover at this mass and altitude')

    def close(self):
        self.fdm = None
        if self._model_dir:
            self._model_dir.cleanup()
            self._model_dir = None

    def apply_forces(self):
        f, p = self.fdm, self.profile
        # JSBSim slug/ft^3 -> kg/m^3; aerodynamic body velocities include wind.
        density = f['atmosphere/rho-slugs_ft3']*14.5939029372/FT**3
        velocity = np.array([f['velocities/u-aero-fps'], f['velocities/v-aero-fps'], f['velocities/w-aero-fps']])*FT
        axial = float(np.dot(velocity,self.thrust_axis))
        horizontal = float(np.linalg.norm(velocity-axial*self.thrust_axis))
        maximum, available = power_limited_thrust(p, density, horizontal, axial)
        thrust = min(maximum, max(0., self.controls[3])*p['mass_kg']*G)
        power = rotor_power(p, thrust, density, horizontal, axial)
        coaxial=coaxial_operating_point(p,thrust,density,available,self.controls[2],horizontal,axial) if p['tail_arm_m']==0 else None
        if coaxial:power=coaxial['power_w']
        reaction = p['reaction_torque_sign']*power/(p['main_rpm']*2*math.pi/60)
        # Tail force cancels shaft reaction plus the bounded commanded yaw
        # moment. Its lateral force remains in the rigid-body equations.
        tail_force = (reaction-self.controls[2])/p['tail_arm_m'] if p['tail_arm_m'] else 0.
        drag = -.5*density*np.array(p['drag_area_body_m2'])*np.linalg.norm(velocity)*velocity
        force = drag+np.array([0., tail_force, 0.])+thrust*self.thrust_axis
        rates = np.array([f['velocities/p-rad_sec'], f['velocities/q-rad_sec'], f['velocities/r-rad_sec']])
        angles = np.array([f['attitude/phi-rad'], f['attitude/theta-rad']])
        inertia = np.array(p['inertia_kg_m2'])
        moments = np.zeros(3)
        moments[:2] = inertia[:2]*np.clip(4.*(self.controls[:2]-angles)-3.*rates[:2], -.6, .6)
        if coaxial:
            # Reaction follows the inclined shaft. Differential collective's
            # roll coupling is retained, rather than applying free yaw torque.
            yaw=coaxial['yaw_moment_nm']
            moments[0]-=yaw*math.sin(self.shaft_tilt)
            moments[2]=yaw*math.cos(self.shaft_tilt)
        else: moments[2] = reaction-p['tail_arm_m']*tail_force
        for axis, value in zip(('x','y','z'), force):
            f['truth/force_'+axis+'_lbs'] = float(value/LBF)
        for axis, value in zip(('roll','pitch','yaw'), moments):
            f['truth/'+axis+'-lbft'] = float(value/LBFT)
        self.telemetry = dict(thrust_n=thrust, maximum_thrust_n=maximum, shaft_power_w=power,
                              available_power_w=available, tail_force_n=tail_force,
                              reaction_torque_nm=reaction, net_yaw_moment_nm=moments[2],
                              density_kg_m3=density, body_force_n=force.copy(), body_drag_n=drag.copy())
        if coaxial:self.telemetry.update(coaxial)

    def step(self, heading_rad=None, altitude_m=None, speed_mps=None):
        p, f, dt = self.profile, self.fdm, self.dt
        if any(v is not None and (type(v) not in (int,float) or not math.isfinite(v)) for v in (heading_rad, altitude_m, speed_mps)):
            raise ValueError('Nonfinite rotorcraft command')
        if speed_mps is not None and not 0 <= speed_mps <= p['maximum_speed_mps']:
            raise ValueError('Speed outside powered rotorcraft envelope')
        if heading_rad is not None: self.heading = heading_rad
        if altitude_m is not None: self.altitude = altitude_m
        if speed_mps is not None: self.speed = speed_mps
        yaw = f['attitude/psi-rad']
        phi, theta = f['attitude/phi-rad'], f['attitude/theta-rad']
        vn, ve, vd = [f['velocities/v-'+k+'-fps']*FT for k in ('north','east','down')]
        desired = self.speed*np.array([math.cos(self.heading), math.sin(self.heading)])
        acceleration = .35*(desired-np.array([vn, ve]))
        maximum_accel = G*math.tan(math.radians(p['maximum_tilt_deg']))
        norm = float(np.linalg.norm(acceleration))
        if norm > maximum_accel: acceleration *= maximum_accel/norm
        forward = math.cos(yaw)*acceleration[0]+math.sin(yaw)*acceleration[1]
        right = -math.sin(yaw)*acceleration[0]+math.cos(yaw)*acceleration[1]
        # Feed forward the modeled drag so velocity feedback does not require a
        # permanent speed error to sustain level forward flight.
        forward -= self.telemetry['body_drag_n'][0]/p['mass_kg']
        right -= self.telemetry['body_drag_n'][1]/p['mass_kg']
        # Cancel the steady tail thrust by leaning into it, not by deleting it.
        right -= self.telemetry['tail_force_n']/p['mass_kg']
        error = self.altitude-f['position/h-sl-ft']*FT
        desired_climb = np.clip(.2*error+.025*self.altitude_integral, -p['maximum_descent_mps'], p['maximum_climb_mps'])
        if abs(error) < 5 and self.telemetry['thrust_n'] < self.telemetry['maximum_thrust_n']*.98:
            self.altitude_integral = float(np.clip(self.altitude_integral+error*dt,-20,20))
        vertical_accel = float(np.clip(.8*(desired_climb+vd),-2,2))
        target_angles = np.array([math.atan2(right,G), self.shaft_tilt-math.atan2(forward,G)])
        limit = math.radians(p['maximum_tilt_deg'])
        magnitude = float(np.linalg.norm(target_angles))
        if magnitude > limit: target_angles *= limit/magnitude
        # Reserve vertical support before asking for lateral acceleration. A
        # flare can lose translational lift as it slows; using the instantaneous
        # forward-flight thrust ceiling alone can command an unrecoverable tilt
        # for a vehicle whose continuous hover margin is small.
        hover_capacity=hover_thrust_capacity(p,self.telemetry['density_kg_m3'])
        vertical_required=p['mass_kg']*(G+max(0.,vertical_accel))
        neutral=np.array([0.,self.shaft_tilt]);delta=target_angles-neutral
        def supported(fraction):
            roll,pitch=neutral+delta*fraction
            vertical=math.sin(pitch)*self.thrust_axis[0]-math.cos(roll)*math.cos(pitch)*self.thrust_axis[2]
            return hover_capacity*.995*vertical>=vertical_required
        tilt_fraction=1.
        if not supported(1.):
            lo,hi=0.,1.
            for _ in range(16):
                mid=(lo+hi)/2
                if supported(mid):lo=mid
                else:hi=mid
            tilt_fraction=lo;target_angles=neutral+delta*lo
        slew = math.radians(p['attitude_slew_deg_s'])*dt
        self.controls[:2] += np.clip(target_angles-self.controls[:2], -slew, slew)
        vertical_fraction=math.sin(theta)*self.thrust_axis[0]-math.cos(phi)*math.cos(theta)*self.thrust_axis[2]
        collective = (1+vertical_accel/G)/max(.6,vertical_fraction)
        self.controls[3] += float(np.clip(collective-self.controls[3],-p['collective_slew_per_s']*dt,p['collective_slew_per_s']*dt))
        yaw_rate = f['velocities/r-rad_sec']
        yaw_moment = p['inertia_kg_m2'][2]*np.clip(1.2*wrap(self.heading-yaw)-1.8*yaw_rate,-.3,.3)
        yaw_slew = p['inertia_kg_m2'][2]*.5*dt
        self.controls[2] += float(np.clip(yaw_moment-self.controls[2],-yaw_slew,yaw_slew))
        self.apply_forces()
        self.telemetry.update(hover_thrust_capacity_n=hover_capacity,power_limited_tilt_fraction=tilt_fraction)
        if not f.run(): raise RuntimeError('Rotorcraft integration failed')
        return self.state()

    def state(self):
        f = self.fdm
        return dict(time_s=f.get_sim_time(),latitude=f['position/lat-geod-deg'],longitude=f['position/long-gc-deg'],
                    altitude_m=f['position/h-sl-ft']*FT,
                    velocity_ned_mps=np.array([f['velocities/v-'+k+'-fps']*FT for k in ('north','east','down')]),
                    rpy_rad=np.array([f['attitude/'+k+'-rad'] for k in ('phi','theta','psi')]),
                    rates_body_rad_s=np.array([f['velocities/'+k+'-rad_sec'] for k in ('p','q','r')]),
                    airspeed_mps=f['velocities/vtrue-fps']*FT,controls=self.controls.copy(),**self.telemetry)
